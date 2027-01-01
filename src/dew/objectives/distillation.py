"""Knowledge distillation from a frozen teacher, as MaxText 0.2.4 trains it.

A student objective scores a batch the way it always does, and a frozen
teacher scores the same batch. The loss mixes the student's own loss with
the KL between the two temperature-softened token distributions and, over
named layer pairs, with a distance between their hidden states:

    (1 - alpha) * prediction + alpha * T^2 * KL(teacher_T || student_T) + beta * feature + own

`prediction` is the student's own token loss. Each of those terms is summed over
the positions the student counts, with the student's weights, and divided by the
student's mass. `own` is the student's terms of their own mass, which train its
architecture rather than its predictions (a router's balance, an indexer's KL per
query: `RoutedStatistics`), each at its own weight and over its own count, whatever
alpha (row 13705). The feature term
averages the pairs' per-position cosine distance or mean squared error.
alpha, T and beta are each a constant or an `optax` schedule of the step the
trainer passes the objective. MaxText's linear and cosine anneals are
`optax.linear_schedule` and
`optax.cosine_decay_schedule(start, steps, alpha=end / start)`.

The teacher's variables are in the tree's `teacher` collection beside the
student's, so they reach the compiled step as arguments, and the optimizer,
the EMA and the student's published weights never see them. A layer pair
whose widths differ gets a trainable `[student, teacher]` projection under
`params/distillation`, which projects the student onto the teacher.

Any objective that scores token logits can be the student or the teacher
through `Objective.predict`; `LMObjective` does. Both score the same batch,
so they must share a tokenizer, and a vocabulary mismatch is refused.
"""

from __future__ import annotations

import contextlib
import copy
import functools
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, Generic, Literal, NamedTuple, Protocol, Self, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from typing_extensions import TypeVar

from dew._records import JSON, UNREAD, checkpoint_training_envelope
from dew.artifacts import Artifacts
from dew.batch import (
    FROZEN,
    LOOP_PASSES,
    TEACHER_POSITIONS,
    TEACHER_TEXT,
    TEXT_KEY,
    Batch,
    Variables,
    at_path,
    leaves_by_path,
    merge,
    placed_at,
    thaw,
    without,
)
from dew.layout import Coordinates, coordinates
from dew.mesh import whole_along
from dew.nn import categorical
from dew.nn.backbones.decoder_stack import DecoderBank
from dew.nn.backbones.layer_names import LAYER_ROWS, rowed
from dew.nn.host_memory import BankRow, bank_row, on_host, whole_bank
from dew.nn.precision import accumulated, at_least_fp32
from dew.nn.protocols import LoopGathering, OutputTable, StatesVocabulary, logits_width
from dew.nn.scatter import gather_positions, token_placed
from dew.objectives.base import (
    OMITTED,
    TEACHER,
    Aux,
    Objective,
    Omitted,
    Pooled,
    Prediction,
    ProgramModule,
    Ratio,
    Step,
    head_tile_of,
)
from dew.objectives.drawn import held_read
from dew.objectives.routing import ExpertBalance, RoutedStatistics, reduce_routed

Loss = TypeVar("Loss", bound=Ratio | RoutedStatistics, default=Ratio | RoutedStatistics)
"""What a distilled student's loss computes (`Objective.predict`'s statistics): its token statistics, or those
beside its routers' own terms (`RoutedStatistics`), which the distillation keeps as they are."""
Effects = TypeVar("Effects", default=None)
Heads = tuple[OutputTable, OutputTable]
"""The student's head and the teacher's, each one matrix (`Objective.output_table`), that a full KL reads."""

if TYPE_CHECKING:
    from dew._records import JSON
    from dew.data.pipeline import ObjectiveData
    from dew.data.text import Tokenizer
    from dew.inference.tasks import Processor
    from dew.nn.backbones.decoder_stack import DecoderBank

PROJECTIONS = "distillation"
"""The params subtree holding the feature pairs' width projections."""

NOT_STUDENT = ((TEACHER,), ("params", PROJECTIONS))
"""The parts of a distillation's tree that are not the student's: the teacher and the feature
projections, which the student's methods, its task and a loader of its run never read."""

Weight = float | optax.Schedule
FeatureLoss = Literal["cosine", "l2"]


TEACHER_RECIPE = "teacher_recipe"
"""The training record's entry naming the low-precision recipe a distillation's frozen teacher computes in
(`DistillationObjective.training_record`): the run's recipe's record, or None for none."""


def saved_teacher_recipe(training: Mapping[str, JSON]) -> JSON:
    """The recipe a step's frozen teacher computed in, as its training record states it (`TEACHER_RECIPE`):
    the one it names; else, a record written before it named one, the run's own, as its numerics state
    (`Numerics.low_precision`), which the teacher then computed in (row 17561)."""
    if TEACHER_RECIPE in training:
        return training[TEACHER_RECIPE]
    numerics = training.get("numerics")
    return numerics.get("low_precision") if isinstance(numerics, dict) else None


def _run_recipe() -> JSON:
    """The run's low-precision recipe as a training record states it (`dew.training.phase_passes.
    numerics_record`'s `numerics.low_precision`), None for none."""
    from dew.nn.kernels.generation import numerics
    from dew.nn.numerics import Numerics
    from dew.registry import to_record

    recorded = to_record(numerics(), Numerics)
    return recorded.get("low_precision") if isinstance(recorded, dict) else None


@contextlib.contextmanager
def _teacher_numerics(*, in_recipe: bool) -> Iterator[None]:
    """Within the block, the numerics the frozen teacher's forward computes in: the run's without its
    low-precision recipe (`Numerics.low_precision`), the teacher, which trains nothing, computing its targets
    at its own stated precision and the recipe the student's alone (row 17561: a run's FP8 recipe quantized
    the teacher's projections and moved the KL's targets); the run's own where the teacher is `in_recipe`, as
    a step a Dew saved before computed it (`DistillationObjective.resumed`, row 17612). Its stacks run as
    they are stored (`_teacher_scanned`)."""
    from dew.nn.kernels.generation import numerics, run_precision

    with _teacher_scanned():
        if in_recipe:
            yield
            return
        with run_precision(replace(numerics(), low_precision=None)):
            yield


def _teacher_scanned() -> contextlib.AbstractContextManager:
    """Within the block, the teacher's stacks scanned where the run names no `layer_scan`: the teacher trains
    nothing, so the run stores each scanned run of its layers as one bank (`DecoderBank.root`,
    `dew.training.execution.held_banks`), which its scan reads a layer an iteration, each layer's gather
    behind the one before (row 19635), and plans its runs as it reads them (`_teacher_sites`): wherever its
    loss runs, within a trainer's programs and outside them, as no plain loop reads a bank. A `layer_scan`
    the run names is honoured: under 'plain' the teacher's layers stay its own."""
    from dew.nn.kernels.generation import Choice, chosen, kernel_named

    return (contextlib.nullcontext() if kernel_named(Choice.LAYER_SCAN) is not None
            else chosen(layer_scan="scanned"))


def _schedule(value: Weight) -> optax.Schedule:
    """A weight as the step-indexed schedule its loss reads: a constant as one that holds it, a schedule as
    itself. The objective holds each as given, so a constant is the value its trace key states."""
    # MaxText's anneals: distillation_utils.py:165-194.
    return value if callable(value) else optax.constant_schedule(value)


def _refuse_other_tokenizers(student: str, teacher: str) -> None:
    """Refuse a teacher whose tokenizer's vocabulary, each string's id, differs from the student's."""
    from dew.data.text import HFTokenizer, tokenizer_for

    def vocabulary(name: str) -> dict[str, int]:
        # Dew's byte tokenizer's ids are the bytes themselves; an HF tokenizer's are its vocabulary's.
        held = tokenizer_for(name)
        if isinstance(held, HFTokenizer):
            return dict(held.tokenizer.get_vocab())
        return {"byte": held.vocab_size}

    if student != teacher and vocabulary(student) != vocabulary(teacher):
        raise ValueError(f"the teacher's tokenizer {teacher} maps strings to other ids than the student's "
                         f"{student}: the term compares one id's probabilities on both sides")


class _ShapedLeaf(Protocol):
    shape: tuple[int, ...]
    dtype: jnp.dtype


def _leaf_spec(leaf: jax.Array | _ShapedLeaf | nn.Partitioned) -> tuple[tuple[int, ...], jnp.dtype]:
    """`(shape, dtype)` of a parameter leaf (array, `ShapeDtypeStruct`, `HostSource`, or `Partitioned` box)
    without reading or materializing host-backed storage."""
    target = leaf.value if isinstance(leaf, nn.Partitioned) else leaf
    return tuple(int(dim) for dim in target.shape), jnp.dtype(target.dtype)


def _stored[L, E](objective: Objective[L, E], tree: Variables | None) -> Variables | None:
    """`tree`, a tree of `objective`'s, on its stored layers (`layer_names.stored_layers`: each run a
    stage-local store stacks by stage read as `layers_N`), as its draw and its axes read it
    (`Objective.init`, `parameter_axes`), its rows read as they are read (`lazily`, `StoredRow`), no host
    leaf read whole: the one form a distillation matches and validates its shared leaves in. A model's draw
    is handed its tree as it is (`DistillationObjective.init`), which it cuts itself, its trainer recording
    the cut (row 20944: handed one read lazily, a row's slice of an explicit stage axis was refused)."""
    from dew.nn.backbones.layer_names import stored_layers

    return None if tree is None else stored_layers(objective, tree, lazily=True)


def _stored_held[L, E](objective: Objective[L, E]) -> Variables | None:
    """`objective`'s held tree on its stored layers (`_stored`)."""
    return _stored(objective, objective.held_variables())


def _matching_frozen(student: Variables | None, teacher: Variables | None) -> tuple[tuple[str, ...], ...]:
    """Every leaf `student` holds frozen (`FROZEN`) and trains none of that `teacher` holds at the same path
    in its `params`, of the same shape and dtype (`_leaf_spec`, no host leaf read): what a distillation
    shares where it shares what matches (`shared_frozen="matching"`), each tree on its stored layers
    (`_stored_held`), the paths its draw and axes take (the review of row 20863's head: a scanned staged
    store's `stages/...` paths, which neither reads, were refused). None where either holds no tree."""
    frozen = student.get(FROZEN) if isinstance(student, Mapping) else None
    params = teacher.get("params") if isinstance(teacher, Mapping) else None
    if not isinstance(frozen, Mapping) or not isinstance(params, Mapping):
        return ()
    trained = student.get("params") if isinstance(student, Mapping) else None
    matched = []
    for path, leaf in leaves_by_path(frozen).items():
        held = at_path(params, path)
        if held is None or isinstance(held, Mapping):
            continue
        if isinstance(trained, Mapping) and at_path(trained, path) is not None:
            continue
        if _leaf_spec(leaf) == _leaf_spec(held):
            matched.append(tuple(str(part) for part in path))
    return tuple(sorted(matched))


def _shared_leaf(variables: Variables, path: Sequence[str]):
    """The student's leaf at `path` a distillation shares with its teacher (`shared_frozen`): under its
    frozen collection, or among its parameters where a view holds it there (a fresh draw's tree, a host
    step's thawed snapshot, `dew.batch.thaw`)."""
    frozen = variables.get(FROZEN)
    held = frozen if isinstance(frozen, Mapping) else variables.get("params")
    return at_path(held, path) if isinstance(held, Mapping) else None


def _beside(tree: Variables, leaves: Variables) -> Variables:
    """`tree` with `leaves` merged into its `params`."""
    return {**tree, "params": merge(tree.get("params", {}), leaves)}


def _rooted(sites: Sequence[DecoderBank]) -> tuple[DecoderBank, ...]:
    """The teacher's `sites` over its own tree, seen from the run's variables (`DecoderBank.root`)."""
    return tuple(replace(site, root=(TEACHER, *site.root)) for site in sites)


def _on_stages[L, E](objective: Objective[L, E], variables: Variables, stages: int) -> Variables:
    """`variables`, a tree of `objective`'s on its stored layers, some leaves the rows of runs held stacked by
    stage (`StoredRow`), its own or another tree's, as a pipeline over `stages` stages reads it: each run its
    stages repeat (`Objective.stage_sites`) stacked by stage, a leaf every row of which is its row of one bank
    in its order the bank itself (`whole_bank`), each stage's rows on that stage's devices, so no second copy
    of them is made nor any gathered onto another stage's; one whose rows lie on other stages than read them
    stacked where they are read, those rows alone sent there (`laid_by_stage`); and a row no run stacks read
    where it lies."""
    from dew.nn.backbones.layer_names import materialized, stacked_rows, staged_runs
    from dew.nn.stage_rows import laid_by_stage

    def stack(rows: Sequence, shape: tuple[int, ...]):
        held = whole_bank(rows, shape)
        laid = laid_by_stage(rows, shape) if held is None else held
        return stacked_rows(materialized(list(rows)), shape) if laid is None else laid

    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), variables)
    return materialized(staged_runs(objective.stage_sites(shapes, stages), variables, stack=stack))


def _site_of(sites: Sequence[DecoderBank], path: tuple[str, ...]) -> DecoderBank | None:
    """The stack of `sites` whose layers hold the leaf at `path` (a layer's, below the stack's namespace)."""
    return next((site for site in sites if path[:len(site.namespace)] == site.namespace
                 and len(path) > len(site.namespace) + 1), None)


def _student_row(params: Variables, path: tuple[str, ...], sites: Sequence[DecoderBank]):
    """The student's leaf at `path` where its tree holds the layer in a run's bank (a host step's snapshot,
    `dew.training.execution.HostExecution.snapshot`): its row of the bank read where it lies (`BankRow`),
    located by the student's stack view (`StackView.locations`, its `sites`); None where none holds it."""
    site = _site_of(sites, path)
    if site is None:
        return None
    frozen, depth = params.get(FROZEN), len(site.namespace)
    tree = frozen if isinstance(frozen, Mapping) else params.get("params", {})
    for _, rows, node in site.view.locations(at_path(tree, site.namespace) or {}, path[depth]):
        if rows and (bank := at_path(node, path[depth + 1:])) is not None:
            return jax.tree.map(lambda leaf, rows=rows: BankRow(leaf, rows), bank)
    return None


def _joined_run(teacher: Variables, namespace: tuple[str, ...], keys: tuple[str, ...],
                layers: tuple[str, ...], shared: Mapping[int, Mapping[tuple[str, ...], object]]) -> Variables:
    """`teacher`'s tree with the leaves `shared` holds of one run's rows (by row, each by its keys in its
    layer) joined into the run as its scan reads it: a leaf every row of which is its row of one bank in its
    order (`BankRow`, the student's run banked alike) the bank whole, the run's own; any other, with the
    run's rows its tree holds apart (on their layers, or read in place, `LAYER_ROWS`), its rows read where
    they lie, a row each, so no second bank of them is made (row 19304)."""
    params, at = teacher.get("params", {}), (*namespace, *keys)
    held = at_path(teacher.get(LAYER_ROWS, {}), (*at, "params", LAYER_ROWS)) or {}
    rows = [{**flatten_dict(dict(held.get(str(row), {}))),
             **flatten_dict(dict(at_path(params, (*namespace, layer)) or {}))}
            for row, layer in enumerate(layers)]
    params = _without_pruned(params, [(*namespace, layer) for layer in layers])
    bank: dict[tuple[str, ...], object] = dict(flatten_dict(dict(at_path(params, at) or {})))
    for inner in dict.fromkeys(inner for row in shared.values() for inner in row):
        given = [shared.get(row, {}).get(inner) for row in range(len(layers))]
        if (whole := whole_bank(given, (len(layers),))) is not None:
            bank[inner] = whole
            continue
        for row, leaf in zip(rows, given, strict=True):
            if leaf is not None:
                row[inner] = leaf
    if bank:
        params = placed_at(params, at, unflatten_dict(bank))
    joined = {**teacher, "params": params}
    if any(rows):
        joined[LAYER_ROWS] = placed_at(teacher.get(LAYER_ROWS, {}), at,
                                       {"params": rowed([unflatten_dict(row) for row in rows])})
    return joined


def _without_pruned(tree: Variables, paths: Sequence[tuple[str, ...]]) -> Variables:
    """Copy `tree` omitting every leaf path in `paths`, dropping any parent mapping that becomes empty."""
    by_head: dict[str, list[tuple[str, ...]]] = {}
    for path in paths:
        by_head.setdefault(path[0], []).append(path[1:])
    kept: Variables = {}
    for key, value in tree.items():
        rest = by_head.get(key)
        if not rest:
            kept[key] = value
            continue
        if any(not sub for sub in rest):
            continue
        if isinstance(value, Mapping):
            child = _without_pruned(value, rest)
            if child:
                kept[key] = child
        else:
            kept[key] = value
    return kept


_COORDINATES = "text_coordinates"
"""The packing columns' key a token batch lays its documents out under (`dew.objectives.lm.text_columns`)."""


_TEACHER = "teacher_"
"""The prefix of each field a batch carries of the teacher's own view (`TEACHER_TEXT`, its tokens; any other
of its token fields beside them, `teacher_text_roles` a prompt prefix's roles), which the teacher reads under
the name past it (`teacher_view`)."""


def teacher_view(batch: Batch) -> Batch | None:
    """The batch a distillation's teacher reads where `batch` carries its own view (`TEACHER_TEXT`): its
    tokens, as the student's are a token batch's, its other token fields the batch carries of it (`_TEACHER`:
    its roles, its blocks), and its documents' coordinates where it is packed, from the packer's segment ids
    and positions along its own axis (`dew.data.pipeline.Pack.along`), each field packed beside them its
    own coordinates unread; None where the teacher reads the student's tokens (row 19441)."""
    if TEACHER_TEXT not in batch:
        return None
    own = {name.removeprefix(_TEACHER): value for name, value in batch.items()
           if name.startswith(_TEACHER) and name != TEACHER_POSITIONS
           and not name.endswith(("_segment_ids", "_positions"))}
    segments = batch.get(f"{TEACHER_TEXT}_segment_ids")
    if segments is None:
        return own
    xp = np if isinstance(segments, np.ndarray) else jnp
    laid = coordinates(segments=segments, positions=batch[f"{TEACHER_TEXT}_positions"],
                       max_segments=np.shape(segments)[-1], right_padded=True, xp=xp)
    return {**own, _COORDINATES: laid}


def _documents(view: Batch) -> Coordinates | None:
    """A token batch's documents where it is packed (its `_COORDINATES` that number them), else None."""
    laid = view.get(_COORDINATES)
    return laid if isinstance(laid, Coordinates) and laid.segments is not None else None


class _Pairs[A](NamedTuple):
    """Where each of the student's predicting positions `[B, S]` reads the teacher's view (`TEACHER_TEXT`):
    the teacher position (`at`, its document's first teacher position past its own place, 0 where it reads
    none) and whether it reads one (`aligned`)."""

    at: A
    aligned: A


def _places(batch: Batch, *, xp=jnp):
    """Each student token's place in its document's teacher view `[B, S + 1]`: `TEACHER_POSITIONS` where the
    batch states them, else its own place in its document (a view laid out as the student's tokens are,
    each paired with itself): its packed coordinates' positions, else its column. Resolved once, for the
    host's admission and the step alike (`_pairs`)."""
    stated = batch.get(TEACHER_POSITIONS)
    if stated is not None:
        return xp.asarray(stated)
    student = _documents(batch)
    if student is not None and student.positions is not None:
        return xp.asarray(student.positions)
    shape = np.shape(batch[TEXT_KEY])
    return xp.broadcast_to(xp.arange(shape[1], dtype=xp.int32), shape)


def _pairs(batch: Batch, view: Batch, *, xp=jnp) -> _Pairs:
    """Each student predicting position's teacher position (`_Pairs`): its own place in its document's
    teacher view (`_places`) past where that document's view begins in the teacher's row, its
    packed coordinates' first slots (`Coordinates.firsts`) where the views are packed, else the row's
    start. A position of no document (a row's padding) or placed at none (-1) reads none: its place clamped
    to the row's first, which no term reads (`aligned`)."""
    places = _whole(_places(batch, xp=xp), xp=xp)[:, :-1]
    aligned = places >= 0
    starts = 0
    student, teacher = _documents(batch), _documents(view)
    if student is not None:
        documents = _whole(student.segments, xp=xp)[:, :-1]
        aligned = aligned & (documents > 0)
        if teacher is not None and teacher.firsts is not None:
            firsts = _whole(teacher.firsts, xp=xp)
            index = xp.clip(documents - 1, 0, firsts.shape[1] - 1)
            starts = _taken(firsts, index, xp=xp)
    return _Pairs(xp.where(aligned, starts + places, 0), aligned)


def _misaligned(batch: Batch, view: Batch, *, xp=jnp) -> tuple:
    """Each student predicting position's teacher position (`_pairs`) and whether it predicts another token
    than the student's: at each position a student's target follows in its document and a teacher position
    is paired with, that position and the next must lie in the view of the student's own document (the
    teacher's document `_pairs` pairs it with; a view packed alone, its row's first) and the teacher's next
    token must be the student's target. A pair past the view's end is one, read at clamped places, as the
    host's NumPy and the device read them alike (row 19460). Padding and positions paired with none are not
    read. One check, the host's admission's (`_refuse_misaligned`) and the step's after its `DeviceStep`s
    (`DistillationObjective.admit_device`, row 19426)."""
    text, own = _whole(batch[TEXT_KEY], xp=xp), _whole(view[TEXT_KEY], xp=xp)
    at, aligned = _pairs(batch, view, xp=xp)
    student, teacher = _documents(batch), _documents(view)
    targets = aligned
    last = own.shape[1] - 1
    held, following = xp.clip(at, 0, last), xp.clip(at + 1, 0, last)
    within = at < last
    documents = None if student is None else _whole(student.segments, xp=xp)
    if documents is not None:
        targets = targets & (documents[:, 1:] == documents[:, :-1])
    if teacher is not None:
        segments = _whole(teacher.segments, xp=xp)
        paired = segments[:, :1] if documents is None else documents[:, :-1]
        within = (within & (_taken(segments, held, xp=xp) == paired)
                  & (_taken(segments, following, xp=xp) == paired))
    return at, targets & ~(within & (_taken(own, following, xp=xp) == text[:, 1:]))


def _whole(values, *, xp=jnp):
    """A row operand of the pairing check `[B, L]`: on the host as it is, in a step whole along its rows
    where an Explicit axis splits them (`mesh.whole_along`), so its trims by a token slice no split
    (row 19498)."""
    return np.asarray(values) if xp is np else whole_along(jnp.asarray(values), 1)


def _taken(values, positions, *, xp=jnp):
    """`values` `[B, L]` at each row's `positions` `[B, K]`: on the host NumPy's gather, in a step the one
    gather along a row (`gather_positions`), whose rows an Explicit axis splitting them it reads whole
    (row 19484: a raw gather of a teacher view split over a sequence axis failed to trace)."""
    return np.take_along_axis(values, positions, axis=1) if xp is np else gather_positions(values, positions)


def _refuse_misaligned(batch: Batch, view: Batch) -> None:
    """Refuse, on the host, a teacher view whose paired positions predict other tokens than the student's
    (`_misaligned`)."""
    text = np.asarray(batch[TEXT_KEY])
    if TEACHER_POSITIONS in batch and np.shape(batch[TEACHER_POSITIONS]) != text.shape:
        raise ValueError(f"teacher positions place each of the student's {text.shape} tokens, got "
                         f"{np.shape(batch[TEACHER_POSITIONS])}")
    at, wrong = _misaligned(batch, view, xp=np)
    if wrong.any():
        row, position = (int(index) for index in np.argwhere(wrong)[0])
        raise ValueError(f"row {row}'s position {position} distills toward its teacher's position "
                         f"{int(at[row, position])}, whose next token is not the student's target "
                         f"{int(text[row, position + 1])} (`TEACHER_POSITIONS`)")


def prediction_of(statistics: Ratio | RoutedStatistics) -> Ratio:
    """The token statistics a loss's `statistics` hold (`Objective.predict`): a `Ratio` itself, routed
    statistics' prediction beside their router terms."""
    return statistics.prediction if isinstance(statistics, RoutedStatistics) else statistics


@runtime_checkable
class _Balanced(Protocol):
    """Student objective carrying an `ExpertBalance` for routed statistics reduction."""

    @property
    def balance(self) -> ExpertBalance | None: ...


class DistillationObjective(Objective[Ratio | RoutedStatistics, Effects], Generic[Loss, Effects]):
    """Mixes the student's own loss with a frozen teacher's soft targets."""

    resumable: ClassVar[tuple[str, ...]] = ("student_validation",)
    """Whether validation scores the student alone, which no training step reads."""

    untraced: ClassVar[Mapping[str, str]] = {
        "_projection_shapes": "a function of its feature pairs and the modules its programs run, which the "
                              "key holds"}
    undelegated: ClassVar[Mapping[str, str]] = {
        "complete_variables": "its draw (`init`) is each model's own, the student's and the teacher's `init`",
        "fresh_variables": "its draw (`init`) is each model's own, the student's and the teacher's `init`",
        "predict": "it scores through both models inside its own loss, and no run reads it as a model",
        "final_states": "it scores through both models inside its own loss, and no run reads it as a model",
        "output_table": "it scores through both models inside its own loss, and no run reads it as a model",
        "predicts_by_head": "it scores through both models inside its own loss, and no run reads it as one",
        "scored_units": "its loss mixes two models' terms, which credit no unit of the student's alone",
        "task_settings": "its record is the student's own (`inference_record`), its task's settings among it",
        "unfuse_head": "its loss scores the student through `predict` and a tiled full KL through "
                       "`head_distillation`, neither taking a head's gradient in its forward: no rung of it "
                       "moves a program"}
    """The capabilities of the objective protocol its student or teacher states that it answers by no
    delegation, each with the reason, every other one delegated or composed (row 17565)."""

    def __init__(
        self,
        student: Objective[Loss, Effects],
        teacher: Objective[Loss, Effects],
        *,
        alpha: Weight = 0.5,
        temperature: Weight = 1.0,
        features: Sequence[tuple[int, int]] = (),
        beta: Weight = 0.0,
        feature_loss: FeatureLoss = "cosine",
        divergence: Literal["full", "selected"] = "full",
        tokenizers: tuple[str, str] | None = None,
        ce_gate: categorical.TokenGate = "none",
        additive: bool = False,
        student_validation: bool = False,
        shared_frozen: Sequence[Sequence[str]] | Literal["matching"] = (),
    ):
        """Build a distillation of `teacher` into `student` over one batch.

        `alpha` weights the KL against the student's own loss (MaxText's
        `distill_alpha`). `temperature` softens both distributions before the
        KL and scales the KL by its square (`distill_temperature`), as the
        module's formula states.

        `features` names `(teacher layer, student layer)` pairs whose output
        states the feature term compares. `beta` weights that term
        (`distill_beta`), and `feature_loss` picks the distance
        (`distill_feature_loss_type`): the cosine distance with MaxText's
        1e-6 norm floor, or the squared error averaged over the width. With
        no pairs the term is left out, and a nonzero `beta` with no pairs
        raises `ValueError`.

        `divergence` is the term the teacher's distribution enters by: `full`, the KL from the teacher
        to the student over the whole vocabulary at every position; `selected`, on-policy
        distillation's reverse KL at the tokens the batch holds, which the student sampled, each
        position's log-ratio log pi_s(y) - log pi_t(y) the reward its score function is weighted by
        (the gradient of the expected reverse KL, its estimate reported), at temperature 1.

        `tokenizers` names the student's and the teacher's tokenizers (`dew.data.text.tokenizer_for`):
        two whose vocabularies differ are refused, though their sizes match, since the term compares
        one id's probabilities on both sides.

        A position whose teacher scores are not finite is left out of the term, its count reported
        (`distill/teacher_nonfinite`), never trained on: under `full` any of its logits, and under
        `selected`, which reads the sampled id's likelihood alone, that likelihood (a token of zero
        probability elsewhere, a logit of minus infinity, is a distribution's, and kept).

        Each of `alpha`, `temperature` and `beta` is a constant or an
        `optax.Schedule` of the step. A constant outside its range (alpha in
        [0, 1], temperature above 0, beta at least 0) raises `ValueError`.

        `shared_frozen` names leaf paths that the student holds frozen (`FROZEN`)
        and that the teacher holds under the same path in its `params`, such as a
        shared embedding or Engram table. The run holds one copy, the student's,
        and the teacher reads it there, so a large frozen table is never held
        twice: a layer's leaf too where a host layout banks the student's stack,
        its run's bank whole or its row read in place. A path that is not a frozen
        leaf of the student's, that is also
        trainable, or whose teacher leaf has another shape or dtype raises
        `ValueError`. `"matching"` names every such leaf the two hold alike: each leaf the student holds
        frozen that the teacher holds at the same path, of the same shape and dtype, and the student trains
        none of (`_matching_frozen`), read off their held trees, so a frozen base under a student's adapters
        is shared whole without its leaves listed; one the student alone holds (a head of its own), or the
        teacher holds of another shape or dtype, is the student's own and the teacher's own.
        """
        if divergence not in ("full", "selected"):
            raise ValueError(f"divergence is full or selected, not {divergence!r}")
        if ce_gate not in ("none", "entropy_top20", "entropy_full", "probability"):
            raise ValueError(f"ce_gate is none, entropy_top20, entropy_full or probability, not {ce_gate!r}")
        if divergence == "selected" and ce_gate in ("entropy_top20", "entropy_full"):
            raise ValueError(f"ce_gate={ce_gate!r} requires full vocabulary logits (divergence='full')")
        if divergence == "selected" and (callable(temperature) or temperature != 1):
            raise ValueError("selected distillation scores the sampled tokens at temperature 1")
        if tokenizers is not None:
            _refuse_other_tokenizers(*tokenizers)
        # The selected term holds no logits whose widths the step compares, so the widths the models declare
        # are (`logits_width`: the ids each head scores, fewer than its table's rows where it states so).
        learner, source = student.model, teacher.model
        if divergence == "selected" and isinstance(learner, StatesVocabulary) and isinstance(
                source, StatesVocabulary) and logits_width(learner) != logits_width(source):
            raise ValueError(f"the selected term reads one id's likelihood on both sides, so the teacher and "
                             f"the student share a vocabulary; the student scores {logits_width(learner)} "
                             f"ids and the teacher {logits_width(source)}")
        alpha_ok = (lambda v: v >= 0) if additive else (lambda v: 0 <= v <= 1)
        for name, value, ok in (("alpha", alpha, alpha_ok),
                                ("temperature", temperature, lambda v: v > 0),
                                ("beta", beta, lambda v: v >= 0)):
            if not callable(value) and not ok(value):
                alpha_range = "at least 0" if additive else "in [0, 1]"
                raise ValueError(f"{name}={value} is outside its range: alpha {alpha_range}, "
                                 "temperature above 0, beta at least 0")
        self.teacher = teacher
        if (tile := head_tile_of(student)) is not None:
            # The teacher's head at the student's tile, as the tile rung moves both (`tile_head`), so a
            # student stated tiled reads both heads a slice at a time from its first step (`_reads_heads`).
            teacher.restore_head(tile, fused=False)
        self.alpha, self.temperature, self.beta = alpha, temperature, beta
        self.ce_gate: categorical.TokenGate = ce_gate
        self.additive = additive
        self.student_validation = student_validation
        if shared_frozen == "matching":
            shared_frozen = _matching_frozen(*map(_stored_held, (student, teacher)))
        normalized_shared = tuple(sorted({tuple(str(part) for part in path) for path in shared_frozen}))
        if any(not path for path in normalized_shared):
            raise ValueError(
                "shared_frozen entries must be non-empty leaf paths under FROZEN / teacher['params']"
            )
        self.shared_frozen: tuple[tuple[str, ...], ...] = normalized_shared
        self.features = tuple((teacher_layer, student_layer) for teacher_layer, student_layer in features)
        if not self.features and beta:
            raise ValueError(
                "beta weights the feature term over the (teacher, student) layer "
                "pairs in features, and none were named")
        self.feature_loss: FeatureLoss = feature_loss
        self.divergence = divergence
        # A new teacher computes in no recipe; a resume takes the one its step's did (`resumed`).
        self._teacher_in_recipe = False
        self._bind_student(student)

    def _bind_student(self, student: Objective[Loss, Effects]) -> None:
        """Bind `student` and every wrapper capability derived from it (`inputs`, `counts_tokens`,
        `passes_progress`, and the teacher-excluding `ema` rule) in one place."""
        self.student = student
        self.inputs = student.inputs
        # The student's batches and their tokens, which the teacher scores too.
        self.counts_tokens = student.counts_tokens
        # The student's loss runs as its own (`predict`), passing the run's progress as it does; the
        # frozen teacher reads the run's end.
        self.passes_progress = student.passes_progress
        averaged = student.ema
        # The EMA follows what moves, on the student's own clock; the teacher never does.
        self.ema = None if averaged is None else replace(
            averaged, select=lambda path, _avg=averaged: path[0] != TEACHER and _avg.follows(path))
        self.__dict__.pop("_projection_shapes", None)

    def data(self, tokenizer: Tokenizer | None = None) -> ObjectiveData:
        """The student's record and batch steps: the teacher scores the batch the student reads."""
        return self.student.data(tokenizer)

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """The student's real lengths of the batch it reads."""
        return self.student.real_lengths(batch)

    def scored_tokens(self, batch: Batch) -> np.ndarray:
        """The targets the student scores of the batch it reads."""
        return self.student.scored_tokens(batch)

    def row_tokens(self, batch: Batch) -> int | None:
        """The tokens each row of the batch the student reads holds."""
        return self.student.row_tokens(batch)

    def admit(self, batch: Batch) -> None:
        """Admit the batch's values as the student does (`Objective.admit`), and the teacher's own view
        where the batch carries one (`teacher_view`): its tokens as the teacher admits its own, each
        student position paired with a teacher position that predicts the student's target
        (`_refuse_misaligned`)."""
        self.student.admit(batch)
        if (view := teacher_view(batch)) is not None:
            self.teacher.admit(view)
            _refuse_misaligned(batch, view)

    @property
    def clocked_admission(self):
        return self.student.clocked_admission

    def admit_shapes(self, batch: Batch) -> None:
        """Delegate post-`DeviceStep` shape admission to the student objective, and refuse a teacher view
        whose stated positions (`TEACHER_POSITIONS`) do not place each of the student's tokens."""
        self.student.admit_shapes(batch)
        places = batch.get(TEACHER_POSITIONS)
        if TEACHER_TEXT in batch and places is not None and np.shape(places) != np.shape(batch[TEXT_KEY]):
            raise ValueError(f"a teacher's view (`{TEACHER_TEXT}`) places each of the student's "
                             f"{np.shape(batch[TEXT_KEY])} tokens in it (`{TEACHER_POSITIONS}`), got "
                             f"{np.shape(places)}")

    def admit_device(self, batch: Batch) -> jax.Array | None:
        """The post-`DeviceStep` verdict on the batch's values (`Objective.admit_device`), whose host
        admission the step's `DeviceStep`s pass by (`compiler.admit_batch`): the student's, and where the
        batch carries the teacher's own view (`teacher_view`) the teacher's of it, its ids within the
        teacher's table (`InputSpec.within`, row 19675: a prefix only the teacher reads went unchecked), and
        each student position's pairing with it, as `admit` checks them (`_misaligned`, row 19426)."""
        verdicts = [self.student.admit_device(batch)]
        if (view := teacher_view(batch)) is not None:
            inputs = self.teacher.inputs
            verdicts += [self.teacher.admit_device(view), None if inputs is None else inputs.within(view),
                         ~jnp.any(_misaligned(batch, view)[1])]
        held = [verdict for verdict in verdicts if verdict is not None]
        return functools.reduce(jnp.logical_and, held) if held else None

    def model_flops(self, model, batch: Batch) -> float:
        """The student's forward, the frozen teacher's and the feature projections' on the batch's real
        tokens, the teacher's on its own view's where the batch carries one (`teacher_view`); `model` is
        unread, each component counting its own."""
        return (self.student.model_flops(None, batch) + self.teacher.model_flops(None, self._taught(batch))
                + self._projected_flops(batch))

    def training_flops(self, model, batch: Batch) -> float:
        """The student's forward and backward, the projections' three passes, and the teacher's forward
        alone, on its own view where the batch carries one: its collection takes no gradient."""
        return (self.student.training_flops(None, batch) + self.teacher.model_flops(None, self._taught(batch))
                + 3 * self._projected_flops(batch))

    @staticmethod
    def _taught(batch: Batch) -> Batch:
        """The batch the teacher reads: its own view (`teacher_view`), else the student's."""
        view = teacher_view(batch)
        return batch if view is None else view

    def _projected_flops(self, batch: Batch) -> float:
        from dew.nn.flops import projection_flops
        lengths = self.real_lengths(batch)
        return sum(projection_flops(lengths, *shape) for shape in self._projection_shapes)

    @functools.cached_property
    def _projection_shapes(self) -> tuple[tuple[int, int], ...]:
        """Each feature pair's projection, `[student, teacher]` widths, as `init` makes them (its one traced
        draw, `drawn_shapes`): none where the pair's widths agree."""
        if not self.features:
            return ()
        return tuple(leaf.shape for leaf in self.drawn_shapes()["params"].get(PROJECTIONS, {}).values())

    def run_tokenizer(self) -> Tokenizer | None:
        """The student's tokenizer, whose record a saved distillation loads as."""
        return self.student.run_tokenizer()

    def inference_record(self) -> JSON:
        """The student's record: a saved distillation loads as the student it trained, on the
        student's own tree, the teacher and the projections left unread (`UNREAD`)."""
        record = self.student.inference_record()
        if not isinstance(record, dict):
            return record
        return {**record, UNREAD: [list(path) for path in NOT_STUDENT]}

    def program_key(self) -> tuple[ProgramModule, ...]:
        """The student's modules, then the teacher's, which the step does not train and which run their own
        passes whatever count the run draws for the student (`ProgramModule.counted`). The step reads both
        models' whole logits (`predict`), so no head of either is fused."""
        teacher = (program._replace(trained=False, counted=False) for program in self.teacher.program_key())
        return tuple(program._replace(head_fused=False)
                     for program in (*self.student.program_key(), *teacher))

    @property
    def reads_pass_counts(self) -> bool:
        """Its loss runs the student at a microbatch's count, as the student's own loss does (`predict`);
        the frozen teacher runs its own passes (`ProgramModule.counted`)."""
        return self.student.reads_pass_counts

    def counted_forward(self, module: nn.Module) -> str | None:
        """The method the student's loss reads `module` by, which takes a call's count."""
        return self.student.counted_forward(module)

    def substitute(self, modules: Sequence[nn.Module]) -> None:
        count = len(self.student.program_key())
        self.student.substitute(modules[:count])
        self.teacher.substitute(modules[count:])

    def tiles_first(self, templated: Callable[[], bool]) -> bool:
        """Whether a cold fit search starts its heads at their tile: as its student's does, which `tile_head`
        moves the teacher's beside (row 17565: none, and its search climbed a rung its student's skips)."""
        return self.student.tiles_first(templated)

    def tile_head(self, tile: tuple[int, int] | None = None) -> str | None:
        """Tile the student's head, the vocabulary head this objective trains, and the teacher's alike, so
        neither model's loss holds its whole logits and the full KL reads both a tile at a time (row 9067);
        under the full KL, None, moving nothing, where it would still read their whole logits
        (`_reads_heads`), the step the same program (row 10997)."""
        moved = self.student.tile_head(tile)
        self.teacher.restore_head(head_tile_of(self.student), fused=False)
        if moved is not None and self.divergence == "full" and not self._reads_heads():
            # Only a head that kept its whole logits moves, which it keeps again.
            self.restore_head(None, fused=True)
            return None
        return moved

    def _reads_heads(self) -> bool:
        """Whether the full KL reads both models' final states through their heads a slice of positions at a
        time (`chunked.head_distillation`), the tile rung and the step reading this one answer: each predicts
        by its head (`Objective.predicts_by_head`) and computes it tiled, as one matrix (`head_tile_of`,
        which reads what a trace found of the head, `Objective.output_table`); else it reads their whole
        logits."""
        return all(model.predicts_by_head and head_tile_of(model) is not None
                   for model in (self.student, self.teacher))

    def restore_head(self, tile: tuple[int, int] | None, *, fused: bool) -> None:
        self.student.restore_head(tile, fused=fused)
        self.teacher.restore_head(tile, fused=False)

    def _prune_teacher(self, teacher: Variables) -> Variables:
        """`teacher`'s tree without the leaves it shares with the student's frozen ones (`shared_frozen`),
        and without its `params` where those were all it held of them."""
        if not self.shared_frozen or "params" not in teacher:
            return teacher
        remaining = _without_pruned(teacher["params"], self.shared_frozen)
        if remaining:
            return {**teacher, "params": remaining}
        return {name: value for name, value in teacher.items() if name != "params"}

    def _validate_shared(self, student: Variables, teacher: Variables | None, *,
                         require_teacher_leaves: bool, drawn: bool = False) -> None:
        """Refuse a `shared_frozen` path that is no frozen leaf of the student's (`FROZEN`; a fresh draw's,
        `drawn`, holding its frozen leaves among its parameters, `_shared_leaf`), is trainable there too, or
        that the teacher holds as another leaf, by shape and dtype (`_leaf_spec`, no host leaf read); one
        `teacher` holds none of where its leaves are `require_teacher_leaves`."""
        if not self.shared_frozen:
            return
        frozen = student.get(FROZEN)
        if not drawn and not isinstance(frozen, Mapping):
            raise ValueError("shared_frozen shares the student's frozen leaves, and it holds none (FROZEN)")
        student_params = student.get("params")
        teacher_params = teacher.get("params") if isinstance(teacher, Mapping) else None
        for path in self.shared_frozen:
            s_leaf = _shared_leaf(student, path)
            if s_leaf is None or isinstance(s_leaf, Mapping):
                raise ValueError(f"shared_frozen path {'/'.join(path)!r} is no frozen leaf of the student's")
            if (isinstance(frozen, Mapping) and isinstance(student_params, Mapping)
                    and at_path(student_params, path) is not None):
                raise ValueError(f"shared_frozen path {'/'.join(path)!r} cannot also be trainable in params")
            t_leaf = at_path(teacher_params, path) if isinstance(teacher_params, Mapping) else None
            if t_leaf is None:
                if require_teacher_leaves:
                    raise ValueError(
                        f"shared_frozen path {'/'.join(path)!r} is missing from teacher['params']")
                continue
            if isinstance(t_leaf, Mapping):
                raise ValueError(f"shared_frozen path {'/'.join(path)!r} is not a leaf in teacher['params']")
            s_spec, t_spec = _leaf_spec(s_leaf), _leaf_spec(t_leaf)
            if s_spec != t_spec:
                raise ValueError(
                    f"shared_frozen path {'/'.join(path)!r} differs between student FROZEN {s_spec} "
                    f"and teacher['params'] {t_spec}")

    def _shared_leaves(self, params: Variables) -> Variables:
        """The `shared_frozen` leaves at their paths, by reference, each read where the student's tree holds
        it: at its path (`_shared_leaf`), or in a run's bank (a placed run's, a host step's snapshot), its row
        read where it lies (`_student_row`). A tree whose runs a pipeline holds stacked by stage is read on
        its stored layers (`_stored`), each a row of its stage's (`StoredRow`): a bank's plan is one stage's,
        which finds none of them (row 20966)."""
        from dew.nn.backbones.layer_names import stage_count

        if stage_count(params) > 1:
            params = _stored(self.student, self.student_variables(params)) or {}
        leaves: dict[tuple[str, ...], object] = {}
        sites: tuple[DecoderBank, ...] | None = None
        for path in self.shared_frozen:
            leaf = _shared_leaf(params, path)
            if leaf is None:
                if sites is None:
                    sites = self.student.bank_sites(thaw(self.student_variables(params)))
                leaf = _student_row(params, path, sites)
            if leaf is None or isinstance(leaf, Mapping):
                raise ValueError(f"shared_frozen path {'/'.join(path)!r} is missing from the student's tree")
            leaves[path] = leaf
        return unflatten_dict(leaves)

    def _teacher_sites(self, teacher: Variables, shared: Variables, stages: int = 1
                       ) -> tuple[DecoderBank, ...]:
        """The teacher's stacks over its own tree beside the student's leaves it reads (`shared`,
        `_shared_leaves`), each by its layer's shape: one plan of its runs for the banks a host layout makes
        of its tree and for its step's join of them (`_teacher_variables`), or over more `stages` than one for
        the runs a pipeline's state stacks by stage."""
        shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), shared,
                              is_leaf=bank_row)
        if stages > 1:
            return self.teacher.stage_sites(_beside(teacher, shapes), stages)
        with _teacher_scanned():
            return self.teacher.bank_sites(_beside(teacher, shapes))

    def _teacher_variables(self, params: Variables) -> Variables:
        """The teacher's variables as its step's model reads them, its `shared_frozen` leaves the student's
        own (`_shared_leaves`): each at its path; where a pipeline's state stacks the two models' runs by
        stage, both read on their stored layers in the runs the teacher's reads (`_on_stages`); or where the
        teacher's layers are fetched from host memory, in the run its scan fetches the layer in
        (`_teacher_sites`, `StackView.run_of`), whatever its own tree holds of that run (`_joined_run`):
        stacked from the layers' paths, the run would be a second bank of them (row 19304). Read as values: a
        frozen row a host step's snapshot stacks beside its run's moving rows lies in a bank its pullback
        differentiates, which the teacher trains none of."""
        from dew.nn.backbones.layer_names import holds_banks, stage_count

        teacher = params[TEACHER]
        if not self.shared_frozen:
            return teacher
        student = jax.lax.stop_gradient(self.student_variables(params))
        shared = self._shared_leaves(student)
        if (stages := stage_count(params)) > 1:
            return _on_stages(self.teacher, _beside(_stored(self.teacher, teacher) or {}, shared), stages)
        if not (on_host((teacher, shared)) or holds_banks(teacher.get("params"))):
            return _beside(teacher, held_read(shared))
        sites = self._teacher_sites(teacher, shared)
        runs: dict[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], dict[int, dict]] = {}
        apart: dict[tuple[str, ...], object] = {}
        for path, leaf in flatten_dict(shared).items():
            site = _site_of(sites, path)
            located = None if site is None else site.view.run_of(path[len(site.namespace)])
            if site is None or located is None:
                apart[path] = held_read(leaf)
                continue
            keys, row, layers = located
            held = runs.setdefault((site.namespace, keys, layers), {})
            held.setdefault(row, {})[path[len(site.namespace) + 1:]] = leaf
        joined = _beside(teacher, unflatten_dict(apart))
        for (namespace, keys, layers), held in runs.items():
            joined = _joined_run(joined, namespace, keys, layers, held)
        return joined

    def held_variables(self) -> Variables | None:
        """Return the student's held tree, if any, with the teacher's under `teacher` (omitting any
        `shared_frozen` leaves so host-backed storage never streams duplicates): each on its stored layers
        (`_stored`) where shared leaves are named and matched there, else as each holds it."""
        if self.shared_frozen:
            held, teacher = dict(_stored_held(self.student) or {}), _stored_held(self.teacher)
        else:
            held, teacher = dict(self.student.held_variables() or {}), self.teacher.held_variables()
        if teacher is not None:
            if self.shared_frozen:
                self._validate_shared(held, teacher, require_teacher_leaves=True)
                teacher = self._prune_teacher(teacher)
            held[TEACHER] = teacher
        return held or None

    def init(self, key: jax.Array, variables: Variables | None = None) -> Variables:
        """Both models' trees, each drawn from its held one, or from `variables` where given, a teacher it
        names none of from its own: an empty one draws both anew, as a draw of their axes asks
        (`Objective.parameter_axes`; row 17556: it drew each over its held, unboxed tree, whose axes a rank-3
        expert bank lost)."""
        fresh_draw = variables is not None and not variables
        # Each model's tree handed to its own draw as it is, which cuts a stage-split store onto its stored
        # layers as its trainer records the cut (`Objective._initialized`).
        if variables is None:
            student_held = self.student.held_variables()
            teacher_held = self.teacher.held_variables()
        else:
            held = dict(variables)
            teacher_held = held.pop(TEACHER, {} if fresh_draw else None)
            student_held = held
        student_key, teacher_key, projection_key = jax.random.split(key, 3)
        student_tree = self.student.init(student_key, student_held)
        if self.shared_frozen and not fresh_draw and teacher_held is not None:
            from dew.nn.backbones.layer_names import StoredRow, stored_layers

            # Matched to the student's drawn leaves on its stored layers read lazily (`stored_layers`), no
            # row read; the leaves it shares pruned (`_prune_teacher`), then the rows it keeps alone cut as
            # they are read (`StoredRow.cut`), so a shared row is never read, a host bank's fetched least of
            # all (row 20984: every row was cut before the shared ones were pruned).
            teacher_held = stored_layers(self.teacher, teacher_held, lazily=True)
            self._validate_shared(student_tree, teacher_held, require_teacher_leaves=variables is None)
            kept = jax.tree.map(lambda leaf: leaf.cut() if isinstance(leaf, StoredRow) else leaf,
                                self._prune_teacher(teacher_held),
                                is_leaf=lambda leaf: isinstance(leaf, StoredRow))
            # The teacher's held tree handed whole, its shared leaves the student's own, so its init draws
            # none of them; then held without them (`_prune_teacher`): one copy, the student's.
            given = _beside(kept, self._shared_leaves(student_tree))
            teacher_tree = self._prune_teacher(self.teacher.init(teacher_key, given))
        elif self.shared_frozen:
            # A teacher drawn anew: each leaf it shares drawn as the student's is, refused otherwise, then
            # held as the student's alone; the student's frozen leaves among its parameters where it is drawn
            # anew too (`fresh_draw`, its axes' draw).
            drawn = self.teacher.init(teacher_key, teacher_held)
            self._validate_shared(student_tree, drawn, require_teacher_leaves=True, drawn=fresh_draw)
            teacher_tree = self._prune_teacher(drawn)
        else:
            teacher_tree = self.teacher.init(teacher_key, teacher_held)
        tree = {**student_tree, TEACHER: teacher_tree}
        if not self.features:
            return tree
        # A pair's widths decide whether it needs a projection, which only
        # a forward pass can say; the shapes come from an abstract one.
        inputs = self.inputs
        if inputs is None:
            raise ValueError("feature distillation requires the student's InputSpec")
        probe = {inputs.sample.key: jnp.zeros((1, *inputs.sample.shape), jnp.int32)}
        _, _, student, teacher, _ = jax.eval_shape(
            self._predictions, tree, probe, Step(jnp.zeros((), jnp.int32), key, None))
        projections = dict(tree["params"].get(PROJECTIONS, {}))
        for index, (own, other) in enumerate(zip(student.hidden, teacher.hidden, strict=True)):
            name = f"projection_{index}"
            if own.shape[-1] != other.shape[-1] and name not in projections:
                projections[name] = nn.initializers.lecun_normal()(
                    jax.random.fold_in(projection_key, index),
                    (own.shape[-1], other.shape[-1]), jnp.float32)
        if projections:
            tree["params"] = {**tree["params"], PROJECTIONS: projections}
        return tree

    def bank_sites(self, store: Variables) -> tuple[DecoderBank, ...]:
        """The student's stacks over its own tree, and the frozen teacher's below its collection
        (`DecoderBank.root`), which a run banks where they lie (`dew.training.execution.banked_frozen`), so
        the teacher's layers reach the device one at a time as its scan reads them; none of a model whose
        tree `store` holds none of (a held tree's, `Objective.held_variables`, of a model drawn afresh)."""
        teacher, student = store.get(TEACHER, {}), self.student_variables(store)
        teacher_sites = () if "params" not in teacher else _rooted(
            self._teacher_sites(teacher, self._shared_leaves(store)))
        return (*(self.student.bank_sites(student) if student else ()), *teacher_sites)

    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """The student's runs a pipeline over `stages` stacks (`Objective.stage_sites`), which its tree,
        the run's without the teacher and the projections, holds where the run's does, and the frozen
        teacher's below its collection (`DecoderBank.root`), planned over the leaves it shares too: each
        stage's devices hold that stage's layers of both. On one stage the teacher's runs are banks
        (`bank_sites`)."""
        student = self.student.stage_sites(self.student_variables(store), stages)
        teacher = store.get(TEACHER, {})
        if stages == 1 or "params" not in teacher:
            return student
        return (*student, *_rooted(self._teacher_sites(teacher, self._shared_leaves(store), stages)))

    def student_variables(self, params: Variables) -> Variables:
        """Return the student's own tree, without the teacher or the feature projections.

        The student's methods read this tree, and a distilled checkpoint
        passes it on to a plain student run.
        """
        return without(params, NOT_STUDENT)

    def looped(self, variables: Variables) -> tuple[LoopGathering, Variables] | None:
        """The student's looped decoder and its own variables (`Objective.looped`), cut from the student's
        tree, the one whose loop the step runs gathered or not (row 17557: a distillation said none, so its
        plan never read its student's block gathered); the frozen teacher's loop trains nothing."""
        return self.student.looped(self.student_variables(variables))

    def loop_input_shape(self, batch: Batch) -> tuple[int, int] | None:
        """The student's decoder's [rows, tokens] a microbatch (`Objective.loop_input_shape`)."""
        return self.student.loop_input_shape(batch)

    def training_record(self) -> dict[str, JSON]:
        """`Objective.training_record`, its student's and teacher's records among it, and the recipe its
        teacher's forward computes in (`TEACHER_RECIPE`, `_teacher_numerics`): none, or the run's where its
        resume took it (`resumed`); the student's is the run's numerics' record, which a resume reads beside
        it (row 17561)."""
        recipe = _run_recipe() if self._teacher_in_recipe else None
        return {**super().training_record(), TEACHER_RECIPE: recipe}

    def _student_training(self, training: JSON) -> tuple[bool, JSON]:
        """Whether a saved student training record or checkpoint envelope is present in `training`, and the
        record handed to `self.student.resumed` / `resumed_training`: the student's nested `"student"` entry
        with any absent trainer-owned checkpoint metadata filled from `checkpoint_training_envelope` (so a
        student's own saved field is never overwritten by a colliding top-level metadata key, while wrapper
        attributes never mask trainer metadata), or a non-dict binding verbatim."""
        if not isinstance(training, dict):
            return False, None
        envelope = checkpoint_training_envelope(training)
        if "student" not in training:
            return (True, envelope) if envelope else (False, None)
        student = training["student"]
        return True, ({**envelope, **student} if isinstance(student, dict) else student)

    def resumed(self, training: JSON) -> Self:
        """`Objective.resumed`: compose the student's resumed objective (`self.student.resumed`) with a
        teacher matching the saved recipe (`saved_teacher_recipe`), returning `self` when neither changes."""
        in_recipe = isinstance(training, dict) and saved_teacher_recipe(training) is not None
        has_student, student_record = self._student_training(training)
        resumed_student = self.student.resumed(student_record) if has_student else self.student
        if in_recipe == self._teacher_in_recipe and resumed_student is self.student:
            return self
        variant = copy.copy(self)
        variant._teacher_in_recipe = in_recipe
        if resumed_student is not self.student:
            variant._bind_student(resumed_student)
        return variant

    def resumed_training(self, training: JSON) -> JSON:
        """Canonical resume binding: the resolved teacher recipe composed with the student's own canonical
        binding when `self.student.resumed` changes it; subclasses overriding `resumed` keep the full
        saved training record."""
        if type(self).resumed is not DistillationObjective.resumed:
            return super().resumed_training(training)
        binding: dict[str, JSON] = {
            TEACHER_RECIPE: saved_teacher_recipe(training) if isinstance(training, dict) else None,
        }
        has_student, student_record = self._student_training(training)
        if has_student and self.student.resumed(student_record) is not self.student:
            binding["student"] = self.student.resumed_training(student_record)
        return binding

    def model_variables(self, variables: Variables) -> Variables:
        """Return the student's model tree, without the teacher or the feature projections."""
        return self.student.model_variables(self.student_variables(variables))

    def _student_step(self, step: Step) -> Step:
        return replace(step, ema=None if step.ema is None else self.student_variables(step.ema))

    def _predictions(self, params: Variables, batch: Batch, step: Step, *, correct: bool = False
                     ) -> tuple[Loss, Aux[Effects], Prediction, Prediction, jax.Array | None]:
        """Score the student in the step's mode and the frozen teacher in evaluation mode, each with its
        whole logits where the divergence reads every column (`full`) off them, and none where it reads the
        sampled ids' likelihoods alone (`selected`), each loss scoring its head as it trains; where the full
        KL reads both heads (`_reads_heads`), both heads in one pass a slice of positions at a time
        (`chunked.head_distillation`): the teacher's final states read without its head, and the student's
        head scored with the teacher's beside it, its prediction holding the teacher's reading
        (`Prediction.distilled`). Where the batch carries the teacher's own view (`teacher_view`), the
        teacher reads it, and what it gives is read at each student position's paired teacher position
        (`_pairs`), laid as the student's tokens lie (`gather_positions`), before either head's terms;
        with the positions it pairs (None where the teacher reads the student's tokens). With `correct`, the
        student's prediction holds each target's top-1 correctness (`Prediction.correct`)."""
        # The full KL reads every column: a slice of positions at a time from the final states through
        # both heads where it reads them (`_reads_heads`), else the whole logits (an adapted model scores
        # through more than its head, row 10983). Each head is read whether or not, so what it is is known
        # before a tile rung asks.
        student_variables = self.student_variables(params)
        teacher_variables = self._teacher_variables(params)
        tables = None
        if self.divergence == "full":
            own = self.student.output_table(student_variables)
            theirs = self.teacher.output_table(teacher_variables)
            tables = None if own is None or theirs is None or not self._reads_heads() else (own, theirs)
        whole = self.divergence == "full" and tables is None
        # The frozen teacher runs its own passes: the count a run drew for the student's microbatch
        # (`LOOP_PASSES`) is the student's, which a teacher of no loop, or of another, never reads. Where
        # the batch carries the teacher's own view, it reads that, each student position paired with one
        # of its positions.
        view = teacher_view(batch)
        taught = ({name: value for name, value in batch.items() if name != LOOP_PASSES} if view is None
                  else view)
        pairs = None if view is None else _Pairs(*(jnp.asarray(each) for each in _pairs(batch, view)))
        layers = tuple(teacher_layer for teacher_layer, _ in self.features)
        student_step, teacher_step = self._student_step(step), replace(step, ema=None, training=False)
        student_layers = tuple(student_layer for _, student_layer in self.features)
        if tables is None:
            if self.ce_gate == "none":
                statistics, aux, student = self.student.predict(
                    student_variables, batch, student_step, train=step.training, layers=student_layers,
                    logits=whole, correct=correct)
            else:
                statistics, aux, student = self.student.predict(
                    student_variables, batch, student_step, train=step.training, layers=student_layers,
                    logits=whole, ce_gate=self.ce_gate, correct=correct)
            with _teacher_numerics(in_recipe=self._teacher_in_recipe), self.teacher.boxes():
                _, _, teacher = self.teacher.predict(teacher_variables, taught, teacher_step, train=False,
                                                     layers=layers, logits=whole)
            if (student.logits is not None and teacher.logits is not None
                    and student.logits.shape[-1] != teacher.logits.shape[-1]):
                raise ValueError(
                    f"the KL compares the two distributions column by column, so the "
                    f"teacher and the student share a tokenizer and a vocabulary; the "
                    f"student scores {student.logits.shape[-1]} ids and the teacher "
                    f"{teacher.logits.shape[-1]}")
            if pairs is None:
                return statistics, aux, student, teacher, None

            def paired(value: jax.Array, like: jax.Array) -> jax.Array:
                return gather_positions(value, pairs.at, like=like)

            teacher = Prediction(
                None if teacher.logits is None or student.logits is None
                else paired(teacher.logits, student.logits),
                paired(teacher.losses, student.losses), paired(teacher.weights, student.weights),
                tuple(paired(own, like) for own, like in zip(teacher.hidden, student.hidden, strict=True)))
            return statistics, aux, student, teacher, token_placed(pairs.aligned, student.weights)
        # The language model's head, imported where a run reads it: a distillation's domain imports no
        # language model's.
        from dew.objectives.lm.chunked import head_distillation

        with _teacher_numerics(in_recipe=self._teacher_in_recipe), self.teacher.boxes():
            final, states = self.teacher.final_states(teacher_variables, taught, teacher_step, layers=layers)
        # Where its final or a paired layer's states are not finite the teacher gives nothing there.
        kept = functools.reduce(jnp.logical_and, (jnp.all(jnp.isfinite(state), axis=-1) for state in states),
                                jnp.all(jnp.isfinite(final), axis=-1))
        tile = head_tile_of(self.student)
        assert tile is not None
        scheduled = _schedule(self.temperature)(step.step)

        def terms(hidden: jax.Array, targets: jax.Array, weights: jax.Array, predict: bool):
            temperature = (1.0 if not callable(self.temperature) and self.temperature == 1
                           else jnp.asarray(scheduled, at_least_fp32(jnp.result_type(hidden, final))))
            # The teacher's final states and where they are finite at each student position's paired one,
            # laid as the student's states and weights lie; a position paired with none teaches nothing.
            reference, admitted = final, kept
            if pairs is not None:
                reference = gather_positions(final, pairs.at, like=hidden)
                admitted = (gather_positions(kept, pairs.at, like=weights)
                            & token_placed(pairs.aligned, weights))
            return head_distillation(hidden, tables[0], targets, weights, reference, tables[1], admitted,
                                     temperature, tile=tile, predict=predict, gate=self.ce_gate)

        if self.ce_gate == "none":
            statistics, aux, student = self.student.predict(
                student_variables, batch, student_step, train=step.training, layers=student_layers,
                logits=False, terms=terms, correct=correct)
        else:
            statistics, aux, student = self.student.predict(
                student_variables, batch, student_step, train=step.training, layers=student_layers,
                logits=False, terms=terms, ce_gate=self.ce_gate, correct=correct)
        assert student.distilled is not None
        if pairs is None:
            teacher = Prediction(None, student.distilled.reference_losses, student.weights, states,
                                 final=final)
            return statistics, aux, student, teacher, None
        states = tuple(gather_positions(own, pairs.at, like=like)
                       for own, like in zip(states, student.hidden, strict=True))
        teacher = Prediction(None, student.distilled.reference_losses, student.weights, states)
        return statistics, aux, student, teacher, token_placed(pairs.aligned, student.weights)

    def _distance(self, student: jax.Array, teacher: jax.Array) -> jax.Array:
        """The pair's per-position feature distance, `[B, S]`, in the pair's common dtype, at least fp32."""
        # MaxText's distillation_utils.py:418-436.
        dtype = at_least_fp32(jnp.result_type(student, teacher))
        student, teacher = student.astype(dtype), teacher.astype(dtype)
        if self.feature_loss == "cosine":
            return optax.cosine_distance(student, teacher, epsilon=1e-6)
        return jnp.mean(jnp.square(student - teacher), axis=-1)

    def loss(self, variables: Variables, batch: Batch, step: Step
             ) -> tuple[Ratio | RoutedStatistics, Aux[Effects]]:
        """The student's own loss mixed with the teacher's soft targets over the student's token mass, the
        student's router terms (a mixture's balance and z-loss, `RoutedStatistics`) kept beside it as its own
        loss keeps them, each over its own count (`reduce_loss`; row 9071: refused)."""
        return self._mixed(variables, batch, step, *self._predictions(variables, batch, step))

    def _mixed(self, variables: Variables, batch: Batch, step: Step, routed: Ratio | RoutedStatistics,
               aux: Aux[Effects], student: Prediction, teacher: Prediction, aligned: jax.Array | None
               ) -> tuple[Ratio | RoutedStatistics, Aux[Effects]]:
        """`loss` of the two models' predictions (`_predictions`), which a validation also scores the
        student's metrics off (`_validation_pass_scores`)."""
        statistics = prediction_of(routed)
        # The terms' dtype: the losses', at least fp32, so a float64 run keeps float64 throughout.
        dtype = at_least_fp32(jnp.result_type(student.losses, teacher.losses))
        alpha, temperature, beta = (jnp.asarray(_schedule(weight)(step.step), dtype) for weight in
                                    (self.alpha, self.temperature, self.beta))
        # Every term is summed with the student's weights and divided by its
        # mass, the teacher's reported loss included (MaxText's
        # distillation_utils.py:492-547 and :562-566).
        weights = student.weights.astype(dtype)
        # The teacher's terms over the student's targets' count, whatever mass its own loss holds (a loss that
        # weighs its targets by their probability over those weights, `ProbabilityWeights.normalized`).
        counted = jax.lax.stop_gradient(self.row_mean(weights, batch).total)
        # A position where anything the teacher gives is non-finite, its scores or a paired layer's
        # states, is left out of every term, each made finite before any arithmetic so no NaN reaches a
        # gradient through the masked branch.
        states = teacher.hidden if self.features else ()
        finite = jnp.isfinite(teacher.losses)
        for state in (*states, *(() if teacher.logits is None else (teacher.logits,))):
            finite = finite & jnp.all(jnp.isfinite(state), axis=-1)
        divergence = None
        if student.distilled is not None:
            # Both heads read in one pass, which gives where the teacher's logits, its loss and its paired
            # layers' states are finite, so a tiled head leaves out the positions the whole logits do (row
            # 10984).
            divergence, finite = student.distilled.divergence, student.distilled.finite
        # A position paired with none of the teacher's (`TEACHER_POSITIONS`' -1, a row's padding) is taught
        # nothing, and counted apart from the teacher's non-finite ones.
        paired = jnp.ones_like(finite) if aligned is None else aligned
        finite = finite & paired
        teacher_losses = jnp.where(finite, teacher.losses, 0)
        scored = weights * finite
        if self.divergence == "full":
            if divergence is None:
                assert teacher.logits is not None and student.logits is not None
                held = jnp.where(finite[..., None], teacher.logits, 0)
                divergence = categorical.kl_divergence(student.logits / temperature, held / temperature)
            soft = self.row_mean(divergence, batch, weights=scored).total
            estimate = soft
        else:
            # log pi_s(y) - log pi_t(y) at the sampled y, the reward the student's log-likelihood is
            # weighted by (its score function); the estimate itself is reported.
            ratio = teacher_losses.astype(dtype) - student.losses.astype(dtype)
            soft = self.row_mean(jax.lax.stop_gradient(ratio) * -student.losses.astype(dtype), batch,
                                 weights=scored).total
            estimate = self.row_mean(jax.lax.stop_gradient(ratio), batch, weights=scored).total
        anchored = alpha * temperature ** 2 * soft
        # The student's own metrics with their statistics, and each term the ratio its mean is over the
        # student's targets, which a split step pools.
        reported: dict[str, jax.Array | Pooled] = {
            **aux.metrics, **aux.pooled, "distill/alpha": alpha,
            "distill/temperature": temperature,
            "distill/kl": Ratio(estimate, counted),
            "distill/soft_loss": Ratio(temperature ** 2 * soft, counted),
            "distill/teacher_loss": Ratio(self.row_mean(teacher_losses, batch, weights=scored).total,
                                          counted),
            "distill/teacher_nonfinite": jnp.sum(weights * (paired & ~finite)),
            **({} if aligned is None else {"distill/teacher_unaligned": jnp.sum(weights * ~aligned)})}
        if self.features:
            projections = variables["params"].get(PROJECTIONS, {})
            distances = []
            for index, (own, other) in enumerate(zip(student.hidden, states, strict=True)):
                if own.shape[-1] != other.shape[-1]:
                    projection = projections[f"projection_{index}"]
                    own = accumulated(jnp.matmul, own.astype(at_least_fp32(jnp.result_type(own, projection))),
                                      projection)
                distances.append(self._distance(own, jnp.where(finite[..., None], other, 0)))
            feature = (self.row_mean(jnp.stack(distances), batch, rows=1, weights=scored).total
                       / len(self.features))
            anchored = anchored + beta * feature
            reported.update({"distill/beta": beta, "distill/feature": Ratio(feature, counted)})
        student_scale = 1 if self.additive else (1 - alpha)
        if isinstance(routed, RoutedStatistics):
            # The teacher's terms a term of their own over the student's targets' count, beside its loss of
            # its own mass, whatever that is (its targets' probability weights: `ProbabilityWeights`).
            own = replace(statistics, total=student_scale * statistics.total)
            scaled_extra = tuple(replace(term, total=student_scale * term.total)
                                 for term in routed.prediction_terms)
            mixed = replace(routed, prediction=own, prediction_terms=scaled_extra,
                            auxiliary=(*routed.auxiliary, Ratio(anchored, counted)))
        else:
            # One mass, the student's targets' count, for its own loss and the teacher's terms.
            mixed = replace(routed, total=student_scale * statistics.total + anchored)
        return mixed, replace(aux, metrics=reported)

    def reduce_loss(self, stats: Ratio | RoutedStatistics) -> tuple[jax.Array, jax.Array]:
        """The objective value of the mixed statistics: the student's own reduction, which adds its router
        terms to the mixed token loss where it has any (`RoutedStatistics`)."""
        if isinstance(stats, RoutedStatistics):
            if not stats.routed:
                return reduce_routed(None, stats)
            if isinstance(self.student, _Balanced):
                return reduce_routed(self.student.balance, stats)
            return reduce_routed(None, stats)
        return super().reduce_loss(stats)

    def apply_effects(self, variables: Variables, effects: Effects) -> Variables:
        return self.student.apply_effects(self.student_variables(variables), effects)

    def projected(self, params: Variables, *, updated: bool) -> Variables:
        """The student's projection of its own parameters; the feature projections as they are."""
        own = self.student_variables({"params": params})["params"]
        return {**params, **self.student.projected(own, updated=updated)}

    def _student_lm(self):
        from dew.objectives.lm.objective import LMObjective

        student_obj: object = self.student
        return student_obj if isinstance(student_obj, LMObjective) else None

    def _validation_pass_losses(self, params, batch: Batch, step: Step):
        from dew.batch import LOOP_PASSES
        from dew.objectives.passes import PassReports, map_val_passes

        student_lm = self._student_lm()
        assert student_lm is not None

        def score_depth(depth: jax.Array):
            loss_result = self.loss(params, {**batch, LOOP_PASSES: depth}, replace(step, training=False))
            return loss_result[0] if isinstance(loss_result, tuple) else loss_result

        main, by_depth, depths = map_val_passes(
            student_lm.val_passes, student_lm.val_primary_pass, score_depth)
        return main, PassReports(tuple((by_depth[d], None) for d in depths), depths=depths)

    def _validation_pass_scores(self, params, batch: Batch, step: Step):
        """The mixed validation loss and the student's scores (`evaluate`'s) at each of its LM's `val_passes`
        depths, both off one prediction of the student a depth (row 19698: the loss and the metrics each ran
        the student at every depth, in two programs), its scores what its LM reports of that prediction
        (`LMObjective.prediction_scores`)."""
        from dew.batch import LOOP_PASSES
        from dew.objectives.passes import PassReports, map_val_passes

        student_lm = self._student_lm()
        assert student_lm is not None
        scores_of = student_lm.prediction_scores
        assert scores_of is not None
        evaluating = replace(step, training=False)

        def score_depth(depth: jax.Array):
            dated = {**batch, LOOP_PASSES: depth}
            predicted = self._predictions(params, dated, evaluating, correct=True)
            statistics, _ = self._mixed(params, dated, evaluating, *predicted)
            student = predicted[2]
            return statistics, scores_of(student.losses, student.weights, student.correct)

        (main, scores), by_depth, depths = map_val_passes(
            student_lm.val_passes, student_lm.val_primary_pass, score_depth)
        return main, (scores, PassReports(tuple(by_depth[d] for d in depths), depths=depths))

    def validation_loss(self, variables: Variables, batch: Batch, step: Step):
        if self.student_validation:
            return self.student.validation_loss(self.student_variables(variables), batch,
                                                self._student_step(step))
        from dew.objectives.passes import with_primary_pass

        student_lm = self._student_lm()
        dated = (batch if student_lm is None
                 else with_primary_pass(batch, student_lm.val_passes, student_lm.val_primary_pass))
        return super().validation_loss(variables, dated, step)

    def _validation_report(self, variables: Variables, batch: Batch, step: Step, *, loss: bool,
                           evaluate: bool) -> tuple[Ratio | RoutedStatistics | None, Artifacts | None]:
        if self.student_validation:
            return self.student._validation_report(self.student_variables(variables), batch,
                                                   self._student_step(step), loss=loss, evaluate=evaluate)
        student_lm = self._student_lm()
        if loss and student_lm is not None and student_lm.val_passes:
            # Its loss at each of its student's LM's `val_passes` depths, from its own programs: alone, or
            # with the student's scores off the same prediction a depth where those are what the student's
            # `evaluate` reports of it (`LMObjective.prediction_scores`); else beside the student's own
            # `evaluate`, its artifacts matched by depth (rows 19757, 19760, 19813).
            weights = self.evaluation_variables(variables, step)
            if evaluate and student_lm.prediction_scores is not None:
                return self.program("val_pass_scores", self._validation_pass_scores)(weights, batch, step)
            statistics, losses = self.program("val_pass_losses", self._validation_pass_losses)(weights, batch,
                                                                                               step)
            return statistics, losses.beside(self.evaluate(variables, batch, step)) if evaluate else losses
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)

    def _reports_by_program(self, *, loss: bool, evaluate: bool) -> bool:
        if self.student_validation:
            return self.student._reports_by_program(loss=loss, evaluate=evaluate)
        student_lm = self._student_lm()
        if loss and student_lm is not None and student_lm.val_passes:
            # The student's own `evaluate` may read the batch on the host.
            return not evaluate or student_lm.prediction_scores is not None
        return super()._reports_by_program(loss=loss, evaluate=evaluate)

    def evaluate(self, params: Variables, batch: Batch, step: Step) -> Artifacts | None:
        return self.student.evaluate(self.student_variables(params), batch, self._student_step(step))

    @property
    def draws_preview(self) -> bool:
        """The student's, whose preview this one is."""
        return self.student.draws_preview

    def preview_refusal(self) -> str | None:
        """The student's, whose preview this one is."""
        return self.student.preview_refusal()

    def preview(self, params: Variables, batch: Batch, step: Step, *,
                scored: Artifacts | None = None) -> Artifacts | None:
        return self.student.preview(self.student_variables(params), batch, self._student_step(step),
                                    scored=scored)

    def preview_programs(self, params: Variables, batch: Batch, step: Step, *, scored: bool) -> None:
        self.student.preview_programs(self.student_variables(params), batch, self._student_step(step),
                                      scored=scored)

    def build_task(self, variables: Variables, *, processor: Processor | Omitted | None = OMITTED):
        """Return the student's task, without the teacher."""
        return self.student.build_task(self.student_variables(variables), processor=processor)
