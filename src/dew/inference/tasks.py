"""Tasks that hold a model, its weights and its host processing for repeated generation.

A task holds what a generation needs besides the request itself: the native
model, a frozen variables mapping and, when the source ships one, the host
processor that turns text and media into `ModelInputs`. A call takes the same
typed controls training uses (`Sampling`, `BlockProcess`) and returns the
typed records the sampling kernels produce. `bind` returns the same task over
other weights, so a training loop can draw from a policy snapshot without
holding the trainer's mutable mapping. The task uses the array buffers of the
variables it is given without copying them, so do not mutate, donate or
delete those buffers while the task is using them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import json
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Concatenate,
    Literal,
    NamedTuple,
    Protocol,
    Self,
    TypedDict,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from flax import linen as nn
from flax.core import FrozenDict, freeze
from jax.sharding import NamedSharding, PartitionSpec as P
from jax.typing import ArrayLike, DTypeLike

from dew import _records
from dew._cache import persist_compilations
from dew._coordination import agreed, spanned, within
from dew._files import is_uri, staged
from dew._records import (
    ADDED,
    JSON,
    UNREAD,
    earlier_fields,
    integer,
    json_value,
    record as named_fields,
    strings,
    text as named,
)
from dew.batch import (
    COORDINATES_FIELD,
    PARAMETER_ROOTS,
    POSITIONS_FIELD,
    VALIDITY_FIELD,
    Variables,
    thaw,
    unboxed,
    under_roots,
)
from dew.diffusion.block import BlockProcess, CanvasGeneration, refuse_non_denoiser
from dew.diffusion.discrete import MDLM_STEPS, Confident, DiscreteProcess, Unmask, refuse_causal
from dew.interop.sources import SourceReference
from dew.interop.weights import Storage, decodes_products, decoding_storage, for_products
from dew.layout import laid_coordinates, token_positions, token_validity
from dew.nn.backbones.layer_names import scanned_store, stacked_by_stage
from dew.nn.host_memory import fetched_with_layers
from dew.nn.inputs import (
    Media,
    ModelInputs,
    default_placement,
    local_rows,
    mesh_of,
    pad_token_rows,
    request_key,
)
from dew.nn.kernels import generation
from dew.nn.numerics import Numerics
from dew.nn.progress import END, Progress
from dew.nn.projections import packed_beside, packed_like, packed_owned, staged_owned, training_split
from dew.nn.protocols import (
    Bounded,
    CacheCapacity,
    Layered,
    MergedCapacity,
    StatesVocabulary,
    TokenModel,
    cache_ceiling,
    logits_width,
    prediction_depths,
    refuse_prefix,
)
from dew.sampling import decoding, vocabulary
from dew.sampling.decoding import Stopping, id_row
from dew.sampling.solvers import Solver
from dew.sampling.text import Generation, Sampling, decoded_rows, generate, refuse_redrawn, row_texts
from dew.telemetry.profile import region

if TYPE_CHECKING:
    from jax.sharding import Mesh
    from jax.tree_util import KeyPath
    from jaxlib._jax import Device

    from dew.checkpoints import Checkpoints
    from dew.checkpoints._legacy import Migration

    # A run processor's tokenizer is read through its methods alone, so image generation, which builds none,
    # reads no tokenizer library (tests/test_imports.py's optional backends).
    from dew.data.text import HFTokenizer, Tokenizer
    from dew.distributed.host import HostPlacement
    from dew.distributed.placement import Layout, MeshSpec
    from dew.interop.decoder_parts import MaskedWalk
    from dew.nn.backbones.decoder_stages import Stacking
    from dew.objectives.base import Objective
    from dew.quantization import Quantization
    from dew.registry import ModelConfig

_log = logging.getLogger(__name__)

Rows = ModelInputs | ArrayLike | Sequence[Sequence[int]]
Conversation = Sequence[Mapping[str, object]]
"""One conversation's messages, each a mapping of its role and content, as a chat template reads them."""
Request = str | Sequence[str] | Conversation | Rows

SHAPE_BUCKETS = tuple(1 << exponent for exponent in range(21))
"""The shapes a text request is rounded up to: powers of two.

Every distinct prompt width, budget and continuation count costs its own XLA
compile of several seconds. To share compiles, a call pads the prompt on the
left, behind the attention mask, to the smallest bucket that holds it and is
at least 64. It rounds the budget up to the next power of two and trims the
extra decode steps off the result. The call's cache is the padded prompt plus
the rounded budget, rounded up again, and the call uses it in place of the
model's whole `max_seq_len`, up to the longest cache it admits (`cache_ceiling`:
the context its checkpoint states, past the cache it opens by default). The
number of rows is not bucketed. A request whose buckets would exceed that
ceiling keeps its own shapes, so the model refuses exactly the requests it
would refuse without buckets. A request with
media or multi-axis positions also keeps its own shapes.
"""


def length_ladder(top: int, smallest: int, rungs: int) -> tuple[int, ...]:
    """The lengths a task that scores whole requests compiles its passes at, shortest first: `top`, the
    layout's window, so a request at the training window reads training's shape, and its quarters, `rungs`
    of them at most (a budget's, `dew.decision.task.Budget.lengths`) and none shorter than `smallest`, the
    shortest row the layout lays out. Each length is a few programs, which the task compiles once, rather
    than one per power of two of every request's length, rows and options: a coarse ladder, a pass padding
    its rows to the next rung (`dew.decision.task.Decide.pass_shapes`)."""
    return tuple(sorted({max(min(smallest, top), top >> (2 * step)) for step in range(rungs)}))


@runtime_checkable
class Processor(Protocol):
    """Interface for a loaded source's host processor, which prepares requests and decodes tokens.

    Calling it turns text, with optional images, into `ModelInputs`.
    `decode` turns token rows into one string per row, `encode` one text into its ids, with the
    special tokens a sequence carries or without, `spelling` a row of ids into the text the
    tokenizer's own decode gives it, its special tokens spelled out, and `bos_id` is the id a
    sequence starts with, or None.
    """

    def __call__(self, text: str | Sequence[str], *, images: Media | None = None) -> ModelInputs: ...

    def decode(self, tokens: ArrayLike) -> list[str]: ...

    def encode(self, text: str, *, specials: bool) -> list[int]: ...

    def spelling(self, ids: Sequence[int]) -> str: ...

    def chat(self, messages: Conversation) -> ModelInputs: ...

    @property
    def bos_id(self) -> int | None: ...


def prepared_inputs(processor: Processor | None, request: Request, *, images: Media | None) -> ModelInputs:
    """Turn a request into `ModelInputs`, tokenizing text through `processor`.

    Token rows pass through with their ids and row order unchanged; only text
    and a conversation reach the processor, a conversation rendered by its
    chat template and continued from the assistant's turn (`Processor.chat`).
    """
    if (isinstance(request, Sequence) and not isinstance(request, str) and request
            and all(isinstance(message, Mapping) for message in request)):
        if processor is None:
            raise ValueError("a conversation is rendered by its processor's chat template: pass processor= "
                             "where the task is built, or request ModelInputs or token rows")
        if images is not None:
            raise ValueError("a conversation carries its images in its messages' content parts")
        return processor.chat([message for message in request if isinstance(message, Mapping)])
    if isinstance(request, str):
        text = [request]
    elif isinstance(request, Sequence) and request and all(isinstance(entry, str) for entry in request):
        text = [entry for entry in request if isinstance(entry, str)]
    else:
        text = None
    if text is not None:
        if processor is None:
            raise ValueError("text requests need a processor: pass processor= where the task is built, "
                             "as objective.pipeline(state, processor=source.processor) does, or request "
                             "ModelInputs or token rows")
        return processor(text, images=images)
    if images is not None:
        raise ValueError(
            "images travel with text through the processor; prepared rows carry them in ModelInputs"
        )
    if isinstance(request, ModelInputs):
        return ModelInputs.from_value(request)
    if isinstance(request, Sequence):
        rows = [row for row in request if not isinstance(row, (str, Mapping))]
        if len(rows) != len(request):
            raise ValueError("a request cannot mix text prompts and numeric token rows")
        # ModelInputs reads the rows by `dew.batch.token_id`'s law.
        return ModelInputs.from_value(rows)
    # A resident array stays where it is; a global one cannot be fetched.
    return ModelInputs.from_value(request)


def generation_budget(requested: int | None, default: int | None, max_length: int | None,
                      prompt_width: int) -> int:
    """The tokens a request generates: the ones it asks for, else its task's
    default `max_new_tokens`, else what its task's `max_length` leaves past
    the request's `prompt_width` tokens (the prompt rows' width, padding
    included). A task call and a server size a request alike through it."""
    if requested is not None:
        return requested
    if default is not None:
        return default
    if max_length is not None:
        if type(max_length) is not int or max_length < prompt_width:
            raise ValueError("source max_length must be an integer at least as large as the prompt width")
        return max_length - prompt_width
    raise ValueError("max_new_tokens is required; the source declares no default budget")


def shape_bucket(value: int, smallest: int) -> int:
    """Return the smallest shape bucket that holds `value`, never below `smallest`."""
    for bucket in SHAPE_BUCKETS:
        if bucket >= value and bucket >= smallest:
            return bucket
    return value


def _bucketed(inputs: ModelInputs, budget: int, ceiling: int | None, opened: int | None = None
              ) -> tuple[ModelInputs, int, int | None]:
    """Return the request at bucket shapes: padded inputs, scan trips and cache capacity.

    A request whose buckets pass the ceiling keeps its own shapes, and so
    does one carrying media or logical positions: a filler slot holds no
    media feature and no multi-axis coordinate. Either takes a cache of its
    own size (`_own_capacity`) where the model's default cache (`opened`,
    its `max_seq_len`) does not hold it, within the ceiling; else a capacity
    of None, the model's own cache. A request whose real tokens pass the
    cache it is given is refused where it is refused today
    (`dew.sampling.text`, which counts its real tokens, not its padding).
    One-axis positions, which every source processor's text rows carry, pad
    like validity: the filler is invalid, so its position is never read, and
    the real tokens keep theirs.
    """
    if ceiling is None or budget < 1:
        return inputs, budget, None
    own = _own_capacity(inputs.tokens.shape[1] + budget, ceiling, opened)
    # The rows' layout, their coordinates or their flat fields (`laid_coordinates`): one document a row.
    laid = laid_coordinates(inputs.token_fields)
    positions = token_positions(inputs.token_fields)
    if (set(inputs.token_fields) - {VALIDITY_FIELD, POSITIONS_FIELD, COORDINATES_FIELD} or inputs.conditioning
            or (laid is not None and laid.segments is not None)
            or (positions is not None and positions.shape != inputs.tokens.shape)):
        return inputs, budget, own
    width = shape_bucket(inputs.tokens.shape[1], 64)
    trips = shape_bucket(budget, 1)
    capacity = shape_bucket(width + trips, 64)
    if capacity > ceiling:
        return inputs, budget, own
    return _padded(inputs, width), trips, capacity


def _own_capacity(need: int, ceiling: int, opened: int | None) -> int | None:
    """The cache a request of `need` slots keeping its own shapes takes (`_bucketed`), its padding among
    them: whole 64-slot tiles of it, the ceiling where they pass it (its real tokens, which a padded row
    holds fewer of, checked against it as against any cache, `dew.sampling.text`), where the model's
    default cache (`opened`) does not hold it; None, the model's own cache, where that holds it (one
    program for every such request)."""
    if opened is not None and need <= opened:
        return None
    return min(-(-need // 64) * 64, ceiling)


def _padded(inputs: ModelInputs, width: int) -> ModelInputs:
    """Return `inputs` left-padded to `width` slots, with the filler marked invalid, laid out again
    (`ModelInputs.laid`): this process's rows (`local_rows`, never a row another holds), padded on the host
    as `generate`'s check reads them there, so padding one runs no program on the devices (a preview's,
    compiled ahead with its run, `options.collecting`)."""
    extra = width - inputs.tokens.shape[1]
    if extra < 1:
        return inputs
    tokens = local_rows(inputs.tokens)
    valid = token_validity(inputs.token_fields)
    valid = np.ones(tokens.shape, bool) if valid is None else local_rows(valid)
    positions = token_positions(inputs.token_fields)
    left = ((0, 0), (extra, 0))
    fields = {VALIDITY_FIELD: np.pad(valid, left),
              **({} if positions is None else {POSITIONS_FIELD: np.pad(local_rows(positions), left)})}
    return replace(inputs, tokens=np.pad(tokens, left), token_fields=fields).laid()


@functools.cache
def cache_sized(model: nn.Module, capacity: int | None) -> nn.Module:
    """Return `model` with a decode cache of `capacity` slots, one model per capacity.

    A `CacheCapacity` model gives the same model at another cache size, a
    wrapper sizing the decoder it holds; any other model keeps its own cache.
    The models are kept because the model is a static argument of the
    compiled generation: one object per capacity is one compile per
    capacity rather than one per call.
    """
    if capacity is None or not isinstance(model, CacheCapacity):
        return model
    return model.with_cache_capacity(capacity)


@functools.cache
def merge_sized(model: nn.Module, capacity: int) -> nn.Module:
    """Return `model` with a decode cache of `capacity` slots whose rows merge into `model`'s own (a
    server's prompt bucket, `serving_kernel.rows_prefilled`), one model per capacity: its leaves as that
    cache holds them where it states them (`MergedCapacity`), else as `cache_sized` gives it."""
    if isinstance(model, MergedCapacity):
        return model.with_merged_capacity(capacity)
    return cache_sized(model, capacity)


def _requested(generated: Generation, budget: int, padding: int) -> Generation:
    """`_cut` of `generated` to `budget` tokens past its first `padding` slots, through a program of Dew's,
    which a run compiles ahead with the generation it cuts (`options.collecting`); `generated` itself where
    neither cuts."""
    if not padding and generated.behavior_log_probs.shape[1] == budget:
        return generated
    from dew.nn.kernels.options import program

    return program(_cut, static_argnames=("budget", "padding"))(generated, budget=budget, padding=padding)


def _cut(generated: Generation, budget: int, padding: int) -> Generation:
    """Return `generated` cut back to the shapes the caller asked for.

    A bucket pads the prompt on the left and scans past the budget, so the
    filler comes off the front of the rows and the extra trips off the back.
    A row the scan stopped in one of those trips did not stop inside the
    budget: it reaches the caller at the budget's length, unterminated,
    which is what the unbucketed scan reports for it.
    """
    trips = generated.behavior_log_probs.shape[1]
    lengths = generated.lengths
    return replace(generated,
                   tokens=generated.tokens[:, padding:generated.tokens.shape[1] - trips + budget],
                   lengths=jnp.minimum(lengths, budget),
                   terminated=generated.terminated & (lengths <= budget),
                   behavior_log_probs=generated.behavior_log_probs[:, :budget],
                   raw_log_probs=generated.raw_log_probs[:, :budget],
                   boundaries=None if generated.boundaries is None else generated.boundaries[:, :budget],
                   head_ids=None if generated.head_ids is None else generated.head_ids[:, :budget],
                   head_log_probs=(None if generated.head_log_probs is None
                                   else generated.head_log_probs[:, :budget]))


def declared_objective(record: Mapping[str, object]) -> type[Objective]:
    """The objective class a step's inference declaration `record` names (`Checkpoints.artifact`): where a
    saved run's readers, its export's fingerprint and its publication read it (`SavedRun.objective`,
    `dew.interop.saved_sources.step_records`)."""
    from dew.registry import objectives

    return objectives[named(record['objective'], 'objective')]


class _Legacy(NamedTuple):
    """How a step holds a model's leaves an earlier Dew wrote otherwise (`SavedRun._legacy`)."""

    migration: Migration
    compacted: Mapping[tuple[str, ...], tuple[KeyPath, jax.ShapeDtypeStruct]]
    """Each leaf the step holds more rows of, by the model's path: its path in the step and the model's
    shape of it."""


@dataclass(frozen=True)
class _StepPath:
    """A leaf's path in a step's tree, carried as a leaf through the projections a read of it makes
    (`SavedRun._placed_rows`)."""

    path: KeyPath


@dataclass(frozen=True)
class SavedRun:
    """One checkpoint of a run, pinned, as every loader of a run reads it (a task's `from_run`,
    `Pretrained.from_run`, `Adapter.from_run`, `dew export`): its inference declaration, not the
    training configuration, the objective that wrote it, and the exact step it is, which the
    weights are read at too (`variables`), so a step saved meanwhile cannot pair one step's
    declaration with another's weights. A loader reconstructs its own components from the record
    (`saved_settings`, `saved_model`)."""

    directory: str
    record: Mapping[str, object]
    step: int

    @property
    def precision(self) -> Numerics | None:
        """The numerics the run's step trained in (`Objective.inference_record`,
        `dew.nn.numerics.Numerics`); None for a record written before it named them."""
        from dew.registry import from_record

        recorded = self.record.get("precision")
        return None if recorded is None else from_record(Numerics, named_fields(recorded, "precision"))

    @property
    def kernels(self) -> tuple[tuple[str, str], ...]:
        """The kernel choices the run's step pinned, by choice: a saved model's attention kernel, its field
        until row 11938, which its declaration holds as its run's (`earlier_shapes`); a choice retired since
        left out; none for a record that names none."""
        recorded = self.record.get("kernels")
        if recorded is None:
            return ()
        # A choice retired since the step was saved, read without (`_records.retired_kernels`).
        pins = _records.retired_kernels(named_fields(recorded, "kernels"))
        return tuple(sorted((choice, named(kernel, f"kernels.{choice}")) for choice, kernel in pins.items()))

    def formed[TaskT](self, built: Callable[[], TaskT]) -> TaskT:
        """The task `built` makes from this run (`from_saved`), under the numerics its step trained in and the
        kernels it pinned where it traces under them (`InItsForm`); a task of another class reads `precision`
        itself. The pins hold as it is built, for a load lays the weights it owns out as the kernels its
        calls trace under read them (`decoder_stages.decoding`, row 20000)."""
        with pinned_kernels(self.kernels):
            task = built()
        if not isinstance(task, InItsForm) or (task.precision, task.kernels) == (self.precision,
                                                                                  self.kernels):
            return task
        return replace(task, precision=self.precision, kernels=self.kernels)

    @classmethod
    def pinned(cls, directory: str, step: int | str | None = None, trust: Sequence[str] = (), *,
               mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None) -> SavedRun:
        """The selected checkpoint of the run in `directory` (`selected`), so every reader of a run (a task,
        `dew.pipeline`, `dew export`) pins the one step, with its record's paths named where this host
        holds them, as a reader that opens them needs (`here`, its releases written where a loader places
        the weights, `mesh` and `layout`); a reader of the weights and the model record alone pins
        `selected`.
        A task loaded from it compiles into the persistent cache (`persist_compilations`). `trust` names
        the packages outside Dew whose modules the record may import (`dew.registry.imported`)."""
        return cls.selected(directory, step, trust).here(mesh=mesh, layout=layout, trust=trust)

    @classmethod
    def selected(cls, directory: str, step: int | str | None = None, trust: Sequence[str] = ()) -> SavedRun:
        """The checkpoint of the run in `directory` a reader pins (`pinned`), read as its record states it:
        `step`, or where none is asked the step its task loads by default (`SavedRunTask.default_step`),
        its latest unless the task names another; what a pool agrees on before any process writes what its
        record reads (`saved_sources.pinned_run`), and what a reader of its weights and model record alone
        pins (`dew.lora.Adapter.from_run`)."""
        run = cls.at(directory, step, trust)
        task = run.objective.saved_task
        chosen = (task.default_step(directory) if step is None and task is not None
                  and issubclass(task, SavedRunTask) else None)
        if chosen is None:
            return run
        again = cls.at(directory, chosen, trust)
        if again.objective.saved_task is not task:
            raise ValueError(f"step {chosen} of {directory}, which its task loads by default, was written by "
                             f"{again.objective.__name__}, whose task is another; load a step with `step`")
        return again

    @classmethod
    def at(cls, directory: str, step: int | str | None = None, trust: Sequence[str] = ()) -> SavedRun:
        """The checkpoint of the run in `directory` at `step`, its latest where None, whatever step its task
        loads by default (`pinned`), its record as its checkpoint states it: the step an average of runs reads
        (`dew.checkpoints.averaged`), whose weights and model record no path of this host's holds. A reader
        that opens the record's paths (a processor's, a tokenizer's) names them where this host holds them
        (`here`)."""
        from dew.checkpoints import Checkpoints
        persist_compilations()
        with Checkpoints(directory) as checkpoints:
            step = checkpoints.pinned(step)
            record = saved_artifact(checkpoints, step, trust)
        if record is None:
            raise ValueError("this checkpoint's objective declares no inference record; declare "
                             "Objective.inference_record, or call objective.pipeline(state)")
        return cls.declared(str(directory), record, step)

    def here(self, *, mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None,
             trust: Sequence[str] = ()) -> SavedRun:
        """This step with each path its record names within a release of a saved run that this host lacks
        (the release its training host read, which the step names, `RELEASE_SOURCES`) named within this
        host's release of that run, written here where a loader places the weights (`mesh`, `layout`;
        `saved_sources.releases_here`), a path the run holds a copy of read from the run. Every process of a
        pool calls it on the one step."""
        from dew.interop.saved_sources import releases_here

        return replace(self, record=releases_here(self.record, mesh=mesh, layout=layout, trust=trust,
                                                  run=self.directory))

    @classmethod
    def declared(cls, directory: str, record: Mapping[str, object], step: int) -> Self:
        """The step `step` of the run in `directory` whose inference declaration is `record`, in the shapes
        Dew writes now (`earlier_shapes`), refused where it describes no model or records fields its
        objective does not write: the one check of a declaration, a run's (`at`) and a release's
        (`dew.inference.models.ReleasedRun`)."""
        if 'unrecorded' in record:
            raise ValueError(f"this run's checkpoints describe no model to load: {record['unrecorded']}")
        objective = declared_objective(record)
        declared = frozenset() if objective.settings is None else settings_fields(objective.settings)
        from dew.interop.saved_sources import RELEASE_SOURCES

        stray = set(record) - {'objective', 'model', 'precision', 'kernels', UNREAD, RELEASE_SOURCES,
                               *declared}
        if stray:
            raise ValueError(f"this {objective.__name__} run records fields its objective does not write: "
                             f"{sorted(stray)}")
        return cls(directory, record, step)

    @property
    def objective(self) -> type[Objective]:
        """The objective class the run trained, which its record names (`declared_objective`)."""
        return declared_objective(self.record)

    def averaged(self, ema: bool | None) -> bool:
        """Whether the variables `variables(ema=ema)` reads are the run's average: never where its average is
        its frozen reference (`Objective.ema_is_reference`), else `ema` where given, else whether the step
        stored one."""
        if self.objective.ema_is_reference or ema is not None:
            return self._averaged(ema, None)
        return self._averaged(ema, self._held)

    def _averaged(self, ema: bool | None, stored: Mapping[str, object] | None) -> bool:
        """`averaged`, from the step's stored fields where it reads them."""
        if self.objective.ema_is_reference:
            return False
        return ema if ema is not None else stored is not None and stored.get("ema") is not None

    def stored(self, *, ema: bool | None) -> Variables:
        """The model's variables at this step as `variables` reads them, each the shape and dtype it is
        stored in (`jax.ShapeDtypeStruct`), read off the step's metadata, no value read: the storage a load
        compares its own with (`_NativeTextTask._restored`)."""
        from dew.batch import merge, without

        stored = self._held
        variables = without(stored["variables"], self.unread)
        averages = (without(stored["ema"], self.unread) if self._averaged(ema, stored) and stored.get("ema")
                    else None)
        return self._as_built(self.objective.model_tree(variables if averages is None
                                                        else merge(variables, averages)))

    def placement(self, *, mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None
                  ) -> HostPlacement:
        """Where `variables` places this step's variables onto `layout` over `mesh`, read off the step once
        and resolved at the step's own paths and collections, the parts its record names unread left out
        (`dew.checkpoints.Checkpoints.placement`), then projected with the model's part `variables` gives
        (`Objective.model_tree`): each leaf where a read of the step places it, which the model's tree, a
        part of the run's, could not resolve by its own paths (row 15075: a PPO policy's leaves, read by
        `params/...`, missed the axes its run boxed at `params/policy/...`). A load that holds its weights
        on the host places a copy of them by it, the step there or gone."""
        from dew.checkpoints import Checkpoints

        with Checkpoints(self.directory) as checkpoints:
            resolved = checkpoints.placement(self.step, mesh=mesh, layout=layout, unread=self.unread)
            placed = self._placed_rows(checkpoints, resolved.mesh, resolved.layout)
        # Each leaf at the path the model holds it by, as `variables` hands it (`_as_built`), one whose rows a
        # migration takes where the layout places the model's count of them.
        return resolved.projected(lambda tree: self._as_built(self.objective.model_tree(tree), placed))

    def variables(self, *, ema: bool | None, mesh: MeshSpec | Mesh | None = None,
                  layout: Layout | None = None, param_dtype: DTypeLike | Storage | None = None,
                  parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS,
                  on_host: bool = False) -> Variables:
        """The model's variables at this step, as every run loader reads them: an objective whose
        average is its frozen reference gives the trained weights whatever `ema` asks
        (`Objective.ema_is_reference`), and one that nests the model beside other networks gives the
        model's own part (`Objective.model_tree`), trained and frozen collections together; the parts
        the record names unread (`UNREAD`) are neither placed nor read. The other arguments are
        `Checkpoints.variables`'."""
        from dew.checkpoints import Checkpoints
        from dew.distributed.placement import MeshSpec as DefaultMesh, device_mesh

        objective = self.objective
        with Checkpoints(self.directory) as checkpoints:
            variables = checkpoints.variables(
                step=self.step, ema=False if objective.ema_is_reference else ema, mesh=mesh, layout=layout,
                param_dtype=param_dtype, parameter_roots=parameter_roots, unread=self.unread, on_host=on_host)
            # Read in the step's geometry, each leaf whose rows a migration takes then placed where the layout
            # places the model's count of them (`_placed_rows`).
            placed = None if on_host else self._placed_rows(
                checkpoints, device_mesh(DefaultMesh() if mesh is None else mesh), layout)
        return self._as_built(objective.model_tree(variables), placed)

    def for_model(self, model: nn.Module, *, ema: bool | None, mesh: MeshSpec | Mesh | None = None,
                  layout: Layout | None = None, param_dtype: DTypeLike | Storage | None = None,
                  on_host: bool = False) -> Variables:
        """The run's variables in a form the chosen model can multiply without rounding its inputs."""
        variables = self.variables(ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype,
                                   on_host=on_host)
        return for_products(model, variables, param_dtype)

    def _placed_rows(self, checkpoints: Checkpoints, mesh: Mesh | None, layout: Layout | None
                     ) -> Variables | None:
        """Where each leaf the step holds more rows of than the model (`_migration`) lands once its rows are
        taken: derived by `layout` over `mesh` on the model's shape of it, at the leaf's own path in the step
        under the axes the step's modules boxed, apart from where the step's count of them was placed (row
        17320), each read off the step with the migration (`_legacy`); None where the step holds none such or
        the read places nothing (no mesh)."""
        from flax.traverse_util import unflatten_dict

        from dew.distributed.placement import Layout as DefaultLayout
        from dew.nn import sharding

        compacted = self._legacy.compacted
        if not compacted or mesh is None:
            return None
        chosen = DefaultLayout() if layout is None else layout
        with sharding.boxed(checkpoints.boxed_axes(self.step)):
            return unflatten_dict({names: NamedSharding(mesh, chosen.leaf_spec(mesh, at, shape))
                                   for names, (at, shape) in compacted.items()})

    def _as_built(self, tree: Variables, placed: Variables | None = None) -> Variables:
        """`tree`, the model's part of the step as the step holds it (its variables, their shapes or their
        placement, `variables`, `stored`, `placement`), as the run's model holds it (`_migration`): a step an
        earlier Dew wrote holds a loop memory's tables under their earlier names and a message clock's with a
        row a knot, which every read of it hands back as the model holds them, as its resume restores them
        (rows 17204, 17181)."""
        from dew.checkpoints._legacy import migrated

        return migrated(tree, self._migration, placed)

    @property
    def _migration(self) -> Migration:
        """How the step holds the leaves of the model its record names that an earlier Dew wrote otherwise
        (`checkpoints._legacy.migration`, `_legacy`)."""
        return self._legacy.migration

    @functools.cached_property
    def _held(self) -> Variables:
        """The step's stored leaves' shapes and dtypes (`Checkpoints.stored`), its average's among them, read
        off its metadata once for every read of them: its average, its stored shapes and how an earlier Dew
        held them (`averaged`, `stored`, `_legacy`; row 17436: each opened the step again)."""
        from dew.checkpoints import Checkpoints

        with Checkpoints(self.directory) as checkpoints:
            return checkpoints.stored(self.step)

    @functools.cached_property
    def _legacy(self) -> _Legacy:
        """How the step holds the model's leaves an earlier Dew wrote otherwise (`_legacy_of`), read off its
        metadata once."""
        return self._legacy_of(self._held)

    def model_shapes(self, held: Variables) -> Variables:
        """The model's part of `held`, the step's leaves' shapes and dtypes as a checkpointer read them
        (`Checkpoints.stored`: its local tier's, or its persistent one's), as the run's model holds them,
        those an earlier Dew wrote otherwise migrated (`_legacy_of`; row 17554: a local copy's memory tables
        under their earlier names reached a resume's held shapes as stored)."""
        from dew.checkpoints._legacy import migrated

        return migrated(self.objective.model_tree(held["variables"]), self._legacy_of(held).migration, None)

    def _legacy_of(self, step_held: Variables) -> _Legacy:
        """How `step_held`, the step's stored leaves (`Checkpoints.stored`), holds the model's leaves an
        earlier Dew wrote otherwise (`checkpoints._legacy.migration`) and, for each leaf it holds more rows
        of, its path in the step and the model's shape of it: the model drawn as shapes
        (`interop.drawn.declared`) only for a step holding such a leaf (`holds_legacy`); none else."""
        from dew.checkpoints._legacy import Migration, holds_legacy, migrated_paths, migration
        from dew.checkpoints._packed import _names
        from dew.interop.drawn import declared

        stored = step_held["variables"]
        held = self.objective.model_tree(stored)
        if not holds_legacy(held):
            return _Legacy(Migration({}, {}, {}), {})
        model = saved_model(self.record, None).build()
        shapes = declared(model)
        found = migration(shapes, held)
        if not found.rows:
            # Renames and drops alone: no leaf it holds more rows of to find in the step.
            return _Legacy(found, {})
        # Each model leaf's path in the step, carried through the model's projection of it and the migration's
        # paths alone (`migrated_paths`): no value migration runs over a path.
        where = migrated_paths(self.objective.model_tree(
            jax.tree_util.tree_map_with_path(lambda path, _: _StepPath(path), stored)), found)
        at = {_names(path): step.path for path, step in jax.tree_util.tree_flatten_with_path(where)[0]}
        return _Legacy(found, {names: (at[names], leaf) for path, leaf
                               in jax.tree_util.tree_flatten_with_path(shapes)[0]
                               if (names := _names(path)) in found.rows})

    @property
    def unread(self) -> tuple[tuple[str, ...], ...]:
        """The paths of the variables the run's record names unread (`UNREAD`), which no read places."""
        unread = self.record.get(UNREAD, [])
        if not isinstance(unread, list):
            raise ValueError(f"{UNREAD} must be a list of paths")
        return tuple(strings(path, UNREAD) for path in unread)


@dataclass(frozen=True, kw_only=True)
class InItsForm:
    """A task whose calls trace under the numerics its run trained in (`precision`, `traced`),
    as Dew's saved tasks do: a task built from a run (`SavedRun.formed`) takes the form the run's record
    names, and a task built otherwise, a preview's during its run's fit, traces in the form chosen
    around it."""

    precision: Numerics | None = None
    """The run's numerics its calls trace under (`dew.nn.numerics.Numerics`), as the loaded step was
    trained under them (`Objective.inference_record`): its products' precision and its ops' forms;
    None traces under the numerics in effect around the call."""

    kernels: tuple[tuple[str, str], ...] = ()
    """The kernel choices its run pinned (`SavedRun.kernels`: a saved model's attention kernel, a model's
    field until row 11938), each of which its calls trace under where the caller names none of its own
    (`dew.kernels.use`, `pinned`)."""

    @contextlib.contextmanager
    def traced(self) -> Iterator[None]:
        """The block a call of this task traces in: its run's numerics (`generation.run_precision`) and its
        run's kernel pins (`pinned`), which JAX keys its trace and compile caches on, so another policy's
        task traces its own programs."""
        with (self.pinned(), contextlib.nullcontext() if self.precision is None
              else generation.run_precision(self.precision)):
            yield

    def pinned(self) -> contextlib.AbstractContextManager[None]:
        """The block its run's kernel pins hold in (`pinned_kernels`): what a server made from it is made
        under too (`dew.inference.serving.Server.from_task`)."""
        return pinned_kernels(self.kernels)


def pinned_kernels(kernels: Iterable[tuple[str, str]]) -> contextlib.AbstractContextManager[None]:
    """The block a run's kernel pins `kernels` hold in (`SavedRun.kernels`), a choice the caller names in a
    block of its own (`dew.kernels.use`) standing over its run's."""
    from dew import _cache

    named = dict(_cache.KERNEL_CHOICES.value)
    return generation.chosen(**{choice: kernel for choice, kernel in kernels if choice not in named})


def traced_in_its_form[TaskT: InItsForm, **P, R](
        call: Callable[Concatenate[TaskT, P], R]) -> Callable[Concatenate[TaskT, P], R]:
    """`call`, a method of a task or its helper, traced under its run's numerics (`InItsForm.traced`),
    on whichever thread runs it."""
    @functools.wraps(call)
    def traced(task: TaskT, *arguments: P.args, **keywords: P.kwargs) -> R:
        with task.traced():
            return call(task, *arguments, **keywords)
    return traced


@dataclass(frozen=True)
class ResumedStep:
    """A run's own step its resume rebuilds its objective from (`dew.config.RunConfig.resumed_own`): the step
    its trainer restores (`Checkpoints.latest`, of its local tier or its persistent one), its declaration read
    as a saved run's (`run`), its variables' shapes and dtypes (`shapes`), its frozen collections among them,
    and what its loss computed beside its model (`training`, `Objective.training_record`), each through the
    trainer's own checkpointer at that one step (row 15504: a persistent tier's latest model read alone found
    none before a run's first persistent save, or another step than it restores)."""

    run: SavedRun
    shapes: Variables
    training: JSON

    @classmethod
    def of(cls, checkpoints: Checkpoints, directory: str) -> ResumedStep | None:
        """The step `checkpoints`, a run's in `directory` as its trainer opens them, restores; None where it
        restores none, or where its step declares no model (no inference record, or one its objective could
        not record): such a run resumes from its source as it started (row 15507)."""
        step = checkpoints.latest
        if step is None:
            return None
        record = saved_artifact(checkpoints, step)
        if record is None or 'unrecorded' in record:
            return None
        run = SavedRun.declared(directory, record, step)
        return cls(run, run.model_shapes(checkpoints.stored(step)), checkpoints.training(step))

    def source(self, model: nn.Module) -> ResumedSource:
        """`model`, the one this step declares as a resume builds it, as the source a run resuming from the
        step trains, naming the end-of-sequence ids its objective took from the source it started from
        (`Ending`), as the step's training record states them (`training`), so a resume's task stops as its
        start's did, whatever its preview's sampling states (row 15505: an LM resume built over the model
        alone stopped at no id); a step written before its training record held them, as its masked or
        block task recorded them, its objective's own (a causal preview's sampling may state its own). A
        masked task's walk too (`Walking`: its solver, steps, block and the end of its grid), as its step
        recorded it, which a resume whose run names no walk of its own walks by, as its start walked its
        source's (row 15505: a release's walk was replaced by MDLM's)."""
        from dew.interop.decoder_parts import MaskedWalk

        stops = self.training.get("eos_token_ids") if isinstance(self.training, dict) else None
        kind = self.run.objective.settings
        settings = None if kind is None else saved_settings(self.run.record, kind)
        match stops, settings:
            case list() as listed, _:
                eos = tuple(integer(stop, "eos_token_ids") for stop in listed)
            case _, MaskedSettings(eos_token_ids=held) | BlockSettings(eos_token_ids=held):
                eos = tuple(held)
            case _:
                eos = ()
        match settings:
            case MaskedSettings(solver=Unmask() | Confident() as solver):
                walk = MaskedWalk(solver, settings.sampling_steps, settings.block, settings.process.endpoint)
            case _:
                walk = None
        return ResumedSource(model, self.shapes, eos, walk)


@dataclass(frozen=True)
class ResumedSource:
    """A run's own step's model as its resume trains it (`ResumedStep.source`): a loaded source
    (`dew.objectives.base.Source`) over the step's shapes, which its restore fills, naming the
    end-of-sequence ids (`Ending`) and masked walk (`Walking`) the run's start took from its source."""

    model: nn.Module
    variables: Variables
    eos_token_ids: tuple[int, ...]
    masked_walk: MaskedWalk | None
    text_processor: None = None


class SavedRunTask:
    """A task a saved run loads as (`dew.objectives.base.SavedTask`): `from_run` pins the run's checkpoint
    once (`SavedRun.pinned`) and builds the task from it with the class's `from_saved`, which
    `dew.pipeline` and `dew export` call on the run they pinned themselves, in the attention form its run
    trained in where the task traces in one (`InItsForm`, `SavedRun.formed`)."""

    if TYPE_CHECKING:
        @classmethod
        def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                       layout: Layout | None = None, dtype: DTypeLike | None = None,
                       param_dtype: DTypeLike | None = None) -> Self: ...

    @classmethod
    def default_step(cls, directory: str) -> int | None:
        """The step this task loads of the run in `directory` where none is asked: its latest (None),
        unless the task names one it was fitted on (`Decide`'s calibration, of a run that ended on its
        best step)."""
        del directory
        return None

    @classmethod
    def step_records(cls, directory: str, step: int) -> tuple[epath.Path, ...]:
        """The files of the run in `directory` beside its root's own a load of its `step` reads, which an
        export of the step is a function of and a publication of it carries (`dew.io.publish`): none,
        unless the task keeps them by step (`Decide`'s calibration of each step it was fitted on)."""
        del directory, step
        return ()

    @classmethod
    def from_run(cls, directory: str, *, ema: bool | None = None, step: int | str | None = None,
                 mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None,
                 dtype: DTypeLike | None = None, param_dtype: DTypeLike | None = None,
                 trust: Sequence[str] = ()) -> Self:
        """Load the run in `directory` as this task (`from_saved`), at the step it loads by default
        (`default_step`, `SavedRun.pinned`) or at `step`. `trust` names the packages outside Dew the run's
        record may import, and the sources whose own code its load may run (a media processor's,
        `dew.registry.trusts_source`), as `trust_remote_code` does in transformers."""
        run = SavedRun.pinned(directory, step, trust, mesh=mesh, layout=layout)
        return run.formed(lambda: cls.from_saved(run, ema=ema, mesh=mesh, layout=layout, dtype=dtype,
                                                 param_dtype=param_dtype))


_EARLIER_AUTOENCODERS = {
    "sd_vae": ("dew.nn.autoencoders.sd_vae:StableDiffusionVAE", "dew.nn.autoencoders.kl:AutoencoderKL"),
    "dc_ae": ("dew.nn.autoencoders.dc_ae:DCAutoencoder", "dew.nn.autoencoders.dc_ae:DCAE"),
    "wan": ("dew.nn.autoencoders.wan:WanAutoencoder", "dew.nn.autoencoders.wan:WanVAE"),
    "rae": ("dew.nn.autoencoders.rae:RAEAutoencoder", "dew.nn.autoencoders.rae:RAE"),
    "flux2": ("dew.nn.autoencoders.flux2:Flux2Autoencoder", "dew.nn.autoencoders.kl:AutoencoderKL"),
    "qwen_image": ("dew.nn.autoencoders.qwen_image:QwenImageAutoencoder",
                   "dew.nn.autoencoders.qwen_image:QwenImageVAE"),
}
"""The built-in autoencoders an earlier run recorded by name, each the wrapper's and its module's
import paths the record names now (`earlier_shapes`)."""

def saved_artifact(checkpoints: Checkpoints, step: int, trust: Sequence[str] = ()
                   ) -> Mapping[str, object] | None:
    """The inference declaration `step` of `checkpoints`, open as its reader opened them, records, read once,
    in the shapes Dew writes now (`earlier_shapes`), the packages `trust` names and the modules of theirs it
    names imported first (`dew.registry.import_trusted` over its eager scan, `scanned_artifact`); None where
    its objective declares none. The one reader of a step's declaration: a saved run's (`SavedRun.at`), a
    resume's (`ResumedStep.of`); row 15553: a resume read it twice beside its own
    copy of the scan."""
    from dew.registry import import_trusted

    record = checkpoints.artifact(step)
    import_trusted(scanned_artifact(record), trust)
    return None if record is None else earlier_shapes(named_fields(record, 'checkpoint artifact'))


def declared_tokenizer(artifact: JSON,
                       tokenizer: Tokenizer | None) -> tuple[HFTokenizer, Mapping[str, str]] | None:
    """The tokenizer a checkpoint declaring `artifact` holds, beside the files' hashes `artifact` states
    (`tokenizer_files`): `tokenizer`, an objective's run tokenizer (`Objective.run_tokenizer`), whose files
    must be those; None where `artifact` states none. One whose files are not the declared ones is refused
    (TypeError), naming the objective's want: a wrapper that records another objective's task holds that
    one's tokenizer. The rule a save holds by (`hold_sources`) and a fit checks before its first step."""
    from dew.data.text import HFTokenizer

    match artifact:
        case {"tokenizer_files": dict(files)}:
            hashed = {str(path): str(digest) for path, digest in files.items()}
            if not isinstance(tokenizer, HFTokenizer) or tokenizer.pinned.files != hashed:
                raise TypeError("the run's record states a tokenizer's files its objective's run_tokenizer() "
                                "does not hold: an objective recording another's task returns that one's "
                                "tokenizer from run_tokenizer()")
            return tokenizer, hashed
        case _:
            return None


def hold_sources(artifact: JSON, run: str, tokenizer: Tokenizer | None) -> None:
    """Hold in the run in `run` (`held_place`), once, each source `artifact`, the step's inference declaration
    a checkpoint of the run carries, records the files of, as the one writer of such a checkpoint does
    before it writes the step (`Checkpoints.save`): `tokenizer`, the objective's own, where it records its
    files (`tokenizer_files`) and a run hands it; and a media processor's source, where it records its files
    (`processor_files`, `dew.interop.processors.Processor.source_files`), read from its source where this
    process reads it (`sources.snapshot`). Each copied by the first process (`dew.data.text.copy_checked`),
    `HELD_FILES` written last, a local run's directory published whole (`dew._files.staged`), and never
    resolved by its name again: the record keeps each source's name and files as they are, and a load finds
    the held copy by them (`dew.data.text.held_copy`) on any host, the source a run started from gone
    (row 15383). A declaration whose tokenizer's files are not `tokenizer`'s is refused: the run would hold
    another tokenizer than it records."""
    # A save handed no tokenizer (a direct one, no run's) holds none of it.
    held_sources(artifact, run, None if tokenizer is None else declared_tokenizer(artifact, tokenizer))


def held_sources(artifact: JSON, run: str, declared: tuple[HFTokenizer, Mapping[str, str]] | None) -> None:
    """`hold_sources`' writes, by the first process, of the tokenizer `declared` (`declared_tokenizer`), where
    given, and of `artifact`'s media processor's source."""
    if jax.process_index() != 0:
        return
    if declared is not None:
        held, hashed = declared
        _hold(run, lambda: epath.Path(held.pinned.directory), hashed)
    match artifact:
        case {"processor": dict(source), "processor_files": dict(files)}:
            _hold(run, lambda: epath.Path(processor_root(source)),
                  {str(path): str(digest) for path, digest in files.items()})


def processor_root(source: Mapping[str, object]) -> Path:
    """The directory a media processor's recorded `source` (`DecideSettings.processor`) reads its files
    from on this host: its snapshot's root, its subfolder within (`sources.snapshot`)."""
    from dew.interop.sources import SourceReference, snapshot
    from dew.registry import from_record

    reference = from_record(SourceReference, source)
    return snapshot(reference.name, reference.revision, weights=False)


def _hold(run: str, source: Callable[[], epath.Path], hashed: Mapping[str, str]) -> None:
    """The files `hashed` names copied from `source()`'s directory into the run in `run` (`held_place`), once:
    a place holding them whole (its `HELD_FILES`) is left, its source never read."""
    from dew.data.text import HELD_FILES, copy_checked, held_place

    target = held_place(run, hashed)
    if (target / HELD_FILES).exists():
        return
    if is_uri(run):
        copy_checked(source(), target, hashed)
        (target / HELD_FILES).write_text(json.dumps(hashed, sort_keys=True))
        return
    def held(building: Path) -> None:
        copy_checked(source(), epath.Path(building), hashed)
        (epath.Path(building) / HELD_FILES).write_text(json.dumps(hashed, sort_keys=True))

    staged(Path(target), held)


def earlier_shapes(record: Mapping[str, object]) -> Mapping[str, object]:
    """A run's record with its components in the shapes Dew writes now, every earlier shape read here
    and nowhere else (`SavedRun.pinned`), so no component keeps two readers: a decision head's
    `{"name"}` record, its class by import path or by class name alone in `dew.decision.head`, a
    built-in autoencoder's by its name with its module's bare fields (`_EARLIER_AUTOENCODERS`), a
    decision layout's by class name in `dew.decision.layout`, each read as the registry's class record
    and refused where it holds more than its name and fields (ledger 1239),
    a processor's source as its encoded string (ledger 1641), a Qwen or MiMo projector's earlier
    fields, a decoder's or kind's YaRN field beside its rope scaling and a decoder's cross-attention
    by its fields alone (`earlier_model`, ledgers 1622, 1898 and 2320), and a row of segments'
    question budgets, which it ignored and an earlier record wrote at their defaults (row 2006), and a
    step's attention form, which its numerics' forms hold now (row 2500), and a decision run's count of
    questions a row, which no task reads, and an encoder's or conditioner's class by the import path it
    has now (`dew._records.moved_record`, row 5996), and a decision layout by the one class the three it
    was one of are now (`dew._records.earlier_layout`, row 6140). A record in today's shapes
    passes as it is. Carried to 1.0, when it is deleted (ledger 1552)."""
    from dew._records import moved_record

    record = moved_record(record)
    current = dict(record)
    for key in ("head", "layout"):
        held = record.get(key)
        if isinstance(held, Mapping) and "name" in held and not set(held) <= {"name", "fields"}:
            raise ValueError(f"an earlier run's {key} names its class and its fields alone, not "
                             f"{sorted(set(held) - {'name', 'fields'})}")
    head = record.get("head")
    if isinstance(head, Mapping) and "name" in head and "class" not in head:
        name = named(head["name"], "head.name")
        current["head"] = {"class": name if ":" in name else f"dew.decision.head:{name}",
                           "fields": named_fields(head.get("fields", {}), "head.fields")}
    if isinstance(current.get("head"), Mapping):
        # The fields its head's class lost since (`REMOVED_FIELDS`: the attention kernel a head held, the
        # run's since row 11938), left out here, where a saved step and a release are read, so the head's
        # constructor (`Head.from_record`) reads today's fields alone (the API02 review).
        current["head"] = earlier_fields(json_value(current["head"], "head"))
    autoencoder = record.get("autoencoder")
    if isinstance(autoencoder, Mapping) and "name" in autoencoder and "class" not in autoencoder:
        name = named(autoencoder["name"], "autoencoder.name")
        if name not in _EARLIER_AUTOENCODERS:
            raise ValueError(f"{name!r} names no built-in autoencoder an earlier run recorded")
        wrapper, module = _EARLIER_AUTOENCODERS[name]
        fields = dict(named_fields(autoencoder.get("fields", {}), "autoencoder.fields"))
        current["autoencoder"] = {"class": wrapper,
                                  "fields": {**fields, "model": {"class": module, "fields": fields["model"]}}}
    layout = record.get("layout")
    if isinstance(layout, Mapping) and "name" in layout and "class" not in layout:
        current["layout"] = {"class": f"dew.decision.layout:{named(layout['name'], 'layout.name')}",
                             "fields": named_fields(layout.get("fields", {}), "layout.fields")}
    tokenizer = current.get("tokenizer")
    if isinstance(tokenizer, str) and "tokenizer_files" not in current:
        # A run saved before runs held their tokenizers states no hashes, and may name its tokenizer by the
        # hub snapshot directory of the host that read it: named as the pinned resolver finds it on any host,
        # its repo and commit (`dew.data.text.snapshot_here`), fetched where this host's cache lacks it. That
        # first resolution trusts the hub's files at that commit, which no recorded hash can check; the run
        # holds them from its next save (`hold_sources`).
        from dew.data.text import snapshot_here

        current["tokenizer"] = snapshot_here(tokenizer)
    from dew._records import earlier_layout

    # A layout recorded by one of the three classes before them as one class (decision-inputs.md §1).
    current = {name: earlier_layout(json_value(value, name)) for name, value in current.items()}
    laid = current.get("layout")
    fields = laid.get("fields") if isinstance(laid, Mapping) else None
    if isinstance(laid, Mapping) and isinstance(fields, Mapping) and fields.get("segments") is not None and (
            "order" not in fields) and (
            fields.get("head_max_len") is not None or fields.get("option_tokens") is not None):
        # A row of segments kept its question whole and ignored the question budgets an earlier record
        # wrote at their defaults (192 and 48) (row 2006). A record that states the row's order (2007)
        # was written since a row of segments takes its budgets, so it keeps them.
        current["layout"] = {**laid, "fields": {**fields, "head_max_len": None, "option_tokens": None}}
    processor = record.get("processor")
    if isinstance(processor, str):
        # A source's identity was an encoded string before typed component references (ledger 1641).
        from dew.interop.sources import SourceReference
        from dew.registry import to_record

        current["processor"] = to_record(SourceReference.parse(processor), SourceReference)
    laid = current.get("layout")
    fields = laid.get("fields") if isinstance(laid, Mapping) else None
    if isinstance(laid, Mapping) and isinstance(fields, Mapping):
        segments = fields.get("segments")
        if isinstance(segments, list | tuple):
            # The layout's segments, each component in today's fields (`earlier_fields`).
            migrated = earlier_fields(json_value(segments, "layout segments"))
            assert isinstance(migrated, list)
            current["layout"] = {**laid, "fields": {**fields, "segments": migrated}}
    settings = declared_objective(current).settings if "questions" in current else None
    if settings is not None and "questions" not in settings_fields(settings):
        # A decision run's most questions a row, which no task reads (a pass's question slots are its
        # windows'), recorded beside its options before the task setting went.
        del current["questions"]
    if "attention_form" in current:
        # The form a step trained in, which its numerics' forms hold now (ledger 2500).
        current["precision"] = {"forms": current.pop("attention_form")}
    if "model" in current:
        # The attention kernel its model named, the run's since (row 11938), before its field goes: a loaded
        # task traces under it (`SavedRun.kernels`), where it fell to the selector's (the API02 review).
        model = current["model"]
        if (isinstance(model, Mapping) and (pin := earlier_attention_pin(model)) is not None
                and "kernels" not in current):
            current["kernels"] = {"attention": pin}
        current = earlier_model(current)
    return current


_EARLIER_PROJECTORS = ("dew.nn.vision.qwen35:Qwen35Projector", "dew.nn.vision.mimo:MiMoProjector")
_DECODER = ("dew.nn.backbones.causal_transformer:CausalTransformer", "causal_transformer")
"""The decoder's import path and its registry alias, either of which a record names it by."""


def earlier_model(record: Mapping[str, object]) -> Mapping[str, object]:
    """A record's model with each component in today's fields (`earlier_shapes`), wherever the model
    nests it through another recorded wrapper: a Qwen or MiMo projector's earlier fields (ledger 1622),
    a decoder's and its layer kinds' YaRN field beside their rope scaling (`_one_scaling`, ledger 1898)
    and an earlier lightning layer's place (`_placed_lightning`, ledger 2564), whether the decoder names
    its class or a wrapper declares the field it fills (`MultimodalTransformer.language_model`,
    `DiffusionGemma.text`), which records its fields alone (ledger 2274). Carried until 1.0 (ledger
    1552); current constructors and source codecs accept only their current schema. Every component's
    fields its class lost since are left out (`_removed_fields`), its given and its defaulted ones."""
    def current(value):
        if isinstance(value, list | tuple):
            return [current(field) for field in value]
        if not isinstance(value, Mapping):
            return value
        component = {key: current(field) for key, field in value.items()}
        # A component record names its class; the run's model record (`ModelConfig`) names it too, and
        # holds the fields it defaulted beside the ones it was given.
        name, fields = component.get("class", component.get("name")), component.get("fields")
        if not isinstance(fields, dict):
            return component
        if isinstance(name, str) and (removed := _removed_fields(name)):
            # The fields its class lost since (`REMOVED_FIELDS`), out of those it was given and defaulted.
            fields = {key: field for key, field in fields.items() if key not in removed}
            component["fields"] = fields
            if isinstance(defaults := component.get("defaults"), Mapping):
                component["defaults"] = {key: field for key, field in defaults.items() if key not in removed}
        if name in _EARLIER_PROJECTORS and "vision_width" in fields:
            width, merge = fields.pop("vision_width"), fields.pop("merge_size")
            component["fields"] = {**fields, "hidden_size": width, "spatial_merge_size": merge,
                                   "width": width * merge ** 2, "bias": name == _EARLIER_PROJECTORS[0]}
        elif name in _DECODER:
            defaults = component.get("defaults")
            component["fields"] = _decoder_fields(fields, defaults if isinstance(defaults, Mapping) else {})
            if isinstance(defaults, Mapping):
                component["defaults"] = _one_scaling(defaults)
        elif isinstance(name, str):
            component["fields"] = _declared_decoders(name, fields)
        return component

    return {**record, "model": current(record["model"])}


def _removed_fields(name: str) -> frozenset[str]:
    """The fields the class `name` names, by import path or by a registry alias, lost since runs were saved
    with them (`dew._records.REMOVED_FIELDS`)."""
    from dew._records import REMOVED_FIELDS
    from dew.registry import KINDS

    paths = [name] if ":" in name else [kind.paths[name] for kind in KINDS if name in kind.paths]
    return frozenset().union(*(REMOVED_FIELDS.get(path, frozenset()) for path in paths))


def _declared_decoders(name: str, fields: Mapping[str, object]) -> Mapping[str, object]:
    """The fields of the component class `name` with each decoder its fields declare (`decoder_fields`)
    and record as their fields alone translated (`_decoder_fields`); unchanged where `name` names no one
    class."""
    decoders = decoder_fields(name, fields)
    return {field: (_decoder_fields(value) if field in decoders and isinstance(value, Mapping)
                    and "class" not in value else value)
            for field, value in fields.items()}


def decoder_fields(name: str, fields: Iterable[str]) -> frozenset[str]:
    """Those of `fields` the component class `name`, by import path or by its alias of any kind (a mixer's
    `attention`), declares a decoder (`dew._members.declared_type`: `MultimodalTransformer.language_model`,
    `DiffusionGemma.text`); none where `name` names no one class."""
    from dew._members import declared_type
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.registry import KINDS, imported

    named = [imported(name)] if ":" in name else [imported(kind.paths[name]) for kind in KINDS
                                                   if name in kind.paths]
    classes = [member for member in named if isinstance(member, type)]
    if len(classes) != 1:
        return frozenset()
    (owner,) = classes
    return frozenset(field for field in fields if declared_type(owner, field) is CausalTransformer)


def saved_decoders(part: Mapping[str, object]) -> list[Mapping[str, object]]:
    """The stated fields (`_stated`) of a saved model or source part and of each decoder it holds where its
    class declares one (`decoder_fields`: `MultimodalTransformer.language_model`, `DiffusionGemma.text`),
    recorded by its fields alone or by its class, the part's own first: a wrapped decoder's earlier fields,
    which `earlier_model` leaves out, read before they go (the API02 review: the root alone missed a
    wrapped decoder's)."""
    stated = _stated(part)
    name = part.get("class", part.get("name"))
    held = decoder_fields(name, stated) if isinstance(name, str) else frozenset()
    return [stated, *(decoder for field in sorted(held) if isinstance(decoder_part := stated[field], Mapping)
                      for decoder in saved_decoders(decoder_part))]


def earlier_attention_pin(model: Mapping[str, object]) -> str | None:
    """The attention kernel a saved model record named (`attention_impl`, a field until row 11938) but
    'auto': its own, else a decoder's it wraps (`saved_decoders`); None where it named none. Read by a
    step's inference declaration (`earlier_shapes`). Carried to 1.0 (ledger 1552)."""
    named = [str(kernel) for decoder in saved_decoders(model)
             if (kernel := decoder.get("attention_impl", "auto")) != "auto"]
    return named[0] if named else None

def _stated(part: Mapping[str, object]) -> Mapping[str, object]:
    """A saved part's fields as it states them: a model record's given fields over the defaults it
    recorded (`ModelConfig`), else the part's own mapping."""
    given, defaults = part.get("fields"), part.get("defaults")
    if not isinstance(given, Mapping):
        return part
    return {**(defaults if isinstance(defaults, Mapping) else {}), **given}

_LAYER_DISPATCH = ("implementation", "dispatch", "capacity_factor")
"""The routed MLP's dispatch an earlier record wrote into its value experts' fields, which run under
the layer's `Mixture` alone today (`dew.nn.value_experts.RoutedValues.mixture`, ledger 2751)."""


def _decoder_fields(fields: Mapping[str, object], defaulted: Mapping[str, object] | None = None
                    ) -> Mapping[str, object]:
    """A decoder's fields and its layer kinds' with an earlier YaRN field read as their rope scaling
    (`_one_scaling`), an earlier lightning layer's place as its stack hands it (`_placed_lightning`), an
    earlier cross-attention, IDEFICS's block recorded by its fields alone when the field declared that
    class, as its class record (`dew.nn.cross_attention.CrossBlocks`, ledger 2320), earlier value experts
    without the layer dispatch they recorded at its defaults (`_LAYER_DISPATCH`), and the prediction
    depths' final norm an earlier record left unstated as its depths built it (`_depth_norm`); the fields
    the decoder lost since left out (`_removed_fields`), a decoder a wrapper records by its fields alone
    among them (`MultimodalTransformer.language_model`, `DiffusionGemma.text`). `defaulted`, the fields a
    run's model record holds at their defaults beside them (`ModelConfig`'s), which a record by its fields
    alone holds among them."""
    removed = _removed_fields(_DECODER[0])
    fields = {key: field for key, field in fields.items() if key not in removed}
    kinds, cross, values = fields.get("kinds"), fields.get("cross_attention"), fields.get("value_experts")
    types = fields.get("layer_types")

    from dew.registry import class_record

    def kind_of(held: Mapping[str, object]) -> Mapping[str, object]:
        # A class record's fields, which a record of a kind at its defaults leaves out (`class_record`, row
        # 11823), or the kind's fields themselves.
        recorded = class_record(held)
        if recorded is None:
            return _one_scaling(held)
        return {"class": recorded[0], "fields": _one_scaling(recorded[1])}

    return _depth_norm({**_one_scaling(fields), **({"value_experts": _without_dispatch(values)}
                                                   if isinstance(values, Mapping) else {}), **({"kinds": {
        kind: _placed_lightning(kind, kind_of(held), types) if isinstance(held, Mapping) else held
        for kind, held in kinds.items()}} if isinstance(kinds, Mapping) else {}),
        **({"cross_attention": {"class": "dew.nn.cross_attention:CrossAttention", "fields": dict(cross)}}
           if isinstance(cross, Mapping) and "class" not in cross else {})}, defaulted or {})


def _depth_norm(fields: Mapping[str, object], defaulted: Mapping[str, object]) -> Mapping[str, object]:
    """A decoder's `fields` (beside those it holds `defaulted`) stating no final norm of its prediction
    depths (`CausalTransformer.mtp_final_norm`, which a record before row 17555's predates) with the one its
    depths built then where they read their streams by a gated head (`HyperConnections.head`, Qwen4-Exp's):
    the trunk's `final_norm`, which a Dew taking that head normed each depth by until the depths' norm was a
    field of its own (row 17555: such a checkpoint's depths, of no final norm under a trunk of none, resumed
    changed and served asking a norm they never held). Any other decoder's fields as they are, its depths
    normed then as now."""
    from dew.registry import class_record

    stated = {**defaulted, **fields}
    streams = stated.get("mtp_hyper_connections")
    held = (class_record(streams) or (None, streams))[1] if isinstance(streams, Mapping) else None
    if ("mtp_final_norm" in stated or not stated.get("num_nextn_predict_layers")
            or not isinstance(held, Mapping) or held.get("head") != "gated"):
        return fields
    return {**fields, "mtp_final_norm": stated.get("final_norm", True)}


_RESIDUAL_READS = "dew.nn.pass_rules:ResidualReads"
"""A residual-read rule's import path, as a loop's record names it (`Loop.rule`, a union's member)."""


def _memory_rule(held: dict[str, JSON]) -> dict[str, JSON] | None:
    """The fields of the residual-read rule `held` records (`dew.nn.pass_rules.ResidualReads`), by its class
    record or by its fields alone (every record of one holds its block size, its reads and the previous
    estimate's weight, which no messaged loop's `CrossPass` holds), where it reads memory lanes
    (`memory_lanes` past zero); None for any other mapping."""
    from dew.registry import class_record

    named, inner = class_record(held), held.get("fields")
    if named is not None:
        fields = inner if named[0] == _RESIDUAL_READS and isinstance(inner, dict) else None
    else:
        fields = held if {"block_size", "read_at", "previous_weight"} <= held.keys() else None
    if fields is None:
        return None
    lanes = fields.get("memory_lanes", 0)
    return None if isinstance(lanes, bool) or not isinstance(lanes, int) or lanes < 1 else fields


def _memory_rule_paths(value: JSON) -> Iterator[tuple[tuple[int | str, ...], dict[str, JSON], bool]]:
    """Yield `(path, fields, wrapped)` for every residual-read rule of memory lanes in `value`, in order,
    without allocating intermediate containers. Wrapped class records recurse into their field values rather
    than re-yielding `fields` as a second bare rule."""
    stack: list[tuple[tuple[int | str, ...], JSON]] = [((), value)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, list):
            stack.extend(((*path, index), node[index]) for index in range(len(node) - 1, -1, -1))
        elif isinstance(node, dict):
            fields = _memory_rule(node)
            if fields is not None and fields is not node:
                yield path, fields, True
                for key, entry in reversed(list(node.items())):
                    if key == "fields":
                        for inner_key, inner_entry in reversed(list(fields.items())):
                            stack.append(((*path, "fields", inner_key), inner_entry))
                    else:
                        stack.append(((*path, key), entry))
            else:
                if fields is not None:
                    yield path, fields, False
                for key, entry in reversed(list(node.items())):
                    stack.append(((*path, key), entry))


def stated_memory_timing(value: JSON) -> str | None:
    """The timing the first residual-read rule of memory lanes in `value` (a saved record's JSON, a step's
    inference declaration) states, None where none states one (a record before row 17554's): what a step
    this Dew saved says of its memory's timing before its tables' names are read (`Checkpoints.memory_timing`,
    row 17554's review: a writer resumed and saved under its modern names read as a reader)."""
    timing = next((fields["memory_timing"] for _, fields, _ in _memory_rule_paths(value)
                   if "memory_timing" in fields), None)
    return timing if isinstance(timing, str) else None


def record_needs_memory_timing(value: JSON) -> bool:
    """Whether `value`, a saved record's JSON (a run's, a model's, a loop's, a rule's), holds a residual-read
    rule of memory lanes stating no `memory_timing` (`dew.nn.pass_rules.ResidualReads`, whose field a record
    before row 17554's predates): one its checkpoint says the timing of (its memory's tables' names,
    `dew.nn.pass_rules.legacy_named`), which `with_record_memory_timing` states; the first one found ends the
    walk."""
    return any("memory_timing" not in fields for _, fields, _ in _memory_rule_paths(value))


def with_record_memory_timing(value: JSON, timing: str) -> JSON:
    """`value`, a saved record's JSON, with each residual-read rule of memory lanes in it that states no
    `memory_timing` (`record_needs_memory_timing`) stating `timing` ('reader' or 'writer'), by its class
    record or by its fields alone; a rule stating one, and anything else, as it is, rebuilding only ancestors
    of changed rules."""
    if timing not in ("reader", "writer"):
        raise ValueError(f"a memory's timing is 'reader' or 'writer', got {timing!r}")
    targets = {path: wrapped for path, fields, wrapped in _memory_rule_paths(value)
               if "memory_timing" not in fields}
    if not targets:
        return value
    ancestors = {path[:depth] for path in targets for depth in range(len(path))}

    def rebuild(node: JSON, path: tuple[int | str, ...]) -> JSON:
        if path in ancestors:
            if isinstance(node, list):
                node = [rebuild(entry, child) if (child := (*path, index)) in ancestors or child in targets
                        else entry for index, entry in enumerate(node)]
            elif isinstance(node, dict):
                node = {key: rebuild(entry, child) if (child := (*path, key)) in ancestors or child in targets
                        else entry for key, entry in node.items()}
        if (wrapped := targets.get(path)) is None:
            return node
        assert isinstance(node, dict)
        if wrapped:
            inner = node["fields"]
            assert isinstance(inner, dict)
            return {**node, "fields": {**inner, "memory_timing": timing}}
        return {**node, "memory_timing": timing}

    return rebuild(value, ())


_LIGHTNING = "dew.nn.mixers.lightning:LightningAttentionMixer"
"""MiniMax's lightning attention mixer's import path, as a layer kind's mixer record names it (by it or by
its alias, `dew.registry.mixers`)."""


def _placed_lightning(name: str, kind: Mapping[str, object], types: object) -> Mapping[str, object]:
    """A decoder's layer kind `name` (its fields, or its class record's) whose lightning mixer an earlier
    record stated its place in (`layer_idx`, ledger 2564: a MiniMax run saved before the stack handed each
    layer its place had a kind for each lightning layer, and every record since wrote it None) without
    it: the stack hands each layer of the kind its place (`MixerCall.depth`), the one the kind stated.
    A kind stating a place other than every one `types` (the decoder's `layer_types`) builds it at, or
    stating one beside no layer types, set rates no stack hands its layers, and is refused."""
    body = kind["fields"] if "class" in kind and isinstance(kind.get("fields"), Mapping) else kind
    mixer = body.get("mixer") if isinstance(body, Mapping) else None
    record = mixer.get("fields") if isinstance(mixer, Mapping) else None
    named = mixer.get("class", mixer.get("name")) if isinstance(mixer, Mapping) else None
    if not (isinstance(body, Mapping) and isinstance(mixer, Mapping) and isinstance(record, Mapping)
            and isinstance(named, str) and "layer_idx" in record):
        return kind
    from dew.registry import mixers

    if mixers.paths.get(named, named) != _LIGHTNING:
        return kind
    place = record["layer_idx"]
    places = ([index for index, layer in enumerate(types) if layer == name]
              if isinstance(types, list | tuple) else None)
    if place is not None and (places is None or any(index != place for index in places)):
        raise ValueError(f"an earlier record's layer kind {name!r} states a lightning layer's place {place} "
                         f"and builds layers {places}: rates no stack hands its layers")
    held = {**body, "mixer": {**mixer, "fields": {field: value for field, value in record.items()
                                                  if field != "layer_idx"}}}
    return {**kind, "fields": held} if body is not kind else held


def _without_dispatch(values: Mapping[str, object]) -> Mapping[str, object]:
    """Value experts' record without the layer dispatch an earlier one wrote (`_LAYER_DISPATCH`), in its
    class record's fields where it has one."""
    held = values.get("fields")
    if "class" in values and isinstance(held, Mapping):
        return {**values, "fields": _without_dispatch(held)}
    return {name: value for name, value in values.items() if name not in _LAYER_DISPATCH}


def _one_scaling(fields: Mapping[str, object]) -> Mapping[str, object]:
    """A decoder's or layer kind's fields with an earlier `yarn` field read as its `rope_scaling`: the
    fields it wrote, as YaRN's record. Fields setting both are refused: they were two scalings."""
    current = dict(fields)
    yarn = current.pop("yarn", None)
    if yarn is None:
        return current
    if current.get("rope_scaling") is not None:
        raise ValueError("an earlier record sets yarn and rope_scaling, two rope scalings")
    held = yarn.get("fields", yarn) if isinstance(yarn, Mapping) else yarn
    current["rope_scaling"] = {"rope_type": "yarn", **held} if isinstance(held, Mapping) else held
    return current


def settings_fields(settings: type) -> frozenset[str]:
    """The fields a saved run records beside its objective and model: those of its task's `settings`."""
    return frozenset(field.name for field in dataclasses.fields(settings))


def saved_settings[SettingsT](record: Mapping[str, object], settings: type[SettingsT]) -> SettingsT:
    """The task `settings` a saved run's record holds, rebuilt through the record machinery
    (`dew.registry.from_record`), each one it leaves out at its default."""
    from dew.registry import from_record

    return from_record(settings, {name: record[name] for name in settings_fields(settings) if name in record},
                       dtypes=False)


@dataclass(frozen=True, kw_only=True)
class TaskSettings:
    """What every generation run records beside its model: `seq_len`, its training row length,
    `max_new_tokens`, its task's response budget (0 for none), and its host processor's source:
    `tokenizer` says where the run tokenizer is found (`recorded_tokenizer`), `tokenizer_files` what it is,
    and `processor` a checkpoint's own
    processor source (`recorded_processor`), the run's source's; either may be None. Each task's settings
    add what its generation reads."""

    seq_len: int
    max_new_tokens: int
    tokenizer: str | None
    processor: SourceReference | None = dataclasses.field(metadata={"derived": "source"})
    tokenizer_files: Mapping[str, str] | None = dataclasses.field(default=None, metadata={ADDED: True})
    """What the run tokenizer is: each of its files' hash (`recorded_files`), which the files a load finds
    where `tokenizer` says they are must hash to; None where a run recorded none, as runs before it."""
    custom: JSON = dataclasses.field(default=None, hash=False, metadata={ADDED: True})
    """A processor of the user's own, its class record (`recorded_custom`: a dataclass, or a class of Dew's
    or a trusted package's, by its import path and constructor fields), which a load builds under the
    packages it trusts (`saved_custom`), so the reloaded task takes the text and chat the live one took (row
    9065); `{"unrecorded": reason}` for one no record describes, which a run loads without, naming why; None
    for a run tokenizer's or a source's. The record, not the live processor: a run's settings are its
    record's."""

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")


@dataclass(frozen=True, kw_only=True)
class TextSettings(TaskSettings):
    """A causal decoder's run's settings (`TextGeneration.from_settings`): its previews' sampling
    policy beside the common ones."""

    sampling: Sampling
    prefix: int | Literal["prompt"] | None = None
    """The prefix run's blocks a served prompt takes (`TextGeneration.prefix`); None serves causally."""
    adaptation: JSON = dataclasses.field(default=None, metadata={ADDED: True})
    """How the run's continuum level steps in context, its `InContext`'s record (`LMObjective.adaptation`
    and the padding id its loss counts no target of, `dew.registry.to_record`), which its task's generation
    steps as its training forward does (`InContextDecoder`, row 9066); None where it steps none, as runs
    before it."""


@dataclass(frozen=True, kw_only=True)
class MaskedSettings(TaskSettings):
    """A masked-diffusion run's settings (`MaskedGeneration.from_settings`): the masking process, the
    run's over its model's mask id, the unmasking solver (`Unmask`, or `Confident` for a release's
    blockwise walk) and its step count, the places a blockwise walk unmasks together (`block`; None
    walks the whole response), and the end-of-sequence ids a response stops at, beside the common
    ones."""

    process: DiscreteProcess = dataclasses.field(metadata={"derived": "model"})
    solver: Solver
    sampling_steps: int
    eos_token_ids: tuple[int, ...] = ()
    block: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        integer(self.sampling_steps, "sampling_steps")
        if len(self.eos_token_ids):
            object.__setattr__(self, "eos_token_ids", id_row("eos_token_ids", self.eos_token_ids))
        if not isinstance(self.solver, Unmask | Confident):
            raise ValueError("a masked run's task unmasks with an Unmask or a Confident solver")
        if self.block is not None:
            integer(self.block, "block")


@dataclass(frozen=True, kw_only=True)
class BlockSettings(TaskSettings):
    """A block-diffusion run's settings (`BlockGeneration.from_settings`): the block process, the run's
    over its model's canvas and vocabulary, the pad id and the end-of-sequence ids a response stops at
    beside the common ones."""

    process: BlockProcess = dataclasses.field(metadata={"derived": "model"})
    pad_token_id: int
    eos_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        integer(self.pad_token_id, "pad_token_id")
        if len(self.eos_token_ids):
            object.__setattr__(self, "eos_token_ids", id_row("eos_token_ids", self.eos_token_ids))


def saved_model(record: Mapping[str, object], dtype: DTypeLike | None) -> ModelConfig:
    """Read the run's model record, with `dtype` overriding the computation it saved."""
    from dew.registry import ModelConfig, dtype_name, resolve_dtype

    config = ModelConfig.from_dict(named_fields(record["model"], "model"))
    return config.with_dtype(dtype_name(resolve_dtype(dtype)))


def saved_component(owner: Mapping[str, object], dtype: DTypeLike | None) -> Mapping[str, object]:
    """A component a run recorded (a class record, `dew.registry.component`: a condition's encoder, an
    autoencoder), with `dtype` overriding the computation it saved, as `saved_model` overrides the
    model's: its own `dtype`, that of the model it wraps where it records one, and the autoencoder it wraps
    (`TunedAutoEncoder`'s) computing in it too; as it was saved where `dtype` is None. Every component a
    saved task binds computes in a load's dtype alike."""
    from dew.registry import dtype_name, resolve_dtype

    compute = dtype_name(resolve_dtype(dtype))
    if compute is None:
        return owner
    recorded = dict(named_fields(owner["fields"], "fields"))
    if "dtype" in recorded:
        recorded["dtype"] = compute
    wrapped = recorded.get("autoencoder")
    if isinstance(wrapped, Mapping) and "fields" in wrapped:
        # A wrapper's autoencoder (`TunedAutoEncoder`'s) computing in `dtype` too.
        recorded["autoencoder"] = saved_component(wrapped, dtype)
    model = recorded.get("model")
    if isinstance(model, Mapping) and "dtype" in named_fields(model.get("fields", {}), "model.fields"):
        wrapped = named_fields(model["fields"], "model.fields")
        recorded["model"] = {**model, "fields": {**wrapped, "dtype": compute}}
    return {**owner, "fields": recorded}


@dataclass(frozen=True)
class RunProcessor:
    """Adapts a run's tokenizer to the `Processor` interface a task uses.

    Calling it encodes each text prompt and left-pads the rows into
    `ModelInputs`; a text run takes no images or audio. `decode` returns one
    string per token row.
    """

    tokenizer: Tokenizer

    def __call__(self, text: str | Sequence[str], *, images: Media | None = None,
                 audio: Media | None = None) -> ModelInputs:
        if images is not None or audio is not None:
            raise ValueError("a text run takes no images or audio")
        rows = [text] if isinstance(text, str) else list(text)
        ids = [self.tokenizer.encode(row) for row in rows]
        tokens, fields = pad_token_rows(ids)
        return ModelInputs(jnp.asarray(tokens), jax.tree.map(jnp.asarray, fields))

    def decode(self, tokens: jax.typing.ArrayLike) -> list[str]:
        return [self.tokenizer.decode(row) for row in np.asarray(tokens)]

    def chat(self, messages: Conversation) -> ModelInputs:
        """`messages` rendered by the run's Hugging Face tokenizer's chat template with the assistant's turn
        opened (`dew.data.chat.render_prompt`, as a run's prompts are), one row; a tokenizer of no template
        (a byte one) refused."""
        from dew.data.chat import Conversation as Turns, render_prompt
        from dew.data.text import HFTokenizer

        if not isinstance(self.tokenizer, HFTokenizer):
            raise ValueError(f"a {type(self.tokenizer).__name__} has no chat template to render a "
                             "conversation by: request its text")
        ids = render_prompt(self.tokenizer.tokenizer, Turns.parse(list(messages)), "conversation")
        tokens, fields = pad_token_rows([ids])
        return ModelInputs(jnp.asarray(tokens), jax.tree.map(jnp.asarray, fields))

    def encode(self, text: str, *, specials: bool) -> list[int]:
        """`text`'s ids from the run's tokenizer, with the special tokens it adds around a sequence
        where `specials`, and none otherwise."""
        return self.tokenizer.encode(text, add_special_tokens=specials)

    def spelling(self, ids: Sequence[int]) -> str:
        """The text the run's tokenizer decodes `ids` to, its special tokens spelled out."""
        return self.tokenizer.decode(list(ids))

    @property
    def bos_id(self) -> int | None:
        """The id the run's tokenizer starts a sequence with, or None."""
        return self.tokenizer.bos_id


def recorded_tokenizer(processor: Processor | None) -> str | None:
    """The tokenizer name a run's record keeps for `processor`, which
    `_saved_processor` rebuilds through `tokenizer_for`: a run tokenizer's
    own name, byte or Hugging Face, which a checkpoint then holds in the run itself
    (`hold_sources`). Any other processor records none, and the
    run loads as weights that take ids."""
    from dew.data.text import ByteTokenizer, HFTokenizer

    if isinstance(processor, RunProcessor) and isinstance(processor.tokenizer, ByteTokenizer | HFTokenizer):
        return processor.tokenizer.name
    return None


def recorded_files(processor: Processor | None) -> Mapping[str, str] | None:
    """What the Hugging Face tokenizer of `processor` is, as a run's record keeps it: each of its files'
    hash (`PinnedTokenizer.files`), which a load holds the files it finds to (`HFTokenizer.files`) and runs
    compare by; None for any other processor."""
    from dew.data.text import HFTokenizer

    if isinstance(processor, RunProcessor) and isinstance(processor.tokenizer, HFTokenizer):
        return processor.tokenizer.pinned.files
    return None


def recorded_processor(processor: Processor | None) -> SourceReference | None:
    """The source a run's record keeps for a checkpoint's own processor
    (`dew.interop.processors.Processor.source`), which `_saved_processor`
    reloads from its files; any other processor records none here."""
    from dew.interop.processors import Processor as SourceProcessor

    return processor.source if isinstance(processor, SourceProcessor) else None


def scanned_artifact(record: JSON | Mapping[str, object]) -> JSON | Mapping[str, object]:
    """A run's inference record as a load's eager import scan reads it (`dew.registry.import_trusted`):
    its own processor's record (`TaskSettings.custom`, a top-level field) left out, whose strings are its
    user's data; its classes import where the registry reaches them."""
    match record:
        case Mapping():
            return {key: value for key, value in record.items() if key != "custom"}
        case _:
            return record


def recorded_custom(processor: Processor | None) -> JSON:
    """The record `TaskSettings.custom` keeps of a host `processor` of the user's own: its class record
    (`dew.registry.to_record`: a dataclass, a class of Dew's or a trusted package's, by its import path and
    constructor fields); `{"unrecorded": reason}` where no class record describes it (a class an import path
    names none of, a field no record carries, a constructor its record's keywords build none of), which a
    run saves without, as before, the load naming why; None for a run tokenizer's adapter or a source's
    processor, a subclass of either among them, which their own readers rebuild as their base adapter, over
    the run's held tokenizer or the source's files (`recorded_tokenizer`, `recorded_processor`)."""
    from dew.registry import Unrecordable, class_record, to_record

    if processor is None or isinstance(processor, RunProcessor) or recorded_processor(processor) is not None:
        return None
    try:
        record = to_record(processor, Processor | None)
    except Unrecordable as refused:
        return {"unrecorded": f"{type(processor).__qualname__}: {refused}"}
    named = class_record(record) if isinstance(record, Mapping) else None
    if named is None:
        return {"unrecorded": f"{type(processor).__qualname__}: its record is no class record: {record!r}"}
    try:
        # The registry builds a class from its record's fields as keywords: a constructor that takes them
        # otherwise (a required `InitVar`, a positional-only argument) would refuse its rebuild.
        inspect.signature(type(processor)).bind(**named[1])
    except TypeError as refused:
        return {"unrecorded": f"{type(processor).__qualname__}: its record's fields build none: {refused}"}
    return record


def saved_custom(record: JSON) -> Processor | None:
    """The processor of the user's own a run's record keeps (`TaskSettings.custom`): built from its class
    record under the packages the load trusts (`dew.registry.owned_built`), a processor (`Processor`); None
    where it kept none or none was recorded (`{"unrecorded": ...}`, `unrecorded_custom`), its reason said
    once a process, whichever load reads it (a run's, an export's)."""
    from dew.registry import owned_built

    if (reason := unrecorded_custom(record)) is not None:
        _said_unrecorded(reason)
    if record is None or reason is not None:
        return None
    built = owned_built(record, called=True, what="a run's processor")
    if not isinstance(built, Processor):
        raise ValueError(f"a run's processor record builds a {type(built).__qualname__}, no processor "
                         f"(`dew.inference.tasks.Processor`)")
    return built


@functools.cache
def _said_unrecorded(reason: str) -> None:
    """Say once a process why a run's own processor was not recorded (`saved_custom`)."""
    _log.warning("this run's own processor was not recorded, so its task takes its run tokenizer's or "
                 "source's processor where it had one, else token ids alone: %s", reason)


def unrecorded_custom(record: JSON) -> str | None:
    """Why a run's processor of the user's own went unrecorded (`recorded_custom`), or None where it was
    recorded or the run had none."""
    if record is None:
        return None
    fields = _records.record(record, "custom")
    return _records.text(fields["unrecorded"], "unrecorded") if set(fields) == {"unrecorded"} else None


class ProcessorSettings(TypedDict):
    """The task settings' fields that record a run's host processor (`processor_settings`)."""

    tokenizer: str | None
    tokenizer_files: Mapping[str, str] | None
    processor: SourceReference | None
    custom: JSON


def processor_settings(processor: Processor | None) -> ProcessorSettings:
    """The task settings' fields that record a run's host `processor` (`TaskSettings`): where its run
    tokenizer is and what it is, a source's processor, or a processor of the user's own (`recorded_custom`),
    each None where it is not that: what every objective's `task_settings` records alike."""
    return {"tokenizer": recorded_tokenizer(processor), "tokenizer_files": recorded_files(processor),
            "processor": recorded_processor(processor), "custom": recorded_custom(processor)}


def _saved_processor(settings: TaskSettings, config: ModelConfig, run: str) -> Processor | None:
    """Build the run's host processor: the checkpoint's own, reloaded from the
    source it recorded beside `config`'s model, the user's own its record rebuilt (`TaskSettings.custom`),
    or its run tokenizer (`dew.data.text.tokenizer_for`, the copy the run holds)."""
    from dew.data.text import tokenizer_for
    from dew.interop.pretrained import load_processor

    custom = saved_custom(settings.custom)
    if custom is not None:
        return custom
    if settings.processor is not None:
        return load_processor(settings.processor, config.build())
    if settings.tokenizer is None:
        return None
    return RunProcessor(tokenizer_for(settings.tokenizer, files=settings.tokenizer_files, held=run))


def resident(model: nn.Module, variables: Variables, *, split: bool = False,
             layout: Stacking | None = None) -> Variables:
    """`variables` as decoding reads them (`decoding_storage`), each leaf held in host memory, as
    `Pretrained.load(on_host=True)` returns them, cast on the host and then placed on the device once:
    replicated on the mesh the tree's arrays sit on, or committed to this process's default device as it
    is now (`jax.default_device`), so a later call made elsewhere runs where the weights are rather than
    moving them. A task's generations and a server's steps read their weights so, where a host leaf would
    be copied to the device again at each call. A host store held a layer at a time has each run of like
    layers its decode scans, any but where the run names its layers `plain`, stacked on the host as that
    scan reads it, by stage (`layer_names.scanned_store`, `decoder_stages.decoding`), its projections packed
    in those banks alone (`projections.packed_owned`), and
    the devices hold the one copy placed: each step reads its runs where they lie, where a scanned run's
    layers were stacked into its bank at each call (row 14219). A borrowed store already on the devices (a
    jitted init's) keeps every array its caller holds, and its layers run apart, each read where it lies:
    banks of its own would hold the weights twice. Where the run names the scan (`layer_scan`), those banks
    are the returned store's own, beside the rows they stack, a copy that each scanned step otherwise made
    and dropped again (row 14305), no more memory than one such step held, now held as long as the returned
    store (a task's `placed`); the projections of its layers held apart pack so too
    (`projections.packed_beside`), as each call packed them; its other leaves are read where they lie. A
    server reloaded with a caller's layers stacks banks of its own (`Server.reload`), beside a task's that a
    caller keeps. A store
    that holds its runs stacked already (a load's, `projections.staged_owned`; a trainer's), a tree split
    for training (`projections.training_split`) and a store any of whose layers its layout keeps in host
    memory (`dew.inference.banks`, a layer fetched as it is read) are read where they lie, never copied (a
    lookup table kept there, whose rows alone its layer reads, leaves the rest packed and banked), and
    so is a `split` tree: one its caller handed split for training, which a task holds whole (`_Held`). A
    split is read at its caller's precision, each call casting what it reads to the storage it decodes
    from, as a model casts its parameters to its compute dtype (row 14411: cast before, every policy
    snapshot a task bound held a narrow copy of the trainer's arrays beside them); a call that runs the
    stack unrolled reads a stacked store's runs cut onto their layers (`decoder_stack.off_stages`)."""
    variables = for_products(model, variables, Storage.decoded(model))
    if split or training_split(variables):
        return held(variables)
    stored = decoding_storage(model, variables)
    if fetched_with_layers(stored.get('params', {})):
        return held(stored)
    from dew.nn.backbones import decoder_stages

    with decoder_stages.decoding(model, _layout(model, variables, split=split) if layout is None else layout):
        scanned = scanned_store(model, stored)
    if scanned is not stored:
        scanned = packed_owned(model, scanned, banks=True)
    return held(packed_beside(model, scanned))


def _host_target(variables: Variables) -> jax.sharding.Sharding:
    mesh = mesh_of(variables)
    return default_placement() if mesh is None else NamedSharding(mesh, P())


def held_devices(variables: Variables) -> set[Device]:
    """The devices `held` uses, including arrays already resident outside a named mesh."""
    leaves = jax.tree.leaves(variables)
    placements = {leaf.sharding for leaf in leaves if isinstance(leaf, jax.Array)}
    if any(isinstance(leaf, (np.ndarray, np.generic)) for leaf in leaves):
        placements.add(_host_target(variables))
    return {device for placement in placements for device in placement.device_set}


def held(variables: Variables) -> Variables:
    """`variables` placed on the device once (`resident`'s placement, its storage as given): each host
    leaf replicated on the mesh the tree's arrays sit on, or committed to this process's default
    device, one leaf at a time (`placed_leaves`), into a tree of its own; a jax.Array stays where it
    is."""
    from dew.distributed.host import placed_leaves, put

    target = None

    def place(_, leaf):
        nonlocal target
        if not isinstance(leaf, (np.ndarray, np.generic)):
            return leaf
        if target is None:
            target = _host_target(variables)
        return put(leaf, target)

    return placed_leaves(variables, place, in_place=False)


class _Held:
    """How a text task holds its weights (`_HeldWeights`), shared by every copy of the task over the same
    model and tree (`replace`: `SavedRun.formed`, an episode cohort's policy under its sampling), a task
    handed another model or other weights (`bind`, `quantized`) holding them anew: the model and the tree,
    by identity; whether its caller handed the tree split for training (a trainer's snapshot, its frozen
    layers the trainer's own arrays), which the task reads whole and places where it lies; and the device
    copy its generations and a server's steps read (`placed`), a load's placed
    as it restores (`_NativeTextTask._restored`), any other placed at the first of them (`resident`), once
    for every copy, which each copy otherwise placed again (a run of a per-layer device store stacked into
    banks of its own). Calls that read the weights in different layouts (`_layout`) read a copy each: the
    first call's layout served them all, so a server under a named layer scan, of a task that had drawn
    without it, stacked its runs again in every step (row 20001)."""

    def __init__(self, model: nn.Module, variables: Variables, *, split: bool = False,
                 placed: dict[Stacking, Variables] | None = None,
                 restored: _Restored | None = None) -> None:
        self.model, self.variables, self.split = model, variables, split
        self._placed = {} if placed is None else placed
        """The device copies placed, by the layout each is laid out in (`_layout`)."""
        self.restored = restored
        """How a load placed the device copy apart from the tree it holds on the host, its run's saved
        weights wider than it decodes from (`_NativeTextTask._restored`); None where the device copy is the
        tree held, as it decodes from it (`resident`)."""

    def over(self, model: nn.Module) -> _Held:
        """The weights held over `model`: their placement and split shared where `model` is this one but
        for its cache layout (`Layered.with_kv_cache`: a harness's offloaded cache), which reads the same
        device copy. A load's host-held weights (`restored`) are held over any other model with the device
        copies placed of them where `model` decodes from the same storage and stacks the same runs
        (`decoder_stages.runs`: a model of other logits' scaling, or of another count of passes), as the load
        lays them (`_Restored.laid`: layers alike on the host may lie apart, row 20398), else placed again for
        it at the storage it decodes from, on the load's mesh and layout. Any other tree is held
        anew; one that lies stacked in runs `model` does not read, in its own, one copy as a load's is."""
        if isinstance(model, Layered) and isinstance(self.model, Layered) and (
                model.with_kv_cache(self.model.kv_cache) == self.model):
            return _Held(model, self.variables, split=self.split, placed=self._placed, restored=self.restored)
        from dew.nn.backbones.decoder_stages import runs
        from dew.nn.backbones.layer_names import stored_layers

        if self.restored is not None:
            served, laid = Storage.decoded(model, self.restored.saved.param_dtype), self.restored.laid(
                self.variables)
            same = served == self.restored.served and runs(model, laid) == runs(self.model, laid)
            return _Held(model, self.variables, split=self.split, placed=self._placed if same else None,
                         restored=dataclasses.replace(self.restored, served=served))
        layered = stored_layers(self.model, self.variables, lazily=True)
        if self.split or layered is self.variables or runs(model, layered) == runs(self.model, layered):
            return _Held(model, self.variables, split=self.split)
        # Stacked in other runs: cut back onto its layers by the model that stacked it, and laid out for this
        # one as a load is. A layer outside those runs is still the array the tree held.
        cut = stored_layers(self.model, self.variables)
        return _Held(model, _whole(staged_owned(model, cut, borrowed=self.variables)))

    @property
    def placed(self) -> Variables:
        """The tree held as its model decodes from it, on the devices, whole and frozen as the tree held is
        (`_whole`), so a program over either traces one structure: a load's placed from the host weights it
        holds, where it placed them (`restored`), any other from the tree held (`resident`); an FP8 release's
        matrices split inside their steps laid for their devices once (`coded_rows.laid_fp8_shares`)."""
        from dew.nn.coded_rows import laid_fp8_shares

        layout = _layout(self.model, self.variables, split=self.split)
        if layout not in self._placed:
            self._placed[layout] = laid_fp8_shares(
                self.restored.placed(self.model, self.variables, layout) if self.restored is not None else
                _whole(resident(self.model, self.variables, split=self.split, layout=layout)))
        return self._placed[layout]

    @property
    def mesh(self) -> Mesh | None:
        """The mesh the device copy lies on (`placed`), read without placing it: a load's, where it places
        it (`restored`), else the tree's own, a host tree's none (placed on the default device)."""
        if not self._placed and self.restored is not None:
            return self.restored.placement.mesh
        return mesh_of(next(iter(self._placed.values()), self.variables))


def _layout(model: nn.Module, variables: Variables, *, split: bool = False) -> Stacking:
    """The layout a decode of `model` over `variables` reads here, settled once for what lays them out
    (`resident`, `_Restored.placed`) and what holds the copy (`_Held`): as they lie where no copy of them is
    laid out, a `split` tree's or one whose layers are fetched, or a stacked one's on the devices; a store's
    lent there; else a decode's own (`decoder_stages.stacking`)."""
    from dew.nn.backbones import decoder_stages

    params = variables.get('params', {})
    if split or training_split(variables) or fetched_with_layers(params):
        return decoder_stages.Stacking()
    if all(isinstance(leaf, np.ndarray | np.generic) for leaf in jax.tree.leaves(params)):
        return decoder_stages.stacking(model)
    if stacked_by_stage(params):
        return decoder_stages.Stacking(layers=True)
    return decoder_stages.stacking(model, lent=True)


@dataclasses.dataclass(frozen=True)
class _Restored:
    """How a load placed a task's device copy apart from the wider weights it holds on the host
    (`_NativeTextTask._restored`): the storage it read them onto the host in (`saved`), the one its device
    copy holds them in (`served`), where it placed it (`placement`, resolved off its run as it loaded at the
    run's own paths and collections and projected with the host weights' tree, `SavedRun.placement`), and
    how a task owns a copy (`_owned`: its projections packed, its model's runs stacked as a layout says); a
    copy placed again, for another model (`_Held.over`) or in another layout, reads nothing but the host
    weights and these, each leaf where the load's own was placed."""

    saved: Storage
    served: Storage
    placement: HostPlacement
    stored: nn.Module

    def placed(self, model: nn.Module, host: Variables, layout: Stacking) -> Variables:
        """The device copy of the `host` weights a task over `model` holds, at the storage it serves
        (`served`), placed and owned as the load placed and owned its own, in `layout`."""
        placed = self.placement.place(thaw(host), dtypes=read_dtypes(self.served))
        return _owned(model, self.stored, placed, self.served, layout)

    def laid(self, host: Variables) -> Variables:
        """The shapes of the `host` weights as the load's device copy lies, a layer at a time."""
        return self.placement.laid(thaw(host), dtypes=read_dtypes(self.served))


def _owned(model: nn.Module, stored: nn.Module, variables: Variables, served: Storage,
           layout: Stacking) -> Variables:
    """One placed copy, decoding packed products in the storage of the model that reads them."""
    values = for_products(model, thaw(variables), served)
    return _whole(staged_owned(model, packed_owned(stored, values), layout=layout))


_UNHELD: Any = object()
"""What a task holds before its construction holds its own model and weights (`_HeldWeights`): neither."""


@dataclass(frozen=True, kw_only=True)
class _HeldWeights:
    """The one piece of state a text task carries beside its fields: how it holds its weights (`_Held`),
    which `replace` hands to the copy it makes."""

    _held: _Held = dataclasses.field(default_factory=lambda: _Held(_UNHELD, _UNHELD), compare=False,
                                     repr=False)


def _whole(variables: Variables) -> Variables:
    """`variables` as a task holds them, whole and frozen: a tree split for training, an adapter's or
    `dew.batch.freeze`'s, joined (`thaw`), and a drawn one's boxes of axis names taken off (`unboxed`), whose
    leaves no projection group packed while they stood; a frozen whole tree of arrays is itself."""
    whole = unboxed(thaw(variables))
    return whole if isinstance(whole, FrozenDict) else freeze(dict(whole))


def read_dtypes(param_dtype: DTypeLike | Storage | None,
                  parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS
                  ) -> Callable[[KeyPath, np.dtype], np.dtype]:
    """The dtype a read holds the leaf at a path, stored in a dtype, in: a floating parameter under
    `parameter_roots` in the storage `param_dtype` names (`dew.interop.weights.Storage`), every other as
    written."""
    storage = Storage.asked(param_dtype)

    def stored_dtype(path: KeyPath, dtype: np.dtype) -> np.dtype:
        return (storage.leaf(path, np.dtype(dtype)) if storage is not None
                and jnp.issubdtype(dtype, jnp.floating) and under_roots(path, parameter_roots) else dtype)
    return stored_dtype


def _narrowed(stored: Variables, served: Storage, saved: Storage) -> bool:
    """Whether `served` holds any parameter of `stored` (a run's, as stored: `SavedRun.stored`) narrower
    than `saved` does: a bf16 run that stores fp32."""
    return any(served.leaf(path, dtype) != saved.leaf(path, dtype)
               for path, leaf in jax.tree_util.tree_flatten_with_path(stored)[0]
               if jnp.issubdtype(leaf.dtype, jnp.floating) and under_roots(path, PARAMETER_ROOTS)
               for dtype in [np.dtype(leaf.dtype)])


class _NativeTextTask(SavedRunTask, InItsForm, _HeldWeights):
    """The lifecycle Dew's three text tasks share, over their own `model`,
    `variables` and `processor`: frozen weights, rebinding, loading a run
    (`SavedRunTask`), and the row decoder their generations carry. Each task
    keeps its own controls, loading checks and device call."""

    model: nn.Module
    variables: Variables
    processor: Processor | None
    max_new_tokens: int | None
    max_length: int | None

    def __post_init__(self) -> None:
        # A model or weights handed anew (a construction, `bind`, `quantized`) are held anew, the weights
        # whole (`_whole`); a copy over the same model and tree (`replace`) holds them as its source does
        # (`_Held`). A frozen dataclass's field is written through `object.__setattr__`.
        if self._held.variables is self.variables and self._held.model is not self.model:
            with self.pinned():
                held = self._held.over(self.model)
            object.__setattr__(self, "_held", held)
            object.__setattr__(self, "variables", held.variables)
        elif self._held.variables is not self.variables:
            held = _Held(self.model, _whole(self.variables), split=training_split(self.variables))
            object.__setattr__(self, "variables", held.variables)
            object.__setattr__(self, "_held", held)

    @property
    def placed(self) -> Variables:
        """The weights this task's generations, a server's steps and its scoring read, the one copy of them
        on the devices: `variables` as it decodes from them (`resident`), placed at the first of them, once
        for every copy of the task over them (`_Held`). A loaded task's are its `variables` themselves, but
        where its run saved them wider than it decodes (`_restored`); host weights stay on the host in
        `variables`, where an export, an adapter and a quantization read them. Under its run's kernel pins
        (`pinned`), as its calls trace."""
        with self.pinned():
            return self._held.placed

    @property
    def mesh(self) -> Mesh | None:
        """The mesh this task's generations and a server built from it run on, its device copy's (`placed`),
        read without placing it."""
        return self._held.mesh

    @property
    def served(self) -> Variables:
        """The tree a server reloaded with this task's weights takes (`Server.reload`): a load's device copy
        where its run's saved weights are held apart on the host or its products are decoded
        (`placed`), else `variables`, which a server places as it reloads them."""
        if self._held.restored or decodes_products(self.model, self.variables):
            return self.placed
        return self.variables

    @property
    def borrowed(self) -> bool:
        """Whether this task's weights are a tree its caller handed split for training, which it serves
        where it lies (`resident`): a server of its own serves it, not one that stacked a tree of the same
        arrays."""
        return self._held.split

    def bind(self, variables: Variables) -> Self:
        """Return the same task over other weights, such as a policy snapshot."""
        return replace(self, variables=variables)

    if TYPE_CHECKING:
        # Each task is a dataclass, which `bind` replaces a field of.
        __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[object]]]

    @classmethod
    def _loaded[SettingsT: (TextSettings, MaskedSettings, BlockSettings), TaskT: _NativeTextTask](
            cls, run: SavedRun, settings: type[SettingsT], checked: Callable[[nn.Module, SettingsT], None],
            built: Callable[[nn.Module, Variables, SettingsT, Processor | None], TaskT], *, ema: bool | None,
            mesh: MeshSpec | Mesh | None, layout: Layout | None, dtype: DTypeLike | None,
            param_dtype: DTypeLike | None) -> TaskT:
        """The task a run's settings describe (`built`, the class's `from_settings`), its model at `dtype`
        as `checked` accepts it before any weight loads, over the run's weights as its objective restores
        them, read as the task serves them (`_restored`), and reading text through the run's host
        processor."""
        config = saved_model(run.record, dtype)
        held = saved_settings(run.record, settings)
        model = config.build()
        checked(model, held)
        task = built(model, {}, held, _saved_processor(held, config, run.directory))
        return task._restored(run, model, ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype)

    def _restored(self, run: SavedRun, stored: nn.Module, *, ema: bool | None, mesh: MeshSpec | Mesh | None,
                  layout: Layout | None, param_dtype: DTypeLike | None) -> Self:
        """This task over `run`'s weights: each leaf restored straight onto its placement under `mesh` and
        `layout`, at the storage this task's model decodes from (`Storage.decoded`), the one copy the devices
        hold, which its generations read (`placed`; row 14338: a bf16 run that stores fp32 held fp32 banks
        and a bf16 copy beside them). The task owns it: its projections pack, once, and its runs stack as its
        decode's scan reads them, by the layout of the model the run stored (`stored`), as a source's do at
        its load (`dew.pipeline`; `projections.packed_owned`, `projections.staged_owned`), so every route
        reads the same weights and no step stacks a run again. Where that storage is narrower than the one
        the load saves them in (`param_dtype`, else as the run stored them; read off the run's metadata,
        `SavedRun.stored`), the saved weights are read onto the host first and held there as the task's
        `variables`, which an export, an adapter and a quantization read; else `variables` is the device
        copy itself."""
        saved = Storage.asked(param_dtype) or Storage()
        served = Storage.decoded(self.model, saved.param_dtype)
        from dew.nn.backbones.decoder_stages import stacking

        # Read once: onto the host at the saved storage, the device copy placed from it where the load
        # places it, read off the run with it, where the served storage narrows a parameter; else straight
        # onto the devices.
        if not _narrowed(run.stored(ema=ema), served, saved):
            values = run.variables(ema=ema, mesh=mesh, layout=layout, param_dtype=served)
            placed = _owned(self.model, stored, values, served, stacking(self.model))
            return replace(self, variables=placed,
                           _held=_Held(self.model, placed, placed={_layout(self.model, placed): placed}))
        host = _whole(run.variables(ema=ema, param_dtype=saved, on_host=True))
        # Placed by the run's own paths and collections, its frozen leaves where its frozen collection keeps
        # them (`Layout.frozen_whole`), merged with them as the host weights held whole are (`_whole`).
        restored = _Restored(saved, served, run.placement(mesh=mesh, layout=layout).projected(thaw), stored)
        read = stacking(self.model)
        return replace(self, variables=host, _held=_Held(
            self.model, host, placed={read: restored.placed(self.model, host, read)}, restored=restored))

    def _task_inputs(self, request: Request, max_new_tokens: int | None, images: Media | None,
                     key: int | jax.Array) -> tuple[ModelInputs, int, jax.Array]:
        """Tokenize the request, size its budget and draw its key on the ranks serving it."""
        def prepared() -> tuple[ModelInputs, int, jax.Array]:
            random_key = request_key(key)
            inputs = prepared_inputs(self.processor, request, images=images)
            budget = generation_budget(max_new_tokens, self.max_new_tokens, self.max_length,
                                       inputs.tokens.shape[1])
            return inputs, budget, random_key

        with within(spanned(self.mesh)):
            return agreed("inference task input preparation", prepared)

    def _decoded[GenerationT: (Generation, CanvasGeneration)](self, generated: GenerationT) -> GenerationT:
        """`generated` carrying the processor's row decoder, or none without a processor."""
        return replace(generated, decoder=None if self.processor is None
                       else functools.partial(decoded_rows, self.processor))


def _canvas_text(processor: Processor | None, generation: CanvasGeneration,
                 trace: str) -> tuple[str, ...]:
    """Decode a canvas generation's rows past their prompt (`row_texts`), traced under `trace`."""
    with region(trace):
        return row_texts(functools.partial(decoded_rows, processor), generation, generation.prompt_width)


@dataclass(frozen=True)
class TextGeneration(_NativeTextTask):
    """Generates next tokens from a decoder, its weights and its processor.

    A call runs the shared cached prefill and decode, and returns the
    `Generation` a training rollout consumes, with the log-probability of
    every drawn action under the policy that drew it and under the raw model.
    When a call passes none, it uses the task's `sampling` policy, its
    `max_new_tokens` budget and its `n` continuations per prompt; a loaded
    source sets all three from its generation config. The `n` continuations
    of a prompt come back as `n` consecutive rows, in prompt order. The
    weights stay where they were placed. On a mesh, the rows are split over
    its batch axes and the results keep that sharding.

    `sampling` is the one decoding policy a call runs (`Sampling`: its
    controls, its logits chain, its criteria and its strategy); a call that
    passes `sampling=` replaces it whole. Where a call's policy leaves the EOS
    and pad ids None, it takes the task's. So to change one control, pass
    `sampling=replace(task.sampling, repetition_penalty=1.1)` or a fresh
    `Sampling(...)`, and either one still stops where the task does.
    `sampling.stop` strings compile against `processor` once for the task's
    policy, and again on each call whose policy has other stop strings.

    A call pads the request to `SHAPE_BUCKETS` shapes, with a cache sized to
    the buckets, and returns results at the shapes the request asked for. So
    two requests of nearby lengths share one compiled executable, and neither
    pays for the model's whole context.
    """

    model: nn.Module
    variables: Variables
    """The task's weights, which its generations read placed (`placed`). A task loaded from a source
    (`dew.pipeline`) or a saved run (`from_run`) holds them in the serving layout, its projections
    packed (`dew.nn.projections`), a run's at the storage it decodes from (`placed` is them), or, where
    the run saved them wider, as saved, on the host; one over a live objective's arrays holds those as
    they are. An objective built over them, and an export of them, read the model's own tree
    (`projections.unpacked`)."""
    processor: Processor | None = None
    sampling: Sampling = dataclasses.field(default_factory=Sampling)
    max_new_tokens: int | None = None
    max_length: int | None = None
    n: int = 1
    prefix: int | Literal["prompt"] | None = None
    """The prefix run the model trained (`LMObjective(prefix=...)`): a prompt's first tokens, or all of it
    under "prompt", form one block the model reads whole. A request's own blocks stand; None is causal."""
    progress: Progress = END
    """The run's progress a model that reads one draws at (`dew.nn.progress`): a run's collection's, the
    updates it committed before its step (`LMObjective.policy`); a finished run's end otherwise."""
    def __post_init__(self) -> None:
        super().__post_init__()
        refuse_prefix(self.model, self.prefix, longest=cache_ceiling(self.model))
        refuse_redrawn(self.model, self.sampling.strategy)
        if self.sampling.stop:
            self._listing()

    def _listing(self) -> vocabulary.Referencing | vocabulary.Tokenizing | vocabulary.Vocabulary:
        """The processor stop strings compile against, refused where it lists no vocabulary."""
        if not isinstance(
                self.processor, (vocabulary.Referencing, vocabulary.Tokenizing, vocabulary.Vocabulary)):
            raise ValueError("stop strings compile against the task's processor, and this task has none "
                             "that lists its vocabulary; pass processor=")
        return self.processor

    def _stop_criteria(self, strings: tuple[str, ...]) -> tuple[Stopping, ...]:
        """Compile stop strings against the processor's vocabulary, sized for the model's head."""
        if not strings:
            return ()
        return (decoding.stop_strings(self._listing(), strings,
                                      logits_width(self.model) if isinstance(self.model, StatesVocabulary)
                                      else None),)

    @functools.cached_property
    def _stops(self) -> tuple[Stopping, ...]:
        """The policy's stop strings compiled (`_stop_criteria`), once a task's first draw or binding reads
        them, and handed on to every task `bind` gives over other weights or progress, which changes none
        of what they compile from: the processor, the strings and the model's head."""
        return self._stop_criteria(self.sampling.stop)

    def bind(self, variables: Variables, progress: Progress | None = None) -> Self:
        """This task over `variables` (`_NativeTextTask.bind`), drawing at the run's `progress` where one
        is given, a collection's step's (`EpisodeInference.bind`), else at its own: one task, carrying this
        one's stop strings' criteria (`_stops`), so a collection that binds its policy at every snapshot
        compiles them once."""
        bound = replace(self, variables=variables, **({} if progress is None else {"progress": progress}))
        bound.__dict__["_stops"] = self._stops
        return bound

    def controls(self, sampling: Sampling | None = None) -> Sampling:
        """The policy a call runs, `sampling` over the task's own (`Sampling.with_defaults_of`: its ids,
        stopping and strategy the task's where it leaves them at their defaults) or the task's own, its stop
        strings compiled into criteria beside its own: a call that passes none, the task's, which a server
        serves (`dew.inference.serving.Server.from_task`)."""
        policy = self.sampling if sampling is None else sampling.with_defaults_of(self.sampling)
        stops = self._stops if policy.stop == self.sampling.stop else self._stop_criteria(policy.stop)
        return replace(policy, stop=(), pad_token_id=policy.pad, stopping=policy.stopping + stops)

    def quantized(self, spec: Quantization, example: Rows | None = None) -> TextGeneration:
        """Return the task with the weights matched by `spec` stored as int8 or fp8 through Qwix.

        Requires `dewml[quantization]`. `example` is one prepared model
        input, token rows or `ModelInputs`, for Qwix's abstract trace; for a
        multimodal model it must include the media fields too. By default one
        row of one token more than the model's prediction depths, the
        shortest a model with depths takes (`prediction_depths`). The processor
        and decoding controls stay unchanged. Weights held as host NumPy
        arrays are quantized one kernel at a time on the default device and
        then return to host storage. If one kernel will not fit on that
        device, load the weights onto the task's mesh before quantizing them.
        Weights holding their runs stacked as the decode's scan reads them (a
        load's) quantize a row at a time and stack again, a run no rule
        quantizes sharing this task's arrays, so the devices hold this task's
        weights and the quantized ones alone. A loaded run that saved its
        weights wider than the task decodes from (a bf16 run's fp32 storage)
        quantizes from the saved ones its task holds on the host, each kernel
        placed where the one it replaces lies while it quantizes, so the
        devices hold one saved kernel at a time.
        """
        from dew.nn.backbones.layer_names import stored_layers
        from dew.quantization import quantize_saved_for_serving

        if example is None:
            example = ((0,) * (prediction_depths(self.model) + 1),)
        inputs = prepared_inputs(None, example, images=None)
        # A store whose runs are stacked (`projections.staged_owned`) quantizes on its stored layers, each
        # row read where a rule quantizes it alone (`StoredRow`); its rows then stack again, the quantized
        # ones (the quantization's own) through the host, a run's rows left as stored its bank, and a leaf
        # this task holds never given up.
        # A load holding its run's saved weights on the host apart from its device copy (`_restored`)
        # quantizes that copy's kernels from the saved ones, packed as that copy packs them
        # (`projections.packed_like`).
        served = self.served
        layered = stored_layers(self.model, served, lazily=True)
        saved = None
        if self._held.restored:
            source = for_products(self.model, self.variables, self._held.restored.saved, deferred=True)
            saved = packed_like(self.model, stored_layers(self.model, source, lazily=True), layered)
        model, variables = quantize_saved_for_serving(self.model, layered, saved, spec, inputs.tokens,
                                                      **inputs.kwargs())
        if layered is not served:
            with self.pinned():
                variables = staged_owned(model, variables, borrowed=served)
        return replace(self, model=model, variables=variables)

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                   layout: Layout | None = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None) -> TextGeneration:
        """Load the causal language-model run `run` (its checkpoint pinned, `SavedRun.pinned`) as a task;
        `from_run` loads one from its directory.

        The task rebuilds the model that the checkpoint's inference record
        (`Checkpoints.artifact`) declares, the way the recipe built it, over
        the checkpoint's weights, and decodes text through the run's own tokenizer.
        The run's preview budget and sampling policy become the task's
        defaults, and a PPO run loads only its policy weights.

        `ema` selects the averaged weights; None reads them when the run
        kept them. When the run's objective keeps its average as a reference
        policy, the task always loads the trained weights. With `mesh`, the
        weights are restored directly onto that mesh under `layout`, the way
        the trainer places them. `dtype` overrides the computation dtype and
        `param_dtype` the parameter storage dtype; None keeps what the
        checkpoint stored.
        """
        return cls._loaded(run, TextSettings, lambda model, settings: None, cls.from_settings, ema=ema,
                           mesh=mesh, layout=layout, dtype=dtype, param_dtype=param_dtype)

    @classmethod
    def from_settings(cls, model: nn.Module, variables: Variables, settings: TextSettings,
                      processor: Processor | None) -> TextGeneration:
        """The task `settings` describe over `model` and `variables`, reading text through
        `processor`: the previews' policy and budget become its defaults. A live objective
        (`LMObjective.build_task`) and a saved run (`from_saved`) build it alike."""
        if settings.adaptation is not None:
            from dew.objectives.lm.adaptation import InContext
            from dew.registry import from_record

            model = from_record(InContext, settings.adaptation).decoder(model)
        return cls(model, variables, processor, sampling=settings.sampling,
                   max_new_tokens=settings.max_new_tokens or None, prefix=settings.prefix)

    @traced_in_its_form
    def __call__(self, request: Request, max_new_tokens: int | None = None, *,
                 key: int | jax.Array, n: int | None = None,
                 sampling: Sampling | None = None, images: Media | None = None,
                 loop_passes: int | None = None) -> Generation:
        """`request`'s generation, at a looped model's `loop_passes` where given (`generate`'s)."""
        with region("inference.text"):
            inputs, budget, random_key = self._task_inputs(request, max_new_tokens, images, key)
            opened = self.model.max_seq_len if isinstance(self.model, Bounded) else None
            shaped, trips, capacity = _bucketed(inputs, budget, cache_ceiling(self.model), opened)
            generated = generate(cache_sized(self.model, capacity), self.placed, shaped, budget,
                                 key=random_key, sampling=self.controls(sampling),
                                 n=self.n if n is None else n, trips=trips, prefix=self.prefix,
                                 progress=self.progress, loop_passes=loop_passes)
            padding = shaped.tokens.shape[1] - inputs.tokens.shape[1]
            return self._decoded(_requested(generated, budget, padding))

    def decode(self, generation: Generation) -> tuple[str, ...]:
        """Return each row's valid continuation as text; raises ValueError without a processor."""
        with region("inference.text.decode"):
            return row_texts(functools.partial(decoded_rows, self.processor), generation,
                             generation.prompt_width)


@dataclass(frozen=True)
class BlockGeneration(_NativeTextTask):
    """Generates block-diffusion canvases from a block denoiser and its weights.

    A call runs prefill, refinement and the commits of clean tokens as one
    device computation. It returns a `CanvasGeneration`, which has no
    autoregressive likelihoods. When a call passes none, it uses the task's
    `process` (the published sampler configuration), its `max_new_tokens`
    budget and its `n` continuations per prompt. The `n` continuations of a
    prompt come back as `n` consecutive rows, in prompt order. The model
    is a `dew.nn.protocols.BlockDenoiser`, as DiffusionGemma is.
    """

    model: nn.Module
    variables: Variables
    process: BlockProcess
    processor: Processor | None = None
    eos_token_ids: tuple[int, ...] = ()
    pad_token_id: int = 0
    max_new_tokens: int | None = None
    max_length: int | None = None
    n: int = 1

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                   layout: Layout | None = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None) -> BlockGeneration:
        """Load the block-diffusion run `run` (its checkpoint pinned) as a task; `from_run` loads one
        from its directory.

        The task rebuilds the block denoiser that the checkpoint's inference
        record declares, over the checkpoint's weights,
        and samples with the run's saved `BlockProcess` over the canvas the
        model declares. The run's preview budget becomes the task's
        `max_new_tokens`, and its pad id the task's `pad_token_id`. A run
        whose model is not a `BlockDenoiser` raises `TypeError` naming the
        operations it lacks.

        The arguments work as in `TextGeneration.from_saved`: `ema` selects
        the averaged weights, `mesh` and `layout` place them, and the two
        dtypes override computation and storage.
        """
        return cls._loaded(run, BlockSettings, lambda model, settings: refuse_non_denoiser(model),
                           cls.from_settings, ema=ema, mesh=mesh, layout=layout, dtype=dtype,
                           param_dtype=param_dtype)

    @classmethod
    def from_settings(cls, model: nn.Module, variables: Variables, settings: BlockSettings,
                      processor: Processor | None) -> BlockGeneration:
        """The task `settings` describe over `model` and `variables`, reading text through
        `processor`: their process, pad id, end-of-sequence ids and canvas budget. A live objective
        (`BlockDiffusionObjective.build_task`) and a saved run (`from_saved`) build it alike."""
        return cls(model, variables, settings.process, processor, eos_token_ids=settings.eos_token_ids,
                   pad_token_id=settings.pad_token_id, max_new_tokens=settings.max_new_tokens or None)



    @traced_in_its_form
    def __call__(self, request: Request, max_new_tokens: int | None = None, *,
                 key: int | jax.Array, n: int | None = None,
                 process: BlockProcess | None = None, images: Media | None = None) -> CanvasGeneration:
        with region("inference.block"):
            inputs, budget, random_key = self._task_inputs(request, max_new_tokens, images, key)
            generated = (self.process if process is None else process).generate(
                self.model, self.placed, inputs, budget, key=random_key,
                n=self.n if n is None else n,
                eos_token_ids=self.eos_token_ids, pad_token_id=self.pad_token_id)
            return self._decoded(generated)

    def decode(self, generation: CanvasGeneration) -> tuple[str, ...]:
        """Return each row's valid continuation as text; raises ValueError without a processor."""
        return _canvas_text(self.processor, generation, "inference.block.decode")


@dataclass(frozen=True)
class MaskedGeneration(_NativeTextTask):
    """Samples a response with native MDLM, holding the prompt fixed: the whole response at once
    (`Unmask`), or a block of `block` places at a time as LLaDA2's releases walk
    (`DiscreteProcess.generate`'s `block`, `Confident`'s reveal).

    It does not reproduce LLaDA's or Dream's own remasking recipes. A whole-response walk's EOS
    trims the finished response and does not end its denoising early; a blockwise walk stops a
    row after the block that revealed its end. Results hold refinement counts and no
    autoregressive action likelihoods. When a call passes none, it uses the task's `steps`, its
    `max_new_tokens` response length and its `n` continuations per prompt.
    """

    model: nn.Module
    variables: Variables
    process: DiscreteProcess
    processor: Processor | None = None
    solver: Unmask | Confident = dataclasses.field(default_factory=Unmask)
    steps: int = MDLM_STEPS
    block: int | None = None
    eos_token_ids: tuple[int, ...] = ()
    pad_token_id: int = 0
    max_new_tokens: int | None = None
    max_length: int | None = None
    n: int = 1

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                   layout: Layout | None = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None) -> MaskedGeneration:
        """Load the masked-diffusion run `run` (its checkpoint pinned) as a task; `from_run` loads one
        from its directory.

        The task rebuilds the bidirectional model that the checkpoint's inference
        record declares, over the checkpoint's weights,
        and refines responses with MDLM over the run's own mask token, using
        the solver and step count the run saved. The model must score the
        whole row with every position reading the others (its logits or its
        own forward, `dew.nn.protocols.forward_method`, and `TokenModel` with
        `causal` False) and name a mask token (`TokenModel.mask_token_id`)
        that matches the saved process, or loading raises `ValueError`.

        The arguments work as in `TextGeneration.from_saved`, and the run's
        preview budget becomes the response length a call omits.
        """
        def checked(model: nn.Module, settings: MaskedSettings) -> None:
            refuse_causal(model)
            mask_id = model.mask_token_id if isinstance(model, TokenModel) else None
            if type(mask_id) is not int:
                raise ValueError(f"a saved masked run requires a model that names its mask token "
                                 f"(TokenModel.mask_token_id), and this {type(model).__name__} names none")
            if settings.process.mask_id != mask_id:
                raise ValueError("model and process mask token disagree")

        return cls._loaded(run, MaskedSettings, checked, cls.from_settings, ema=ema, mesh=mesh, layout=layout,
                           dtype=dtype, param_dtype=param_dtype)

    @classmethod
    def from_settings(cls, model: nn.Module, variables: Variables, settings: MaskedSettings,
                      processor: Processor | None) -> MaskedGeneration:
        """The task `settings` describe over `model` and `variables`, reading text through
        `processor`: their process, solver, step count, end-of-sequence ids and response budget. A
        live objective (`MaskedDiffusionObjective.build_task`) and a saved run (`from_saved`) build it
        alike."""
        assert isinstance(settings.solver, Unmask | Confident)
        return cls(model, variables, settings.process, processor, solver=settings.solver,
                   steps=settings.sampling_steps, block=settings.block, eos_token_ids=settings.eos_token_ids,
                   max_new_tokens=settings.max_new_tokens or None)



    @traced_in_its_form
    def __call__(self, request: Request, max_new_tokens: int | None = None, *,
                 key: int | jax.Array, n: int | None = None,
                 steps: int | None = None, images: Media | None = None) -> CanvasGeneration:
        with region("inference.masked"):
            inputs, budget, random_key = self._task_inputs(request, max_new_tokens, images, key)
            generated = self.process.generate(self.model, self.placed, inputs, budget, key=random_key,
                solver=self.solver, steps=self.steps if steps is None else steps,
                n=self.n if n is None else n,
                eos_token_ids=self.eos_token_ids, pad_token_id=self.pad_token_id, block=self.block)
            return self._decoded(generated)

    def decode(self, generation: CanvasGeneration) -> tuple[str, ...]:
        """Return each row's valid response as text; raises ValueError without a processor."""
        return _canvas_text(self.processor, generation, "inference.masked.decode")


__all__ = ["SHAPE_BUCKETS", "BlockGeneration", "MaskedGeneration", "Processor", "TextGeneration"]
