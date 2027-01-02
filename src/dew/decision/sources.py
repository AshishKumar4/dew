"""Released decision metadata and the bundle's task declaration.

The registered codec describes components; `Pretrained.load` resolves their
files, translates weights and places them through the ordinary native route.
"""

import dataclasses
import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Self

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew import _records
from dew.batch import Variables, part, thaw
from dew.data.text import HFTokenizer
from dew.inputs.spec import Condition
from dew.interop.composite import CompositeSource, HeadComponent, NativeComponent, SourceKind
from dew.interop.layouts import parameter_at
from dew.interop.pretrained import Pretrained
from dew.interop.release_record import RELEASE_FILE
from dew.interop.releases import ReleasePlan
from dew.interop.saved_sources import another_kind, saved_source
from dew.lora import FACTORS
from dew.nn.cross_attention import ContextEncoder
from dew.nn.sharding import drawn_axes
from dew.registry import dtype_name, from_record, import_path

from . import joint_checkpoint, laya
from .calibration import Calibration
from .formats import decision_format, decision_plan
from .head import DecisionHead, Head, JointSchemaHead
from .joint_checkpoint import HEAD_CONFIG, HEAD_WEIGHTS, _shaped
from .laya import CONFIG_FILE, IN_PROJ, LAYA_BUDGETS, LayaConfig, _token
from .layout import Layout, SegmentLayout, Specials
from .model import DecisionModel
from .release import released_decision
from .task import Decide

if TYPE_CHECKING:
    from jax.sharding import Mesh
    from jax.typing import DTypeLike

    from dew.distributed.placement import Layout as Placement, MeshSpec
    from dew.inference.tasks import SavedRun


def _draw(head: nn.Module, backbone: nn.Module, key: jax.Array, variables: Variables) -> Variables:
    return DecisionModel(backbone, from_record(Head, head)).initialize_head(
        key, variables, jnp.zeros((1, 1), jnp.int32))


def initialized_head(head: nn.Module, backbone: Pretrained) -> Variables:
    """Initial variables for a release with an optional readout tensor file."""
    return _draw(head, backbone.model, jax.random.key(0), backbone.variables)


@dataclasses.dataclass(frozen=True)
class DecisionHeadSource(HeadComponent):
    """A released head reads its backbone's states. A standalone joint head states their width.
    Each external tensor schema binds only the fields its own weight header determines."""

    bind_shapes: Callable[[Mapping[str, object], int, Mapping[str, tuple[int, ...]] | None],
                          Mapping[str, int] | None] | None = None

    def axes(self, head: nn.Module, backbone: Pretrained) -> dict[tuple[str, ...], tuple[str | None, ...]]:
        shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), backbone.variables)
        return drawn_axes(partial(_draw, head, backbone.model), shapes)

    def build(self, backbone: Pretrained | None, dtype: str, *,
              shapes: Mapping[str, tuple[int, ...]] | None) -> Head:
        held = _records.record(self.record, "head")
        fields = dict(_records.record(held["fields"], "head.fields"))
        stored_width = fields.pop("hidden_size", None)
        if backbone is None:
            width, compute = _records.integer(stored_width, "standalone head hidden_size"), dtype
        else:
            width, compute = DecisionModel.head_size(backbone.model)
        if self.bind_shapes is not None and (sizes := self.bind_shapes(fields, width, shapes)):
            fields.update(sizes)
        fields["dtype"] = None if compute is None else dtype_name(compute)
        return Head.from_record({**held, "fields": fields}, width)


def _backbone_fields(backbone: Pretrained) -> dict:
    return {field.name: getattr(backbone, field.name) for field in dataclasses.fields(Pretrained)}


@dataclasses.dataclass(frozen=True, kw_only=True)
class PretrainedDecision(Pretrained):
    """A native backbone bundle with its readout and declared decision task.
    Inherited adaptation operates on the backbone; the readout retains its own variables. The release
    is the backbone and its readout together, in the format its head is released in
    (`dew.decision.formats`, `release_plan`): `save` writes both, and `export` returns every tensor that
    release holds, the readout's beside the backbone's, by its name in the release's files, which a weight
    push (`NCCLPush`) sends; `backbone` is the backbone alone."""

    head: Head
    head_variables: Variables
    layout: Layout
    specials: Specials
    calibration: Calibration
    decision_tokenizer: HFTokenizer
    assumed: frozenset[str] = frozenset()
    """The question budgets its layout holds that its release states none of, Laya's own
    (`LAYA_BUDGETS`), as a run reports where each came from."""
    context_encoder: ContextEncoder = "table"
    """How its model encodes a row's context for its cross-attention (`DecisionModel.context_encoder`):
    a run's task's own, which a run started from the bundle trains on as it was trained (row 4797); a
    release, whose backbone reads no context, the token table's."""
    named_encoder: str | None = None
    """The encoder the release it was read from names for its readers (Laya's `encoder`), which a release
    of it names again (`dew.decision.laya.head_files`); None where it named none or was not read from one."""
    context: Condition | None = None
    """A run's task's configured context encoder (`DecisionModel.context`), bound to the task's trained
    weights, which a run started from the bundle reads its context with as the task did; None for the
    backbone's own (`context_encoder`). Its backbone reads a context through cross-attention, which no
    release format writes."""

    def map_variables(self, transform: Callable[[Variables], Variables]) -> Self:
        """This bundle with each of its trees transformed (`Pretrained.map_variables`): the backbone's, the
        head's and its configured context encoder's weights (`context`), which a load places, casts or
        holds as shapes as it does the rest."""
        context = self.context
        if context is not None:
            encoder = dataclasses.replace(context.encoder, params=transform(context.encoder.params))
            context = dataclasses.replace(context, encoder=encoder)
        return dataclasses.replace(self, variables=transform(self.variables),
                                   head_variables=transform(self.head_variables), context=context)

    def backbone(self) -> Pretrained:
        """The native backbone alone, as it was read and as it is adapted (`adapt`), without the
        readout: its own `export` and `save`, which its release places beside the readout
        (`dew.decision.formats.decision_plan`)."""
        return Pretrained(**_backbone_fields(self))

    def export(self, variables: Mapping[str, object] | None = None) -> Mapping[str, np.ndarray]:
        """Every tensor the release `save` writes, the readout's beside the backbone's, by its name in the
        release's files; `variables`, a trainer's split of the backbone's, in place of the bundle's."""
        return self.release_plan(variables).tensors()

    def release_plan(self, variables: Mapping[str, object] | None = None) -> ReleasePlan:
        """Its release in the format its head is released in (`dew.decision.formats.decision_plan`), with
        `variables` in place of the backbone's, which `save` writes."""
        bundle = self if variables is None else dataclasses.replace(self, variables=dict(variables))
        return decision_plan(bundle)

    def pipeline(self) -> Decide:
        return Decide.of(self.packed())

    @classmethod
    def from_saved(cls, run: "SavedRun", *, ema: bool | None = None, mesh: "MeshSpec | Mesh | None" = None,
                   layout: "Placement | None" = None, dtype: "DTypeLike | None" = None,
                   param_dtype: "DTypeLike | None" = None, on_host: bool = False,
                   max_seq_len: int | None = None) -> Self:
        """The bundle of the task a decision run's step holds (its own `from_saved`, `of`): its head, layout,
        calibration and weights the run's, under the numerics its step trained in (`SavedRun.formed`), its
        backbone's cache `max_seq_len` slots where given, which only then is asked of the task. A run of
        another task is refused before its weights are read, naming the kind it is (`saved_source`)."""
        task = run.objective.saved_task
        if task is None or not issubclass(task, Decide):
            found = saved_source(run, Pretrained, run.directory, "from_run").kind
            raise another_kind(found, cls, run.directory, "from_run")
        sized = {} if max_seq_len is None else {"max_seq_len": max_seq_len}
        return cls.of(run.formed(lambda: task.from_saved(
            run, ema=ema, mesh=mesh, layout=layout, dtype=dtype, param_dtype=param_dtype, on_host=on_host,
            **sized)))

    @classmethod
    def of(cls, task: Decide) -> Self:
        """The release bundle of `task`, as it is written (`save`) in the format its head is read from: its
        backbone a decoder bundle (`PretrainedDecoder.from_model`, its LoRA factors merged into their
        kernels), its head and their variables, its layout, calibration, special tokens and tokenizer; the
        inverse of `Decide.released`, which a run's task and a loaded release are both written through.
        A tokenizer with no files to write, a backbone no decoder family states and one carrying LoRA factors
        its model binds to no adapter are refused; a backbone with cross-attention is its source's family's,
        carrying it. A head no format holds (`dew.decision.formats`, a release's own readout of codes:
        `CodeReadout`) bundles as itself, its release its task's native one (`decision_plan`)."""
        from dew.interop.pretrained import PretrainedDecoder

        if not isinstance(task.tokenizer, HFTokenizer):
            raise ValueError("a released checkpoint holds the files of a Hugging Face tokenizer, and this "
                             f"task's is a {type(task.tokenizer).__name__}")
        head = task.model.head
        # The backbone's weights split as the task holds them (an adapter's factors training beside its frozen
        # base, `FROZEN`), as a decoder run's bundle holds its run's (`Pretrained.from_saved`): a run started
        # from the bundle trains what the task's run trained, its base frozen (row 15718: thawed, a run
        # started from an adapter run trained its base).
        encoder, backbone = task.model.backbone, part(task.variables, "backbone")
        # A backbone a decision context reads through cross-attention is its source's, carrying the task's
        # model (`PretrainedDecoder.carrying`).
        decoder = PretrainedDecoder.carrying(encoder, backbone).bound(encoder, backbone)
        if decoder.adapter is None and any(isinstance(key, jax.tree_util.DictKey) and key.key in FACTORS
                                           for path, _ in jax.tree_util.tree_leaves_with_path(backbone)
                                           for key in path):
            raise ValueError("the backbone carries LoRA factors its model binds to no adapter")
        # The task's numerics and kernel pins, which a decoder bundle built of its model states none of.
        held = _backbone_fields(decoder)
        held.update(numerics=task.precision, kernels=task.kernels)
        # The layout as the task was given it (`Decide.declared`): a sharing a task derives to serve over its
        # backbone (`shared_for`), a cap at its window, is no statement of the release's, which each reader
        # derives again over its own window (a run trained from it, a server of it).
        return cls(**held, head=head, head_variables=thaw(part(task.variables, "head")), layout=task.declared,
                   specials=task.specials, calibration=task.calibration, decision_tokenizer=task.tokenizer,
                   context_encoder=task.model.context_encoder, named_encoder=task.named_encoder,
                   context=_trained_context(task))

    @classmethod
    def from_components(cls, backbone: Pretrained, head: Head, head_variables: Variables,
                        directory: Path, tokenizer_folder: str, *, layout: Layout,
                        calibration: Calibration, strict_specials: bool,
                        assumed: frozenset[str] = frozenset(), named_encoder: str | None = None) -> Self:
        tokenizer = HFTokenizer(str(directory / tokenizer_folder), local_files_only=True)
        if strict_specials:
            hf = tokenizer.tokenizer
            specials = Specials(begin=_token(hf.cls_token_id, "cls"),
                                separator=_token(hf.sep_token_id, "sep"),
                                marker=_token(hf.mask_token_id, "mask"), marker_text=str(hf.mask_token),
                                pad=_token(hf.pad_token_id, "pad"))
        else:
            specials = Specials.of(tokenizer)
        inherited = _backbone_fields(backbone)
        inherited["source"] = directory
        return cls(**inherited, head=head, head_variables=head_variables, layout=layout, specials=specials,
                   calibration=calibration, decision_tokenizer=tokenizer, assumed=assumed,
                   named_encoder=named_encoder)




def _trained_context(task: Decide) -> Condition | None:
    """`task`'s configured context condition (`DecisionModel.context`) bound to its trained weights
    (`Condition.bound` over its record and the task's `context` module), which a bundle carries."""
    from dew.registry import to_record

    if task.model.context is None:
        return None
    held = _records.record(to_record(task.model.context, Condition), "context condition")
    return Condition.bound(held, params=thaw(part(task.variables, "context"))["params"])


class DecisionSource(SourceKind):
    """The metadata signatures of Laya and joint-head releases."""

    @staticmethod
    def describe(directory: Path, overrides: Mapping[str, object] | None = None) -> CompositeSource | None:
        # A Laya or joint-head layout reads nothing a backbone's modeling_overrides change.
        if (directory / CONFIG_FILE).is_file():
            release = decision_format("laya")
            config, stated = LayaConfig.read(
                _records.record(json.loads((directory / CONFIG_FILE).read_text()), CONFIG_FILE))
            encoder = f"{release.folder}/config.json"
            native = _records.record(json.loads((directory / encoder).read_text()), encoder)
            backbone = NativeComponent({**native, **release.states}, config_folder=release.folder,
                                       tensor_prefix=release.prefix)
            head = DecisionHeadSource(
                {"class": import_path(DecisionHead), "fields": {"layers": config.head_layers}},
                partial(parameter_at, laya.ROUTES), IN_PROJ)
            # The release's own budgets, as its config states them, Laya's where it states none.
            layout, assumed = config.layout(), frozenset(LAYA_BUDGETS) - stated
            calibration = Calibration(config.temperatures())
            # The layout and calibration the release states, over those Laya's own file derives.
            derived = layout
            layout, calibration = released_decision(directory, layout, calibration, joint=False)
            if config.option_layout == RELEASE_FILE and layout is derived:
                raise ValueError(f"{CONFIG_FILE} leaves its layout to {RELEASE_FILE}, which states none in "
                                 f"{directory}")
            assumed = assumed if layout is derived else frozenset()
            tokenizer_folder, strict_specials, named = release.tokenizer_folder, True, config.encoder
        elif (directory / HEAD_CONFIG).is_file():
            config = _records.record(json.loads((directory / HEAD_CONFIG).read_text()), HEAD_CONFIG)
            if _records.number(config.get("dropout", 0.0), "dropout"):
                raise ValueError("the stored head drops out at a rate Dew's head does not train with")
            config_path = directory / "config.json"
            backbone = (NativeComponent(_records.record(json.loads(config_path.read_text()), "config.json"))
                        if config_path.is_file() else None)
            fields = {key: _records.integer(config[key], key) for key in joint_checkpoint.SIZES}
            head = DecisionHeadSource(_records.json_value({"class": import_path(JointSchemaHead),
                                                          "fields": fields}, "head"),
                                      partial(parameter_at, joint_checkpoint.ROUTES), IN_PROJ, HEAD_WEIGHTS,
                                      partial(_shaped, fields["hidden_size"]))
            layout, calibration = released_decision(directory, SegmentLayout.joint_row(), Calibration(),
                                                          joint=True)
            assumed = frozenset()
            tokenizer_folder, strict_specials, named = decision_format("joint").tokenizer_folder, False, None
        else:
            return None
        return CompositeSource(backbone, head,
                               PretrainedDecision, PretrainedDecision.from_components, tokenizer_folder,
                               {"layout": layout, "calibration": calibration, "assumed": assumed,
                                "strict_specials": strict_specials, "named_encoder": named})
