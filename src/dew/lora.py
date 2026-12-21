"""Low-rank adapters (LoRA) for Dew models.

LoRA is from arXiv 2106.09685. Next to a target kernel `W` of shape
`[in..., out...]`, the tree holds `lora_A` of shape `[in..., r]` and `lora_B` of
shape `[r, out...]`, and the module computes `x W + scale * (x A) B` with
`scale = alpha / r` (`alpha / sqrt(r)` for rsLoRA, arXiv 2312.03732). Merging
adds `scale * A B` into the kernel and removes the factors. A target is its
module's path in the tree, such as `("params", "layers_0", "self_attn", "q_proj")`,
so one description works for every model.

`LoRA` is the adapter spec a user writes and a run records, with PEFT's own
fields. `LoRA.apply` attaches it to a model and its variables, and `LoRA.load`
reads one from disk. Both return an `Adapter`, which holds the adapted model;
the variables, with the factors under `params` and every base weight under
`FROZEN`, so any objective trains only the factors; and the bindings that
`merge` and `save` use. The adapted model wraps `apply` and `init` in a Flax
method interceptor instead of swapping modules, and adds `FROZEN` back into
`params` itself. It also handles what PEFT's wrapper layers do: the factor
shapes of a `DenseGeneral` with several contracted axes, the kernel path's
compute dtype, dropout on the branch input, and the parameter names that the
merge and the export agree on.

The file formats are the references' own. PEFT's directory
(`adapter_config.json`, `adapter_model.safetensors`, keys
`base_model.model.<module>.lora_A.weight`) is what Transformers loads. The
Diffusers file (`pytorch_lora_weights.safetensors`, keys
`<component>.<module>.lora_A.weight`, with each component's PEFT config in the
header's `lora_adapter_metadata`) is what a pipeline's `load_lora_weights`
reads. Kohya/sgm keys are not accepted. Module names resolve to tree paths
through a loaded source's `Pretrained.layouts`; a model built from the registry
passes none, and `bound_layouts` reads the names and shapes from its own
kernels.
"""
from __future__ import annotations

import contextvars
import dataclasses
import functools
import json
import math
import numbers
import re
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path as FilePath
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, traverse_util
from flax.core import meta
from flax.linen.dtypes import canonicalize_dtype, promote_dtype
from flax.linen.module import Interceptor
from flax.nnx import bridge

from dew._cache import INTERCEPTED
from dew._records import finite, scoped
from dew.batch import (
    FROZEN,
    Path,
    Variables,
    freeze,
    leaves_by_path,
    merge as overlay,
    part,
    select,
    thaw,
    unboxed,
)
from dew.distributed.host import frozen_as_stored
from dew.interop.safetensors_io import read_file, write_file
from dew.interop.streaming import WeightLayout
from dew.nn.backbones.layer_names import (
    Deferred,
    RunCut,
    cut_runs,
    deferred,
    group_layers,
    stacked_by_stage,
    stage_count,
    stored_layers,
)
from dew.nn.dense import _contractions, _linear_site, _plain_dense
from dew.nn.dropout import Dropout, adapter_dropping
from dew.nn.flops import (
    MissingFlopsCount,
    counted_flops,
    frozen_training_flops,
    parameter_flops,
    projection_flops,
)
from dew.nn.kernels import low_rank, selection
from dew.nn.kernels.options import owned_program
from dew.nn.kernels.projections import recipe_takes
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.precision import accumulated, at_least_fp32, biased, exact_float32, float32_dot_general
from dew.nn.projections import model_tree, split_held_groups, targeted_groups, unpacked
from dew.nn.protocols import (
    Adapted,
    Counted,
    CountedConditionedSpatial,
    CountedImages,
    CountedLogits,
    CountedLogitsTraining,
    CountedMatrixUsage,
    CountedMultimodal,
    CountedParameters,
    CountedPredictionParameters,
    CountedPredictions,
    CountedPredictionTraining,
    CountedSelectedLogits,
    CountedSelectedLogitsTraining,
    CountedSequences,
    CountedSpatial,
    CountedTraining,
    CountedVideo,
    ProjectionGroup,
    StagedStacks,
)
from dew.nn.sharding import LOW_RANK_FACTORS, declared, factor_axes, stored_paths
from dew.quantization import (
    FROZEN_FP8,
    QUANTIZATION,
    InputQuantization,
    decoded_frozen_fp8,
    measured_fp8_sites,
)
from dew.registry import Wrapper, rebuilt, wrapper_layers

PEFT_CONFIG = "adapter_config.json"
PEFT_WEIGHTS = "adapter_model.safetensors"
PEFT_PREFIX = "base_model.model."
DIFFUSERS_WEIGHTS = "pytorch_lora_weights.safetensors"
DIFFUSERS_METADATA = "lora_adapter_metadata"

FACTORS = LOW_RANK_FACTORS


def stored_name(module: str, factor: str) -> str:
    """A factor's (`FACTORS`) stored tensor name under its module's: `<module>.<factor>.weight`, PEFT's
    and Diffusers' `lora_A.weight` and `lora_B.weight`."""
    return f"{module}.{factor}.weight"


def stored_factor(name: str) -> tuple[str, str] | None:
    """The module and the factor (`FACTORS`) a stored tensor name holds (`stored_name`), None where it
    holds no factor."""
    for factor in FACTORS:
        suffix = stored_name("", factor)
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[:-len(suffix)], factor
    return None
# PEFT's init: A as torch's Linear default, kaiming-uniform with a=sqrt(5),
# which is uniform on +-1/sqrt(fan_in); B zero, so a fresh adapter is the
# identity.
INIT_A = nn.initializers.variance_scaling(1 / 3, "fan_in", "uniform")
INIT_B = nn.initializers.zeros
FACTOR_DTYPE = jnp.float32
"""What an adapter's factors are stored in, whatever its base's storage: attached, loaded or
initialized by the model rebuilt from its record."""


@dataclass(frozen=True)
class Target:
    """One adapted kernel's rank and alpha."""

    rank: int
    alpha: float


def _rank(owner: str, rank: object) -> int:
    """`rank`, refused unless a positive int. This and `_alpha` and `_dropout`
    hold the numbers every description of an adapter states (a `LoRA`, an
    `AdapterRecord`, a PEFT or Diffusers file's config) to one rule."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"{owner}: rank must be a positive integer, not {rank!r}")
    return rank


def _dropout(owner: str, dropout: object) -> float:
    """`dropout` as a float, refused outside [0, 1)."""
    if isinstance(dropout, bool) or not isinstance(dropout, numbers.Real) or not 0 <= float(dropout) < 1:
        raise ValueError(f"{owner}: dropout must be in [0, 1), not {dropout!r}")
    return float(dropout)


@dataclass(frozen=True)
class LoRA:
    """A low-rank adapter spec with PEFT's own fields.

    A user writes it and a run records it (`RunConfig.lora`,
    `--lora.rank 16 --lora.modules q_proj v_proj`).

    `modules` are PEFT's `target_modules`. A projection matches when its name
    relative to the model (`model.layers.0.self_attn.q_proj`, or `to_q` under a
    pipeline component) equals an entry or ends in `.` followed by the entry.
    `alpha` None means twice the rank. `rslora` scales by `alpha / sqrt(rank)`, and
    `dropout` drops the branch's input in a training forward pass. `rank` must be a
    positive int, `modules` must name at least one projection, and `dropout` must be
    in [0, 1).

    `source` starts the adapter from an imported one's factors instead of a fresh
    draw (`--lora.source`): a PEFT adapter directory or a Diffusers file, local or
    a Hub repo as `repo` or `repo@revision`, which a run records as `repo@commit`
    (`resolved`). `weight_name` names its file, or a folder of PEFT's files, as
    Diffusers' does (`--lora.weight-name`); without it a source's PEFT files, its
    Diffusers file or its one root `.safetensors` file is read. The spec states what
    the file holds, and an adapter whose ranks, alpha, targets, rslora or dropout
    differ from it is refused.
    """

    rank: int
    modules: tuple[str, ...]
    alpha: float | None = None
    rslora: bool = False
    dropout: float = 0.0
    source: str | None = None
    weight_name: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.modules, str):
            raise ValueError("modules is a sequence of module names, not one string")
        object.__setattr__(self, "modules", tuple(self.modules))
        _rank("LoRA", self.rank)
        if self.alpha is not None:
            finite(self.alpha, "LoRA: alpha")
        if self.weight_name is not None and self.source is None:
            raise ValueError("LoRA: weight_name names a file of the imported adapter `source`, which is "
                             "unset")
        _dropout("LoRA", self.dropout)
        if not self.modules or any(not isinstance(module, str) or not module for module in self.modules):
            raise ValueError("modules names at least one projection")

    def apply(self, model: nn.Module, variables: Variables, *, key: int | jax.Array,
              layouts: Mapping[str, WeightLayout] | None = None,
              fp8_base: InputQuantization | None = None,
              base: AdapterBase | None = None) -> Adapter:
        """Attach this adapter to `model` over `variables` and draw its factors, or read them from
        `source`, refused unless they are the adapter this spec states.

        `layouts` maps module names to tree paths: `Pretrained.layouts` for a loaded
        source, or None for a model built from its class, whose own module paths are
        its names. `base` is the published model `model` was loaded from
        (`Pretrained.adapt` passes it), which each component's PEFT config names. An
        entry of `modules` that matches no projection is refused. A is drawn per
        module from `key` in sorted name order, the way PEFT draws it, and B is
        zero, so the adapted model computes exactly what the source does.

        `fp8_base` (`fp8_base`'s measurement) runs its frozen sites' products in
        FP8: their kernels are packed from the base this adapter freezes, and the
        model computes them under the record, inside the adapter's branch. FP8
        changes the function, by about E4M3's rounding of each operand. Until an
        FP8 product keeps fp32's sums (ledger 1625) it saves neither memory nor
        time: its codes take two bytes a parameter, as bf16's do, and multiply as
        bf16 values (`dew.quantization.frozen_fp8_product`).
        """
        from dew.nn.inputs import request_key

        _refuse_unadaptable(model)
        # A draw boxes the parameters its modules declare the axes of. The adapter holds the store as the
        # caller does and binds each layer's own projection off its shapes (`layer_shapes`); an FP8 base
        # packs its sites' codes from each layer's own kernels (`_fp8_packed`).
        # A group packed over members trained apart splits, so the adapter's split keeps each as it was.
        variables = unpacked(model, unboxed(variables), mixed=True)
        if fp8_base is not None:
            variables = model_tree(model, variables)
            model = fp8_base.joined(model)
        scaling = 2.0 * self.rank if self.alpha is None else float(self.alpha)
        if self.source is not None:
            return self._imported(self.source, model, variables, layouts, scaling, base)
        source, variables = variables, layer_shapes(model, variables)
        bound = _named(bound_layouts(model, variables, layouts or {}), self.modules)
        targets: dict[Path, Target] = {}
        leaves: dict = {}
        keys = jax.random.split(request_key(key), len(bound))
        for name, factor_key in zip(sorted(bound), keys, strict=True):
            factors = _factors(name, bound[name], variables, self.rank)
            shape_a, shape_b = factors.shapes(self.rank)
            targets[factors.module] = Target(self.rank, scaling)
            _insert_factors(leaves, factors.module, INIT_A(factor_key, shape_a, FACTOR_DTYPE),
                            INIT_B(factor_key, shape_b, FACTOR_DTYPE))
        bases = {} if base is None else dict.fromkeys(_components(bound) or {""}, base)
        return Adapter.bound(model, overlay(source, leaves), targets, self.rslora, self.dropout, bound,
                             bases)

    def _imported(self, source: str, model: nn.Module, variables: Variables,
                  layouts: Mapping[str, WeightLayout] | None, scaling: float,
                  base: AdapterBase | None) -> Adapter:
        """The adapter `source` holds over `variables` (`load`), bound to `base` where the bundle names
        one, refused unless it binds the projections `modules` selects at this spec's rank, alpha,
        rslora and dropout."""
        # The commit the run records (`resolved`), so what it loads is what it names.
        from dew.interop.sources import pinned_source

        adapter = LoRA.load(model, variables, _adapter_files(pinned_source(source), self.weight_name),
                            layouts=layouts, base=base)
        wanted = set(_named(bound_layouts(model, layer_shapes(model, variables), layouts or {}),
                            self.modules))
        stated = {"targets": sorted(wanted), "rank": self.rank, "alpha": scaling, "rslora": self.rslora,
                  "dropout": self.dropout}
        targets = adapter.targets.values()
        held = {"targets": sorted(adapter.layouts), "rank": {target.rank for target in targets},
                "alpha": {target.alpha for target in targets}, "rslora": adapter.rslora,
                "dropout": adapter.dropout}
        # Each target states its own rank and alpha: the spec's are every target's.
        differ = [name for name in stated
                  if held[name] != ({stated[name]} if name in ("rank", "alpha") else stated[name])]
        if differ:
            raise ValueError(f"{source} holds another adapter than this spec states: its "
                             + ", ".join(f"{name} {held[name]!r}, not {stated[name]!r}" for name in differ))
        return adapter

    def resolved(self) -> LoRA:
        """This spec with a Hub `source` at the commit its revision resolves to now
        (`SourceReference.pinned`; offline the commit the cache holds), as a run records it; a local
        source, or none, as it is."""
        from dew.interop.sources import pinned_source

        return self if self.source is None else dataclasses.replace(self, source=pinned_source(self.source))

    def fp8_base(self, model: nn.Module, variables: Variables, *, tokens: int,
                 modules: Sequence[str] | None = None,
                 layouts: Mapping[str, WeightLayout] | None = None) -> InputQuantization:
        """Measure which projections of the base this adapter freezes run
        faster in FP8 at `tokens` rows a step, on process 0's GPU for the
        whole pool, and return the record `apply` takes as its `fp8_base`
        (`measured_fp8_sites`): the sites whose FP8 product, Dew's own FP8
        GEMM on Hopper's and Blackwell's tensor cores (`quantization._fp8_rows`),
        measures faster than bf16's there (ledger 1625, row 3620).

        `modules` names the projections as `modules` does (this adapter's own
        when None) and `layouts` resolves them as `apply` does. The
        measurement holds the GPU; a run records its result, so a rerun
        reproduces the choice without measuring.
        """
        layered = thaw(model_tree(model, variables))
        bound = _named(bound_layouts(model, layered, layouts or {}),
                       self.modules if modules is None else tuple(modules))
        sites = tuple("/".join(layout.paths[0][1:-1]) for layout in bound.values())
        return measured_fp8_sites(layered, sites, tokens)

    @staticmethod
    def load(model: nn.Module, variables: Variables, path: str | FilePath, *,
             layouts: Mapping[str, WeightLayout] | None = None, base: AdapterBase | None = None) -> Adapter:
        """Return the adapter a PEFT directory or Diffusers file holds, attached to `model`.

        The adapter goes over `variables` with its factors in place. `path` is a PEFT
        adapter directory or a Diffusers file (or the directory that holds one), and
        `layouts` is read as in `apply`. Targets the model does not have, tensors
        whose shapes do not fit the bound weight, ranks that disagree with the config,
        and PEFT features this loader does not support are refused by name. `base` names the
        published model the adapter now binds to, in place of the base each config names, as
        `apply`'s does.
        """
        _refuse_unadaptable(model)
        # Held as the caller holds it, but a group packed over members trained apart, which splits so the
        # adapter's split keeps each as it was; each layer's projection bound off its shapes (`layer_shapes`).
        variables = unpacked(model, variables, mixed=True)
        shapes = layer_shapes(model, variables)
        bound = bound_layouts(model, shapes, layouts or {})
        path = FilePath(path)
        if (path / PEFT_WEIGHTS).is_file():
            where = str(path / PEFT_CONFIG)
            config = _Config.read(json.loads(FilePath(where).read_text()), where)
            tensors, _ = read_file(path / PEFT_WEIGHTS)
            return _place(model, bound, variables, shapes,
                          _entries(_components(bound), tensors, {"": config}, PEFT_PREFIX), base)
        file = path if path.is_file() else path / DIFFUSERS_WEIGHTS
        if not file.is_file():
            raise FileNotFoundError(f"{path} holds neither {PEFT_WEIGHTS} nor {DIFFUSERS_WEIGHTS}")
        tensors, metadata = read_file(file)
        configs = _diffusers_configs(tensors, metadata.get(DIFFUSERS_METADATA), str(file))
        return _place(model, bound, variables, shapes, _entries(_components(bound), tensors, configs, ""),
                      base)


def _adapter_selection(listed: Collection[str], weight_name: str | None) -> tuple[str, tuple[str, ...]]:
    """What `LoRA.load` reads of an adapter whose files are `listed` (relative names): the path it
    loads and the files it reads there. Inside `weight_name` where given (a Diffusers file, or a folder
    of PEFT's files), else at the root: PEFT's pair, Diffusers' file, or the one `.safetensors` file.
    Several such files with none named are refused."""
    folder = "" if weight_name is None or weight_name in listed else weight_name.strip("/")
    if weight_name is not None and not folder:
        return weight_name, (weight_name,)
    prefix = f"{folder}/" if folder else ""
    here = {name.removeprefix(prefix) for name in listed if name.startswith(prefix)}
    if PEFT_WEIGHTS in here and PEFT_CONFIG in here:
        return folder, (prefix + PEFT_CONFIG, prefix + PEFT_WEIGHTS)
    single = [DIFFUSERS_WEIGHTS] if DIFFUSERS_WEIGHTS in here else sorted(
        name for name in here if "/" not in name and name.endswith(".safetensors"))
    if len(single) != 1:
        where = folder or "its root"
        raise FileNotFoundError(f"the adapter holds no file Dew takes for it ({PEFT_WEIGHTS} with its "
                                f"config, {DIFFUSERS_WEIGHTS} or one .safetensors file) at {where}: "
                                f"{single}; name the file with --lora.weight-name")
    return prefix + single[0], (prefix + single[0],)


def _adapter_files(source: str, weight_name: str | None) -> FilePath:
    """The path `LoRA.load` reads of `source`, a local directory or file or a Hub repo at its pinned
    commit, chosen alike from either's files (`_adapter_selection`); a Hub repo's selected files alone
    are fetched."""
    local = FilePath(source)
    if local.exists():
        # The folder itself is listed, through a link to it too.
        folder = local if weight_name is None else local / weight_name
        if folder.is_file():
            return folder
        held = [path.name for path in folder.iterdir() if path.is_file()]
        return folder / _adapter_selection(held, None)[0]
    from dew.interop.sources import SourceReference, repo_files

    # The commit's own files alone are read: a cache holding the adapter's and none of the repo's other
    # files serves it offline.
    reference = SourceReference.parse(source).pinned()
    root = reference.cached()
    loaded, read = _adapter_selection(repo_files(reference.name, root), weight_name)
    for name in read:
        reference.file(root, name)
    return root / loaded


@dataclass(frozen=True)
class AdapterBase:
    """The published model an adapter was bound to: its Hub id and the commit the Hub resolved it
    to. PEFT's config names them (`base_model_name_or_path`, `revision`), so a reader on any machine
    loads the adapter onto the same weights. A config another tool wrote may name a base without a
    commit, which is read and written back as it is. An adapter holds one for each component a
    config names, since a pipeline file's components each name their own (`Adapter.bases`), and a
    run's record holds them (`AdapterRecord`), as it holds each target's binding."""

    name: str
    revision: str | None


@dataclass(frozen=True, eq=False)
class Adapter:
    """A low-rank adapter bound to one model, as `LoRA.apply` and `LoRA.load` return it.

    Two adapters compare equal only if they are the same object; compare their
    `targets` and `layouts` to compare what they bind.

    `model` computes the adapter branch in every target module and adds `FROZEN`
    back into `params` itself, so any objective can apply it to the split tree.
    `variables` holds the factors under `params` and every base weight under
    `FROZEN`, so the optimizer updates only the factors. `targets` lists the
    adapted modules' paths with their rank and alpha. `layouts` holds the
    bindings, keyed by the name a file stores each module under, that `save`
    writes the factors back through.
    """

    model: nn.Module
    variables: Variables

    @property
    def _binding(self) -> _Bound:
        """The settings `model` was adapted with (`_Bound`), the one record its branch computes from and
        `merge` and `save` read."""
        adapted = type(self.model)
        if not isinstance(adapted, Adapted):
            raise TypeError(f"{adapted.__name__} is not adapted, so it carries no adapter")
        return adapted._dew_lora_bound

    @property
    def targets(self) -> Mapping[Path, Target]:
        return self._binding.targets

    @property
    def rslora(self) -> bool:
        return self._binding.rslora

    @property
    def dropout(self) -> float:
        return self._binding.dropout

    @property
    def layouts(self) -> Mapping[str, WeightLayout]:
        return self._binding.layouts

    @property
    def bases(self) -> Mapping[str, AdapterBase]:
        return self._binding.bases

    @classmethod
    def bound(cls, model: nn.Module, variables: Variables, targets: Mapping[Path, Target], rslora: bool,
              dropout: float, layouts: Mapping[str, WeightLayout],
              bases: Mapping[str, AdapterBase] | None = None) -> Adapter:
        """Adapt `model` to `targets` and split `variables` into factors and frozen weights.

        The factors go under `params` and everything else under `FROZEN`,
        but what a split tree already trains keeps training (`freeze`), as do
        a cross-attention block's leaves (`crossing`), which a source attached
        unsplit holds beside its weights (`Pretrained.with_cross_attention`).
        `bases` are the published models its components were bound to
        (`Adapter.bases`).
        """
        from dew.nn.cross_attention import crossing

        adapted = _adapted(model, _Bound(targets, rslora, dropout, layouts, dict(bases or {})))
        factors = {(*path, factor) for path in targets for factor in FACTORS}
        split = frozen_as_stored(variables, lambda path: path in factors or crossing(path))
        return cls(adapted, _fp8_packed(model, split))

    @classmethod
    def from_run(cls, directory: str | FilePath, *, step: int | str | None = None,
                 ema: bool | None = None, trust: Sequence[str] = ()) -> Adapter:
        """Return the adapter a run trained, rebuilt from the run's own record and checkpoint.

        It holds the adapted model, the checkpoint's variables and the bindings the
        run recorded, so `save` writes the factors under the source's names without
        the source at hand: the recorded model's own part of a tree that nests it
        beside others (`Objective._recorded_part`, a decision's backbone). A recorded
        binding whose shapes do not fit the restored factors is refused by name.
        `trust` is as `TextGeneration.from_run` takes it.
        """
        from dew.inference.tasks import SavedRun, saved_model

        # Its weights and model record alone, which no path of the source's release holds (`selected`).
        run = SavedRun.selected(str(directory), step, trust)
        config = saved_model(run.record, None)
        adapter = recorded_adapter(config.wrappers)
        if adapter is None:
            raise ValueError(f"{directory} trained no adapter")
        variables = run.variables(ema=ema)
        # The recorded model's own tree, where the objective's nests it beside parts the record leaves out.
        if run.objective._recorded_part is not None:
            variables = part(variables, run.objective._recorded_part)
        return cls.recorded(config.build(), variables, adapter)

    @classmethod
    def recorded(cls, model: nn.Module, variables: Variables, adapter: AdapterRecord) -> Adapter:
        """Return the adapter a model record's `adapter` describes.

        It goes over the adapted `model` and a checkpoint's `variables`. The model holds the adapter's
        settings (`_Bound`), so a record that describes other settings than the ones it was adapted
        with is refused rather than read past.
        """
        adapted = type(model)
        if not isinstance(adapted, Adapted):
            raise ValueError(f"{adapted.__name__} is not adapted, so it carries no adapter")
        if _record(adapted._dew_lora_bound) != adapter:
            raise ValueError(f"the record's adapter is not the one {adapted.__name__} was adapted with")
        targets, layouts = adapter.bound()
        # The checkpoint's layers as its model's own tree holds them, read off its shapes (`layer_shapes`):
        # each target's kernel and factors at its layer's path, wherever the store keeps them.
        whole = layer_shapes(unadapted(model), variables, banks=True)
        for name, layout in layouts.items():
            module = layout.paths[0][:-1]
            rank = targets[module].rank
            try:
                expected = _factors(name, layout, whole, rank).shapes(rank)
            except (KeyError, ValueError) as error:
                raise ValueError(f"the recorded binding {name} does not fit the checkpoint: "
                                 f"{error}") from None
            node = _node(whole, module)
            found = tuple(tuple(np.shape(node[factor])) for factor in FACTORS)
            if found != expected:
                raise ValueError(f"the recorded binding {name} expects factors {expected}, and the "
                                 f"checkpoint holds {found}")
        return cls(model, variables)

    def scale(self, target: Target) -> float:
        return _scale(target, self.rslora)

    def merge(self, variables: Variables) -> Variables:
        """Return `variables` with every delta added into its kernel and the factors removed.

        `variables` is the adapted tree, whole or split as a trainer keeps it. The sum
        runs in at least fp32 at full precision and is stored in the kernel's dtype,
        as PEFT's `merge_and_unload` does. A frozen FP8 site's kernel is the one its
        codes decode to (`dew.quantization.decoded_frozen_fp8`), targeted or not, and
        the codes go, since a model under the record would multiply them in the merged
        kernel's place. The result is one `params` collection.
        """
        # The base model's own tree (`model_tree`), its every group split and every run on its layers, as an
        # export writes it: a merge writes the whole base anew.
        variables = decoded_frozen_fp8(thaw(model_tree(unadapted(self.model), variables,
                                                       planned_from=_bare(variables))))
        merged: dict = {}
        for path, target in self.targets.items():
            node = _node(variables, path)
            kernel = _merged(node["kernel"], node["lora_A"], node["lora_B"], self.scale(target))
            _insert(merged, (*path, "kernel"), kernel)
        dropped = {(*path, factor) for path in self.targets for factor in FACTORS}
        return select(overlay(variables, merged), lambda path: path not in dropped)

    def save(self, variables: Variables, path: str | FilePath) -> None:
        """Write the adapter's factors from `variables` under its own module names.

        The names are the ones this adapter bound, so a run saves what it trained from
        the tree it trained, split or whole. With a single unnamed component (a
        decoder source, or a model built from its class), it writes PEFT's directory.
        A pipeline source, whose weights are named under several components, gets the
        Diffusers file with each component's PEFT config in its header.
        """
        # Its factors by their layers' names, a banked store's rows and a stage-stacked one's read home as
        # they are written (the base's never), each factor sized by its layer's projection's shape
        # (`layer_shapes`).
        base = unadapted(self.model)
        shapes = layer_shapes(base, variables, banks=True)
        variables = thaw(stored_layers(base, variables, banks=True, lazily=True,
                                       planned_from=_bare(variables)))
        components = _components(self.layouts)
        names = {layout.paths[0][:-1]: name for name, layout in self.layouts.items()
                 if layout.paths[0][-1] == "kernel"}
        tensors: dict[str, np.ndarray] = {}
        named: dict[str, dict[str, Target]] = {}
        for module, target in self.targets.items():
            name = names.get(module)
            if name is None:
                raise ValueError(f"{'/'.join(module)} is not a projection this adapter bound")
            component, relative = _component(components, name)
            factors = _factors(name, self.layouts[name], shapes, target.rank)
            for factor in (factors.a, factors.b):
                tensors[factor.name] = factor.export(variables)
            named.setdefault(component, {})[relative] = target
        path = FilePath(path)
        path.mkdir(parents=True, exist_ok=True)
        if not components:
            (path / PEFT_CONFIG).write_text(json.dumps(_config(self, named[""], self.bases.get("")), indent=2)
                                            + "\n")
            write_file({PEFT_PREFIX + name: tensor for name, tensor in tensors.items()},
                       path / PEFT_WEIGHTS, {"format": "pt"})
            return
        metadata = {f"{component}.{field}": value
                    for component, targets in sorted(named.items())
                    for field, value in _config(self, targets, self.bases.get(component)).items()}
        write_file(tensors, path / DIFFUSERS_WEIGHTS,
                   {"format": "pt", DIFFUSERS_METADATA: json.dumps(metadata, indent=2, sort_keys=True)})


@dataclass(frozen=True, eq=False)
class AdapterSet:
    """Several adapters of one model, served over its one copy of the base weights by name: each row of a
    call runs under its own adapter, which the call names (`apply(..., adapters=rows)`, `rows` `[B]` int32
    holding each row's place in `names`, -1 for the base model alone), as vLLM and S-LoRA serve many
    adapters over one base and one cache, and a request names its adapter (`dew.inference.Server.submit`).

    Each target's factors stack along an adapter axis, before the factor's own axes, each adapter's rank
    zero-padded to the largest, which adds exact zeros, and its scale held apart (`_Bound.scales`); an
    adapter that leaves a target be holds zero factors and a zero scale there. `model` is the base adapted
    to every adapter's targets at once, and `variables` holds the base weights under `FROZEN` and the
    stacked factors under `params`. A set serves; train or save each adapter on its own (`Adapter`).
    """

    model: nn.Module
    variables: Variables

    @property
    def names(self) -> tuple[str, ...]:
        """The adapters, in the order a row's index names them (the call's `adapters`)."""
        return adapter_names(self.model)

    def index(self, name: str | None) -> int:
        """The place of the adapter `name` in `names`; -1, the base model alone, for None."""
        if name is None:
            return -1
        if name not in self.names:
            raise ValueError(f"this adapter set holds no adapter named {name!r}: it holds "
                             f"{', '.join(self.names)}")
        return self.names.index(name)

    @classmethod
    def load(cls, model: nn.Module, variables: Variables,
             adapters: str | FilePath | Mapping[str, str | FilePath], *,
             layouts: Mapping[str, WeightLayout] | None = None) -> AdapterSet:
        """The set of the adapters `adapters` names over `model` and its `variables` (`LoRA.load` each):
        a mapping from each adapter's name to its PEFT directory or Diffusers file, or a directory whose
        subdirectories each hold one PEFT adapter, named as they are."""
        if not isinstance(adapters, Mapping):
            root = FilePath(adapters)
            adapters = {held.name: held for held in sorted(root.iterdir()) if (held / PEFT_WEIGHTS).is_file()}
            if not adapters:
                raise FileNotFoundError(f"{root} holds no subdirectory with a PEFT adapter ({PEFT_WEIGHTS})")
        return cls.of({name: LoRA.load(model, variables, path, layouts=layouts)
                       for name, path in adapters.items()})

    @classmethod
    def of(cls, adapters: Mapping[str, Adapter]) -> AdapterSet:
        """The set of `adapters`, each bound over the same base model and weights, by name: the set runs
        every adapter's factors over the first's other variables (its base's weights, and what an adapter
        trains beside its factors, a cross-attention block), so an adapter whose other variables differ
        from the first's, which would run over another base than its own, is refused (ledger 4494)."""
        if not adapters:
            raise ValueError("an adapter set holds an adapter or more")
        names = tuple(adapters)
        first = adapters[names[0]]
        base = unadapted(first.model)
        if any(unadapted(adapter.model) != base for adapter in adapters.values()):
            raise ValueError("an adapter set's adapters are bound over one base model")
        kept = _beside_factors(first.variables)
        for name in names[1:]:
            held = _beside_factors(adapters[name].variables)
            if held.keys() != kept.keys() or not all(_same(held[path], kept[path]) for path in kept):
                raise ValueError(f"adapter {name!r} is bound over other weights than {names[0]!r}'s, and an "
                                 f"adapter set runs every adapter over one base's")
        # Each target's kernel's shape, the base read as its adapters hold it, the one store they share.
        weights = layer_shapes(base, unboxed(thaw(first.variables)))
        factors = {name: leaves_by_path(adapter.variables["params"]) for name, adapter in adapters.items()}
        paths = sorted({path for adapter in adapters.values() for path in adapter.targets})
        stacked, scales, targets = {}, {}, {}
        for path in paths:
            held = {name: adapter.targets[path] for name, adapter in adapters.items()
                    if path in adapter.targets}
            rank = max(target.rank for target in held.values())
            some = factors[next(iter(held))]
            a, b = some[(*path[1:], "lora_A")], some[(*path[1:], "lora_B")]
            # The axes before a factor's own: a scanned run's layers.
            lead = a.ndim + b.ndim - 2 - len(_kernel_shape(weights, path))
            for factor, axis, shape in (("lora_A", a.ndim - 1, a.shape), ("lora_B", lead, b.shape)):
                leaves = [_rank_padded(factors[name].get((*path[1:], factor)) if name in held else None,
                                       axis, shape, rank) for name in names]
                stacked[(*path[1:], factor)] = jnp.stack(leaves, axis=lead)
            scales[path] = tuple(_scale(held[name], adapters[name].rslora) if name in held else 0.0
                                 for name in names)
            targets[path] = Target(rank, float(rank))
        # What the first adapter's tree trains besides its factors (a cross-attention block) stays.
        trained = {**traverse_util.flatten_dict(first.variables["params"]), **stacked}
        layouts = {name: layout for adapter in adapters.values() for name, layout in adapter.layouts.items()}
        model = _adapted(base, _Bound(targets, layouts=layouts, names=names, scales=scales))
        return cls(model, {**first.variables, "params": traverse_util.unflatten_dict(trained)})


def _beside_factors(variables: Variables) -> Mapping[tuple[str, ...], object]:
    """Every leaf of `variables` but an adapter's low-rank factors (`FACTORS`), by its collection and path,
    a trainer's split of them whole again (`thaw`), so adapters over one base split apart compare alike."""
    return {(collection, *path): leaf for collection, tree in thaw(variables).items()
            for path, leaf in leaves_by_path(tree).items() if path[-1] not in FACTORS}


def _same(leaf, other) -> bool:
    """Whether two variables' leaves are one: the same node, or nodes of one structure (a quantized kernel's
    values and scales) whose arrays are of one shape, dtype and values."""
    if leaf is other:
        return True
    (ours, structure), (theirs, held) = jax.tree.flatten(leaf), jax.tree.flatten(other)
    return structure == held and all(
        np.shape(a) == np.shape(b) and jnp.result_type(a) == jnp.result_type(b)
        and bool(jnp.array_equal(a, b)) for a, b in zip(ours, theirs, strict=True))


def _rank_padded(leaf: jax.Array | None, axis: int, shape: tuple[int, ...], rank: int) -> jax.Array:
    """A factor of an adapter set's adapter (`AdapterSet.of`), its rank `axis` zero-padded to `rank`; zeros
    of a factor shaped as `shape` at that rank where the adapter leaves the target be."""
    if leaf is None:
        return jnp.zeros((*shape[:axis], rank, *shape[axis + 1:]), FACTOR_DTYPE)
    widths = [(0, 0)] * leaf.ndim
    widths[axis] = (0, rank - leaf.shape[axis])
    return jnp.pad(leaf, widths)


def adapter_names(model: nn.Module) -> tuple[str, ...]:
    """The adapters an adapter set's model serves by name (`AdapterSet.names`); none for any other model."""
    adapted = type(model)
    return adapted._dew_lora_bound.names if isinstance(adapted, Adapted) else ()


def _refuse_unadaptable(model: nn.Module) -> None:
    """Refuse a model already adapted, and an NNX model behind Flax's bridge,
    whose `nnx.Linear` makes no `Dense` call the branch could join: its
    factors would train while its forward never read them."""
    if isinstance(type(model), Adapted):
        raise ValueError("The model is already adapted")
    if isinstance(model, bridge.ToLinen):
        raise TypeError(f"{model.nnx_class.__name__} is an NNX model behind flax.nnx.bridge.ToLinen; an "
                        "adapter joins flax.linen.Dense calls, and its nnx.Linear layers make none. Adapt "
                        "it in NNX before the bridge: flax.nnx.LoRALinear in place of nnx.Linear, or "
                        "flax.nnx.LoRA beside it")


def _scale(target: Target, rslora: bool) -> float:
    return target.alpha / (math.sqrt(target.rank) if rslora else target.rank)


def _merged(kernel, a, b, scale: float) -> jax.Array | Deferred:
    """`_updated`, or over leaves an export reads as it writes them (a bank's rows, `stored_layers`) the
    merge it builds as it writes it (`Deferred`)."""
    if not any(deferred(leaf) for leaf in (kernel, a, b)):
        return _updated(kernel, a, b, scale)

    def built() -> jax.Array:
        read = [jnp.asarray(np.asarray(leaf)) for leaf in (kernel, a, b)]
        return _updated(read[0], read[1], read[2], scale)

    return Deferred(kernel.shape, kernel.dtype, built)


def _updated(kernel: jax.Array, a: jax.Array, b: jax.Array, scale: float) -> jax.Array:
    """`kernel` plus `scale` times the factors' product, summed in at least fp32 at the run's precision
    for one (`exact_float32`) and stored in the kernel's dtype, as PEFT's `merge_and_unload` does."""
    dtype = at_least_fp32(kernel.dtype)
    delta = accumulated(functools.partial(jnp.tensordot, axes=1, precision=exact_float32(None)),
                        a.astype(dtype), b.astype(dtype))
    return (kernel.astype(dtype) + scale * delta).astype(kernel.dtype)


def _targets_under(targets: Mapping[Path, Target], path: Path) -> bool:
    """Whether a target lies at or under the module `path`, a scanned run standing for each layer it
    runs (`_target_at`)."""
    paths = [path]
    for depth, name in enumerate(path):
        layers = group_layers(name)
        if layers is not None and len(layers) > 1:
            paths = [(*held[:depth], f"layers_{index}", *held[depth + 1:])
                     for held in paths for index in layers]
    return any(target[:len(held)] == held for target in targets for held in paths)


def _target_at[T](targets: Mapping[Path, T], path: Path) -> T | None:
    """Return the target a module path names, seen through the stack that runs
    it: a scanned run's module `layers_3_7` stands for layers 3 through 7,
    whose targets agree, since a decoder runs layers adapted otherwise as runs
    of their own (`CausalTransformer.scanned_like`)."""
    if path in targets:
        return targets[path]
    for depth, name in enumerate(path):
        layers = group_layers(name)
        if layers is None or len(layers) == 1:
            continue
        found = {targets.get((*path[:depth], f"layers_{index}", *path[depth + 1:])) for index in layers}
        if found == {None}:
            return None
        assert len(found) == 1, f"{'/'.join(path)} runs layers adapted otherwise as one scanned run"
        return found.pop()
    return None


def _stored_target[T](targets: Mapping[Path, T], root: Path, path: Path) -> T | None:
    """The target of the module at `path` below `root`, a pipeline stage's layer standing for each
    stored layer it runs (`stored_paths`), whose targets must agree, since the stages run one program
    over one stacked factor pair."""
    found = {_target_at(targets, root + held) for held in stored_paths(path)}
    if len(found) > 1:
        raise ValueError(f"{'/'.join(path)} runs the layers of every pipeline stage, whose adapter targets "
                         f"differ; a pipeline stacks one factor pair over all of them")
    return found.pop()


@dataclass(frozen=True)
class _Bound:
    """An adapter's settings, held once by the model it adapts (its branch, `_Branch`) and read by its
    `Adapter`, `merge`, `save` and the model's record: `targets` the adapted modules' paths with their
    rank and alpha, `rslora`, `dropout`, `layouts` the bindings by the name a file stores each module
    under, and `bases` the published model each component was bound to (`""` for a decoder's or a
    registry-built model's one unnamed component), which `save` names in that component's PEFT config;
    a component bound to a local directory or a model built from its class has none."""

    targets: Mapping[Path, Target]
    rslora: bool = False
    dropout: float = 0.0
    layouts: Mapping[str, WeightLayout] = dataclasses.field(default_factory=dict)
    bases: Mapping[str, AdapterBase] = dataclasses.field(default_factory=dict)
    names: tuple[str, ...] = ()
    """An adapter set's adapters (`AdapterSet`), whose factors each target stacks; none for one adapter."""
    scales: Mapping[Path, tuple[float, ...]] = dataclasses.field(default_factory=dict)
    """A set's scale of each target, adapter by adapter, zero where an adapter leaves the target be."""


@dataclass(frozen=True)
class _Branch:
    """The interceptor an adapted model runs under: the adapter branch `bound` describes on every
    target module's `__call__`."""

    bound: _Bound
    root: Path = ("params",)
    rows: jax.Array | None = dataclasses.field(default=None, compare=False)
    """Each row's adapter of a call to an adapter set's model (`AdapterSet`), as the call names them (its
    `adapters`), for the adapted projections the call reaches: the interceptor its `apply` runs the call
    under holds them, the call's own, traced where it is traced (no context variable, whose traced value no
    kernel's price could state). None names none."""

    @property
    def targets(self) -> Mapping[Path, Target]:
        return self.bound.targets

    @property
    def rslora(self) -> bool:
        return self.bound.rslora

    @property
    def dropout(self) -> float:
        return self.bound.dropout

    def __call__(self, next_fun, args, kwargs, context):
        module = context.module
        root = self.root
        if context.method_name == "scanned_like":
            # A layer runs as its stack says, and apart from layers whose factors or scales differ from its
            # own (`CausalTransformer.scanned_like`): a scanned run stacks one factor pair over its layers.
            index = args[0] if args else kwargs["index"]
            layer = (*root, *module.path, f"layers_{index}")
            own = tuple(sorted((path[len(layer):], target, self.bound.scales.get(path))
                               for path, target in self.targets.items() if path[:len(layer)] == layer))
            return next_fun(*args, **kwargs), own
        if context.method_name == "nonlinear_input":
            # A layer asks whether its submodule is linear in its input on
            # this call (`MultiHeadLatentAttention.nonlinear_input`): the
            # branch's dropout draws on it, on a target at or under it under
            # a dropout stream.
            name = args[0] if args else kwargs["name"]
            return next_fun(*args, **kwargs) or bool(
                self.dropout and module.has_rng("dropout")
                and any(_targets_under(self.targets, root + path)
                        for path in stored_paths((*module.path, name))))
        if context.method_name == "applied_kernel":
            # A model asks for the kernel its submodule multiplies by
            # (`CausalTransformer.applied_kernel`): a target's carries the
            # branch's update, as `LoRA.merge` sums it.
            name = args[0] if args else kwargs["name"]
            kernel = next_fun(*args, **kwargs)
            target = _stored_target(self.targets, root, (*module.path, name))
            if target is None:
                return kernel
            if self.bound.names:
                raise ValueError(f"{'/'.join((*root, *module.path, name))} multiplies by a kernel merged "
                                 "with its adapter's update, one kernel for every row; an adapter set adds "
                                 "each row's own, so serve this model one adapter at a time")
            child = getattr(module, name)
            a, b = (meta.unbox(child.get_variable("params", factor)) for factor in LOW_RANK_FACTORS)
            return _updated(kernel, a, b, _scale(target, self.rslora))
        target = (_stored_target(self.targets, root, module.path)
                  if context.method_name in ("__call__", "_linear") else None)
        if target is None:
            return next_fun(*args, **kwargs)
        if not _linear_site(context, "/".join(root + module.path)):
            return next_fun(*args, **kwargs)
        x = args[0] if args else kwargs["inputs"]
        fused = self._fused(module, x, target)
        if fused is not None:
            return fused
        output = next_fun(*args, **kwargs)
        axes, batch_dims = _contractions(module, x.ndim)
        if batch_dims:
            raise TypeError(f"{'/'.join(root + module.path)} contracts with batch dims")
        if module.has_variable("params", "lora_A"):
            # A frozen FP8 site holds no kernel past init (`_fp8_packed`); its factors hold their shapes.
            a, b = (meta.unbox(module.get_variable("params", factor)) for factor in LOW_RANK_FACTORS)
        else:
            # Each factor declares its kernel's axes on its side of the rank, as its kernel's box names
            # them (`nn.get_partition_spec`, empty for a kernel that names none).
            kernel = module.get_variable("params", "kernel")
            names, shape = tuple(nn.get_partition_spec(kernel)), meta.unbox(kernel).shape
            a, b = (module.param(factor, declared(init, factor_axes(names, factor, len(side))), side,
                                 FACTOR_DTYPE)
                    for factor, init, side in zip(LOW_RANK_FACTORS, (INIT_A, INIT_B),
                                                  factor_shapes(shape, len(axes), target.rank), strict=True))
        # The branch drops out its input when the forward carries the
        # dropout stream, which is how a training forward is marked; an
        # evaluation forward carries none.
        if self.bound.names:
            rows, scale = self._selected(module, x)
            # A row of the base model alone computes with any adapter's factors and keeps the base's output.
            own = jnp.maximum(rows, 0)
            per_row = (-1, *(1,) * (output.ndim - 1))
            adapted = output + _low_rank(module, x, a[own], b[own], scale[own].reshape(per_row), axes,
                                         rowwise=True)
            return jnp.where((rows >= 0).reshape(per_row), adapted, output)
        if self.dropout and module.has_rng("dropout"):
            x = Dropout(self.dropout, deterministic=False)(x)
        return output + _low_rank(module, x, a, b, _scale(target, self.rslora), axes, rowwise=False)


    def _fused(self, module: nn.Module, x: jax.Array, target: Target) -> jax.Array | None:
        """The site's adapted output as one template product (`low_rank.low_rank`, row 1304) where its
        selector takes it (`low_rank.LOW_RANK`: wherever the run's recipe takes none of it) and the site is a
        plain dense layer it takes: initialized, its kernel a matrix, a product of its own (no quantizing
        product class), no adapter set's rows, no dropout drawn on the branch; its operands promoted as the
        layer promotes them, its bias added after. None everywhere else, where the base product and the
        update run apart."""
        if (self.bound.names or not _plain_dense(module) or module.is_initializing()
                or not module.has_variable("params", "kernel")):
            return None
        if self.dropout and module.has_rng("dropout"):
            return None
        kernel = meta.unbox(module.get_variable("params", "kernel"))
        # A plain Dense contracts `x`'s last axis, with no batch axes.
        if (kernel.ndim != 2
                or not all(module.has_variable("params", factor) for factor in LOW_RANK_FACTORS)
                or module.dot_general_cls is not None
                or module.dot_general not in (None, float32_dot_general)
                or module.promote_dtype is not promote_dtype):
            return None
        a, b = (meta.unbox(module.get_variable("params", factor)) for factor in LOW_RANK_FACTORS)
        bias = meta.unbox(module.get_variable("params", "bias")) if module.use_bias else None
        # The dtype the layer promotes its operands and bias to, and the adapter its factors (`_low_rank`).
        dtype = jnp.dtype(canonicalize_dtype(x, kernel, a, b, bias, dtype=module.dtype))
        case = low_rank.LowRankCase(recipe_takes(*kernel.shape), dtype, launched_whole(x, kernel, a, b, bias))
        if selection.select(low_rank.LOW_RANK, case).kernel != "fused":
            return None
        x, kernel, a, b, bias = promote_dtype(x, kernel, a, b, bias, dtype=module.dtype)
        rows = x.reshape(-1, x.shape[-1])
        out = low_rank.low_rank(rows, kernel, a, b, _scale(target, self.rslora), out_dtype=x.dtype,
                            precision=module.precision)
        out = out.reshape(*x.shape[:-1], kernel.shape[1])
        # The bias added as the layer adds it (`dense._biased`).
        return out if bias is None else biased(out, bias)

    def _selected(self, module: nn.Module, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """An adapter set's rows at `module` (`AdapterSet`), as the call names them (`rows`), and the
        target's scale, adapter by adapter: each row of `x` runs its own adapter's factors."""
        where = "/".join((*self.root, *module.path))
        rows = self.rows
        if rows is None:
            raise ValueError(f"{where} adds each row's adapter of a set, and this call names none: name each "
                             "row's adapter as its `adapters` (`apply(..., adapters=rows)`)")
        if x.shape[0] != rows.shape[0]:
            raise ValueError(f"{where} receives {x.shape[0]} rows, not the {rows.shape[0]} the call's "
                             "adapters name, so its rows' adapters are unknown")
        return rows, jnp.asarray(_stored_target(self.bound.scales, self.root, module.path), jnp.float32)


def _low_rank(module: nn.Module, x: jax.Array, a: jax.Array, b: jax.Array, scale: float | jax.Array,
              axes: tuple[int, ...], *, rowwise: bool) -> jax.Array:
    """The adapter's update at `module`: `x` through the factors `a` and `b`, contracted over `axes`, in
    at least float32 at the module's precision, times `scale`. `rowwise` factors carry each row of `x`'s
    own on a leading axis (an adapter set's, `[B, *in, r]` and `[B, r, *out]`), and `scale` each row's."""
    batch = ((0,), (0,)) if rowwise else ((), ())
    x, a, b = promote_dtype(x, a, b, dtype=module.dtype)
    hidden = float32_dot_general(x, a, ((axes, tuple(range(int(rowwise), len(axes) + int(rowwise)))), batch),
                                 precision=module.precision)
    delta = float32_dot_general(hidden, b, (((hidden.ndim - 1,), (int(rowwise),)), batch),
                                precision=module.precision)
    return jnp.asarray(scale, delta.dtype) * delta


def _refusing_counts(model: nn.Module, base: type[nn.Module], *protocols) -> type[nn.Module]:
    """Inherited geometry describes the native forward, not the added factors."""
    def missing(self, *args, **kwargs) -> float:
        raise MissingFlopsCount(f"{type(model).__name__} needs declared adapter matrix usage "
                                "and parameter work for this geometry")

    methods = {name: nn.nowrap(missing) for protocol in protocols for name in vars(protocol)
               if name.endswith('_flops') and hasattr(model, name)}
    return type('UncountedAdapter', (base,), methods)


def _logits_adapter(base: type[nn.Module]) -> type[nn.Module]:
    """Extend a counted adapter with vocabulary-head and prediction-depth FLOP counts."""

    class LogitsAdapter(base):
        @nn.nowrap
        def _prediction(self, lengths, prediction_lengths):
            """The unadapted model's prediction counts, `(forward, parameter)`, and the adapter's forward
            over the prediction matrices' usage, which each prediction count adds."""
            original = unadapted(self)
            if not isinstance(original, CountedPredictionParameters):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared prediction matrix work")
            usage = partial(original.prediction_matrix_usage, prediction_lengths=prediction_lengths)
            return (original.prediction_flops(lengths, prediction_lengths=prediction_lengths),
                    original.prediction_parameter_flops(lengths, prediction_lengths=prediction_lengths),
                    self._adapter_forward(lengths, usage=usage))

        @nn.nowrap
        def prediction_flops(self, lengths, *, prediction_lengths=None) -> float:
            forward, _, adapter = self._prediction(lengths, prediction_lengths)
            return forward + adapter

        @nn.nowrap
        def prediction_parameter_flops(self, lengths, *, prediction_lengths=None) -> float:
            _, learned, adapter = self._prediction(lengths, prediction_lengths)
            return learned + adapter

        @nn.nowrap
        def prediction_training_flops(self, lengths, *, prediction_lengths=None) -> float:
            return frozen_training_flops(*self._prediction(lengths, prediction_lengths))

        @nn.nowrap
        def logits_flops(self, lengths) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            return original.logits_flops(lengths) + self._adapter_forward(lengths, logits=True)

        @nn.nowrap
        def logits_training_flops(self, lengths) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            # The vocabulary head is frozen whole: all its forward work takes no weight gradient.
            head = original.logits_flops(lengths)
            return frozen_training_flops(head, head, self._adapter_forward(lengths, logits=True))

        @nn.nowrap
        def selected_logits_flops(self, lengths, columns) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            if self._adapter_forward(lengths, logits=True) > 0 or not isinstance(
                    original, CountedSelectedLogits):
                # Adapted or full-only head matrices lack an `OutputTable`, so scoring calls full logits.
                return self.logits_flops(lengths)
            return original.selected_logits_flops(lengths, columns)

        @nn.nowrap
        def admits_output_table(self, variables=None) -> bool:
            original = unadapted(self)
            if self._adapter_forward(np.ones((1,), np.int64), logits=True) > 0 or not isinstance(
                    original, CountedSelectedLogits):
                return False
            return original.admits_output_table(variables)

        @nn.nowrap
        def selected_logits_training_flops(self, lengths, columns) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedLogits):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared vocabulary-head work")
            if self._adapter_forward(lengths, logits=True) > 0 or not isinstance(
                    original, CountedSelectedLogits):
                return self.logits_training_flops(lengths)
            head = original.selected_logits_flops(lengths, columns)
            return frozen_training_flops(head, head)

    return LogitsAdapter


def _counted_adapter(model: nn.Module, branch: _Branch) -> type[nn.Module]:
    """An adapter adds analytical work only to capabilities its wrapped model declares."""
    base = _refusing_counts(model, type(model), CountedImages, CountedMultimodal, CountedSequences,
                            CountedSpatial, CountedConditionedSpatial, CountedVideo)
    bindings = {layout.paths[0][:-1]: layout for layout in branch.bound.layouts.values()
                if len(layout.paths) == 1}

    class CountedAdapter(base):
        @nn.nowrap
        def _adapter_forward(self, lengths, *, logits: bool = False,
                              usage: Callable[[Path, np.ndarray], np.ndarray] | None = None) -> float:
            original = unadapted(self)
            if not isinstance(original, CountedMatrixUsage):
                raise MissingFlopsCount(f"{type(original).__name__} has no declared adapter matrix usage")
            total = 0.0
            for path, target in branch.targets.items():
                layout = bindings.get(path)
                if layout is None or len(layout.shape) != 2:
                    raise MissingFlopsCount(f"adapter {'/'.join(path)} needs bound two-axis matrix geometry")
                shape = layout.shape
                if layout.transpose is not None:
                    if len(layout.transpose) != 2:
                        raise MissingFlopsCount(f"adapter {'/'.join(path)} has nonmatrix native axes")
                    shape = tuple(shape[layout.transpose.index(axis)] for axis in range(2))
                positions = (original.matrix_usage(path, lengths, logits=logits) if usage is None
                             else usage(path, lengths))
                total += projection_flops(positions, shape[0] + shape[1], target.rank)
            return total

        @nn.nowrap
        def model_flops(self, lengths) -> float:
            """Actual forward work, including factors, distinct from training work."""
            return counted_flops(unadapted(self), lengths) + self._adapter_forward(lengths)

        @nn.nowrap
        def parameter_flops(self, lengths) -> float:
            return parameter_flops(unadapted(self), lengths) + self._adapter_forward(lengths)

        @nn.nowrap
        def training_flops(self, lengths) -> float:
            """Frozen base maps get 4N, factors 6N; state/attention retain 3*forward.

            Frozen matrices are charged 4N throughout, including the first
            layer's input projections, whose input gradient a frozen
            embedding never needs.
            """
            original = unadapted(self)
            forward = counted_flops(original, lengths)
            learned = parameter_flops(original, lengths)
            return frozen_training_flops(forward, learned, self._adapter_forward(lengths))

    if isinstance(model, CountedLogits):
        return _logits_adapter(CountedAdapter)
    if isinstance(model, Counted):
        return CountedAdapter
    return _refusing_counts(model, base, CountedParameters, CountedTraining, CountedLogitsTraining,
                            CountedSelectedLogitsTraining, CountedPredictions, CountedPredictionParameters,
                            CountedPredictionTraining)


def _fp8_packed(model: nn.Module, variables: Variables) -> dict:
    """`variables` with the frozen FP8 kernels of the record `model` computes
    under packed from its `FROZEN` base (`InputQuantization.packed`), the
    only kernels an adapter never trains, in place of those kernels: the
    product never reads them (`frozen_fp8_dense`), and a merge decodes them
    (`frozen_fp8_kernel`)."""
    records = [layer._dew_wrapper() for layer in wrapper_layers(type(model))[1]]
    record = next((wrapper for wrapper in records if isinstance(wrapper, InputQuantization)), None)
    if record is None or not record.frozen_fp8:
        return dict(variables)
    packed = record.packed(variables[FROZEN])
    sites = {tuple(site.split("/")) for site in record.frozen_fp8}
    frozen = select(variables[FROZEN], lambda path: not (path[-1] == "kernel" and path[:-1] in sites))
    return {**variables, FROZEN: frozen, QUANTIZATION: overlay(variables.get(QUANTIZATION, {}), packed)}


_PLANNING: contextvars.ContextVar[frozenset[_View]] = contextvars.ContextVar("lora_planning",
                                                                          default=frozenset())
"""The views whose plan the calling context is making (`_View.plan`): each thread and task its own, so a
view's discovery of its adapted stack's runs, which calls the adapted model again, reads the store as it is
there and nowhere else."""


@dataclasses.dataclass(frozen=True)
class _Plan:
    """How an adapted call reads its store (`_View`): the runs it cuts onto their layers (`cuts`) and the
    packed groups it splits (`splits`), each at its place in the store."""
    cuts: tuple[RunCut, ...]
    splits: tuple[ProjectionGroup, ...]


class _View:
    """How an adapter's model reads the store it holds as its caller holds it (a loaded task's: its groups
    packed, its runs stacked by stage where its decoder scans) in each call: each run the adapted stack
    runs apart from the store's (a layer adapted otherwise than the rest of its run, `scanned_like`) cut
    onto its layers (`layer_names.cut_runs`), and each packed group a target names a member of split into
    its members where the store holds it (`projections.targeted_groups`), both as slices of the store the
    call holds while it runs and keeps none of after, every other run and group read as the model reads its
    own store. The plan is read off the store's shapes once a layout (`_Plan`), and the slices taken by one
    program (`owned_program`), inlined into a traced call's, of its own outside one, or where they lie
    where the host holds leaves of the store."""

    def __init__(self, model: nn.Module, branch: _Branch, targeted: frozenset[Path]) -> None:
        self.model, self.branch, self.targeted = model, branch, targeted
        # Complete plans alone, each immutable, appended once made: a call that finds none makes its own.
        self.plans: dict[Hashable, list[tuple[nn.Module, _Plan]]] = {}
        self.program = owned_program(self._read, static_argnames=("plan",))

    def __call__(self, adapted: nn.Module, variables: Variables) -> Variables:
        if self in _PLANNING.get():
            # The adapted stack read off the store's own layout while this call makes its plan (`_cuts`),
            # this call's context's alone: a call another thread makes reads its own plan.
            return variables
        plan = self.plan(adapted, variables)
        if not (plan.cuts or plan.splits):
            return variables
        leaves = jax.tree.leaves(variables)
        if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in leaves):
            return jax.eval_shape(functools.partial(self._read, plan=plan), variables)
        if not all(isinstance(leaf, jax.Array) for leaf in leaves):
            # A store some of whose leaves the host holds (`dew.inference.banks`) is read where they lie.
            return self._read(variables, plan)
        return self.program(variables, plan=plan)

    def _read(self, variables: Variables, plan: _Plan) -> Variables:
        return split_held_groups(cut_runs(variables, plan.cuts), plan.splits)

    def plan(self, adapted: nn.Module, variables: Variables) -> _Plan:
        """The plan of `adapted`'s call over a store of `variables`' layout, read once a layout and model."""
        shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), variables)
        layout = (jax.tree.structure(shapes),
                  tuple((leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(shapes)))
        held = self.plans.setdefault(layout, [])
        known = next((plan for model, plan in tuple(held) if model == adapted), None)
        if known is None:
            with scoped(_PLANNING, _PLANNING.get() | {self}):
                cuts = self._cuts(adapted, shapes)
            cut = jax.eval_shape(functools.partial(cut_runs, cuts=cuts), shapes)
            known = _Plan(cuts, targeted_groups(self.model, shapes, self.targeted, held_in=cut,
                                                planned_from=_bare(shapes)))
            held.append((adapted, known))
        return known

    def _cuts(self, adapted: nn.Module, shapes: Variables) -> tuple[RunCut, ...]:
        """The runs a store stacked by stage holds that `adapted`'s stack runs otherwise than the base's
        (a run of the base's whose layers it does not stack as one, `StackView.staged_layers`), each read
        onto its layers at their rows (`StackView.run_at`)."""
        if not (isinstance(self.model, StagedStacks) and stacked_by_stage(shapes)):
            return ()
        stages = stage_count(dict(shapes).get("params", {}))
        bases = self.model.stage_sites(_bare(shapes), stages)
        # The adapted model's runs, its own `apply` running it under its interceptor (`_view_of`).
        runs = {(site.root, site.namespace): site.view for site in adapted.stage_sites(shapes, stages)}
        cuts = []
        for site in bases:
            node = shapes
            for key in (*site.root, "params", *site.namespace):
                node = node.get(key, {})
            ours = runs.get((site.root, site.namespace))
            for keys in _stage_keys(site.view, node.get("stages", {})):
                staged = site.view.staged_layers(keys)
                theirs = None if ours is None else ours.staged_layers(keys)
                if staged is None or (theirs is not None and list(theirs[0]) == list(staged[0])):
                    continue
                rows = [(layer, site.view.run_at(node, layer)) for layer in staged[0]]
                cuts.append(RunCut(site.root, site.namespace, keys,
                                   tuple((layer, at[1]) for layer, at in rows if at is not None)))
        return tuple(cuts)


def _stage_keys(view, staged: Mapping) -> list[tuple[str, ...]]:
    """The keys below `stages` of each run `view` reads from `staged`: a run's name, or a periodic run's
    name and position (`StackView.staged_layers`)."""
    keys = []
    for name, node in staged.items():
        if view.staged_layers((name,)) is not None:
            keys.append((name,))
        else:
            keys += [(name, position) for position in node
                     if view.staged_layers((name, position)) is not None]
    return keys


def _adapted(model: nn.Module, bound: _Bound) -> nn.Module:
    """Return `model` computing the adapter branch `bound` describes in every target module.

    The result is an instance of a subclass of `model`'s class with the
    same fields and methods, so it builds, checks and generates as the model
    does. Its count adds the branch only where the model supplies geometry.
    `apply` folds `FROZEN` back into `params` and runs under the interceptor;
    `init` (Flax's dispatches through `init_with_output`) runs under it and
    splits what it draws, the factors under `params` and the rest under
    `FROZEN`. The class's record (`AdapterRecord`) is `bound`'s, written when a run asks for it.
    """
    base = type(model)
    if isinstance(base, Adapted):
        raise ValueError("The model is already adapted")
    branch = _Branch(bound)
    factors = {(*path, factor) for path in bound.targets for factor in FACTORS}
    view = _View(model, branch, frozenset(bound.targets))
    adapted_base = _counted_adapter(model, branch)

    class Wrapped(adapted_base):
        # Staticmethods, or Flax would wrap the callables as module methods.
        _dew_lora_interceptor: ClassVar[Interceptor] = staticmethod(branch)
        _dew_lora_bound: ClassVar[_Bound] = bound
        _dew_wrapped: ClassVar[type[nn.Module]] = base
        # Its identity, which its name and module do not state: what made it (`dew._stated`'s "made class"),
        # of the model each method reads and the adapter's settings.
        _dew_made: ClassVar[tuple[Callable, tuple]] = (_adapted, (model, bound))

        @staticmethod
        def _dew_wrapper() -> AdapterRecord:
            return _record(bound)

        @staticmethod
        def _dew_layer_tree(variables: Variables) -> Variables:
            # The base's own tree, a layer at a time with every group apart (`Adapted._dew_layer_tree`).
            return model_tree(model, thaw(variables), planned_from=_bare(variables))

        def apply(self, variables, *args, adapters: jax.Array | None = None, **kwargs):
            # An adapter set's call names each row's adapter (`AdapterSet`), which its projections read from
            # the branch intercepting them (`_Branch.rows`); the store as the call reads it (`_View`),
            # planned before the branch intercepts the model.
            read = view(self, thaw(variables))
            rowed = branch if adapters is None else dataclasses.replace(branch, rows=adapters)
            with INTERCEPTED(new_value=True), nn.intercept_methods(rowed), adapter_dropping(bound.dropout):
                return super().apply(read, *args, **kwargs)

        def init_with_output(self, *args, **kwargs):
            with INTERCEPTED(new_value=True), nn.intercept_methods(branch), adapter_dropping(bound.dropout):
                output, variables = super().init_with_output(*args, **kwargs)
            return output, _fp8_packed(model, dict(freeze(variables, lambda path: path in factors)))

    Wrapped.__name__ = Wrapped.__qualname__ = base.__name__
    return rebuilt(Wrapped, model)


@dataclass(frozen=True)
class AdapterBinding:
    """Where a file writes one target's weight: the name, the stored shape and
    the transpose from the native kernel."""

    name: str
    shape: tuple[int, ...]
    transpose: tuple[int, ...] | None


@dataclass(frozen=True)
class AdapterRecord:
    """A bound adapter as a model's wrapper chain records it
    (`ModelConfig.wrappers`): each target's rank and alpha by its native
    module path, as `Target` holds them, and each target's binding, so the
    run's adapter, mixed ranks and all, saves with no source at hand. The
    checkpoint stores the factors."""

    targets: Mapping[str, Target]
    rslora: bool
    dropout: float
    layouts: Mapping[str, AdapterBinding]
    bases: Mapping[str, AdapterBase] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        for module, target in self.targets.items():
            _rank(f"the adapter record's {module}", target.rank)
            finite(target.alpha, f"the adapter record's {module}: alpha")
        _dropout("the adapter record", self.dropout)
        if not self.targets or any(not name or name in ('.', '..')
                                   for module in self.targets for name in module.split('/')):
            raise ValueError("adapter targets must be keyed by native module names, at least one")
        if not set(self.layouts) <= set(self.targets):
            raise ValueError("adapter layouts must be keyed by the adapter's own modules")

    def keeps_products_linear(self, train: bool) -> bool:
        """Where its branch drops nothing: outside training, or with no dropout
        (`dew.registry.Wrapper.keeps_products_linear`); the branch's own product is linear."""
        return not (train and self.dropout > 0)

    def apply(self, model: nn.Module) -> nn.Module:
        """`model` adapted as this record says, which is how a recorded run's
        model is rebuilt (`ModelConfig.build`); the checkpoint supplies the factors."""
        targets, layouts = self.bound()
        return _adapted(model, _Bound(targets, self.rslora, self.dropout, layouts, dict(self.bases)))

    def bound(self) -> tuple[dict[Path, Target], dict[str, WeightLayout]]:
        """The targets by native path and the bindings by the name a file writes them under."""
        targets = {tuple(module.split('/')): target for module, target in self.targets.items()}
        layouts = {binding.name.removesuffix('.weight').replace('/', '.'): WeightLayout(
                       binding.name, ((*module.split('/'), 'kernel'),), binding.shape, binding.transpose)
                   for module, binding in self.layouts.items()}
        return targets, layouts


def recorded_adapter(wrappers: Sequence[Wrapper]) -> AdapterRecord | None:
    """The LoRA bound among a model record's `wrappers` (`ModelConfig.wrappers`), or None."""
    return next((wrapper for wrapper in wrappers if isinstance(wrapper, AdapterRecord)), None)


def installed_adapter(model: nn.Module) -> AdapterRecord | None:
    """The LoRA bound among the wrappers `model`'s class was made in (`registry.wrapper_layers`), or None:
    read off the classes alone, never the model's fields, so a model holding one no record writes (a
    callable initializer) is read as any other."""
    return recorded_adapter([layer._dew_wrapper() for layer in wrapper_layers(type(model))[1]])


def _record(bound: _Bound) -> AdapterRecord:
    """The bound adapter as a model record holds it."""
    targets = bound.targets
    bindings = {layout.paths[0][:-1]: layout for layout in bound.layouts.values()}
    return AdapterRecord({'/'.join(path): targets[path] for path in sorted(targets)}, bound.rslora,
                         bound.dropout,
                         {'/'.join(path): AdapterBinding(bindings[path].name, bindings[path].shape,
                                                         bindings[path].transpose)
                          for path in sorted(targets) if path in bindings}, dict(bound.bases))


def _site_codes(variables: Variables, path: Path) -> Mapping | None:
    """A frozen FP8 site's packed leaves for the module at `path` (under
    `params`), or None where the module holds its own kernel."""
    leaves = variables.get(QUANTIZATION, {})
    for name in path[1:]:
        leaves = leaves.get(name, {})
    return leaves if FROZEN_FP8[0] in leaves else None


def _kernel_shape(variables: Variables, path: Path) -> tuple[int, ...]:
    """The shape of the kernel of the module at `path`, its own or a frozen FP8 site's as its codes
    decode (`decoded_frozen_fp8`), read without decoding them."""
    codes = _site_codes(variables, path)
    held: Mapping = variables
    for name in path:
        held = held.get(name, {})
    if codes is None and "kernel" not in held:
        raise ValueError(f"{'/'.join(map(str, path))}'s kernel is packed (a checkpoint's NVFP4 codes "
                         "served as they are, `packed_weights`), which an adapter does not wrap: load the "
                         "source without packed_weights to adapt it")
    if codes is None:
        return tuple(np.shape(held["kernel"]))
    # A frozen FP8 site's codes are [out, in], its kernel's transpose.
    return tuple(reversed(np.shape(codes[FROZEN_FP8[0]])))


def _node(tree: Mapping, path: Path) -> Mapping:
    node = tree
    for name in path:
        node = node[name]
    return node


def _insert(tree: dict, path: Path, value) -> None:
    for name in path[:-1]:
        tree = tree.setdefault(name, {})
    tree[path[-1]] = value



# --------------------------------------------------------------------------
# Source modules and their factor layouts
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Factors:
    """Holds the source-layout bindings of one target's factors.

    `a` stores `[r, in]` and `b` `[out, r]`, PEFT's `lora_A.weight` and
    `lora_B.weight`, as transposed views of the tree's `[in..., r]` and
    `[r, out...]` leaves, derived from how the kernel itself is stored.
    `contracted` is how many leading kernel axes are the input.
    """

    module: Path
    kernel_shape: tuple[int, ...]
    contracted: int
    a: WeightLayout
    b: WeightLayout

    def shapes(self, rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the tree's `lora_A` and `lora_B` shapes at `rank` (`factor_shapes`)."""
        return factor_shapes(self.kernel_shape, self.contracted, rank)


def factor_shapes(kernel_shape: Sequence[int], contracted: int,
                  rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """A kernel's `lora_A` and `lora_B` shapes at `rank`: its `contracted` leading (input) axes, then the
    rank; the rank, then its output axes."""
    return (*kernel_shape[:contracted], rank), (rank, *kernel_shape[contracted:])


def _insert_factors(leaves: dict, module: Path, a, b) -> None:
    """Write one target's two factor leaves into `leaves`, under `FACTORS`, stored as `FACTOR_DTYPE`."""
    for name, value in zip(FACTORS, (a, b), strict=True):
        _insert(leaves, (*module, name), jnp.asarray(value, FACTOR_DTYPE))


def _factors(name: str, layout: WeightLayout, variables: Variables, rank: int) -> _Factors:
    """Return the factor layouts of the kernel `layout` binds in `variables`."""
    if layout.paths[0][-1] != "kernel":
        raise ValueError(f"{name} is not a projection weight, so it takes no low-rank delta")
    if len(layout.paths) != 1 or layout.concatenate is not None or layout.expert_index is not None:
        raise ValueError(
            f"{name} is assembled from several leaves of the model, and a low-rank "
            "delta on the assembled tensor does not split into one per leaf")
    if len(layout.shape) != 2:
        raise ValueError(f"{name} stores {layout.shape}, not a [out, in] matrix")
    kernel_shape = _kernel_shape(variables, layout.paths[0][:-1])
    out, inner = layout.shape
    transpose = layout.transpose or tuple(range(len(kernel_shape)))
    stored = tuple(kernel_shape[axis] for axis in transpose)

    def splits(k: int) -> bool:
        # The stored axes before `k` the output's, the rest the input's, which lead the kernel. Each side
        # holds an axis: an empty side's product is 1 too, so a one-feature kernel (an exit gate's
        # [emb, 1]) would otherwise read as all input (row 15728).
        return (math.prod(stored[:k]) == out and math.prod(stored[k:]) == inner
                and sorted(transpose[k:]) == list(range(len(stored) - k))
                and sorted(transpose[:k]) == list(range(len(stored) - k, len(stored))))
    split = next((k for k in range(1, len(stored)) if splits(k)), None)
    if split is None:
        raise ValueError(
            f"{name} stores [out, in] {layout.shape} from a kernel of {kernel_shape} "
            f"transposed {transpose}, whose input axes do not lead the kernel")
    contracted = len(stored) - split
    module = layout.paths[0][:-1]
    prefix = name.removesuffix(".weight")
    a, b = FACTORS
    return _Factors(
        module, kernel_shape, contracted,
        WeightLayout(stored_name(prefix, a), ((*module, a),), (rank, inner),
                     (contracted, *transpose[split:])),
        WeightLayout(stored_name(prefix, b), ((*module, b),), (out, rank),
                     (*(1 + axis - contracted for axis in transpose[:split]), 0)))


def bound_layouts(model: nn.Module, variables: Variables,
                  layouts: Mapping[str, WeightLayout]) -> Mapping[str, WeightLayout]:
    """Return the projections an adapter can bind on `model`, by the name a file uses.

    A loaded source publishes `Pretrained.layouts`, the bindings its export
    runs backwards, and those names are the ones PEFT and Diffusers write.
    A model built from the registry has no published file, so its own module
    path under `params` is the name and its kernel in `variables` is the
    shape; that is the mapping this derives when none is given.

    A derived layout covers a two-axis kernel, which stores `[in, out]` and
    exports as PEFT's `[out, in]`. A kernel of more axes splits into
    contracted and feature axes that the module decides and the tree does
    not record, so it carries no derived name and a target that asks for it
    is refused as unbound.
    """
    if layouts:
        return layouts
    # A draw boxes the kernels its modules declare the axes of; their shapes are their values'.
    derived = {".".join(module): _kernel_layout(module, kernel)
               for module, kernel in _kernels(unboxed(variables).get("params", {}), ())
               if kernel.ndim == 2}
    if not derived:
        raise ValueError(
            f"this {type(model).__name__}'s variables hold no two-axis kernel to adapt; "
            f"pass the layouts of a loaded source, or train a model with Dense projections")
    return derived


def _bare(variables: Variables) -> Variables:
    """`variables` without an adapter's factors (`FACTORS`), each node that held nothing else gone with
    them: the store a model's own view of its runs reads (`layer_names.stored_layers`' `planned_from`),
    where a layer whose factors the store holds apart from its run would read as a run of its own."""
    def kept(node):
        if not isinstance(node, Mapping):
            return node
        held = {name: kept(child) for name, child in node.items() if name not in FACTORS}
        return {name: child for name, child in held.items() if not (isinstance(child, Mapping) and not child)}
    return kept(thaw(variables))


def layer_shapes(model: nn.Module, variables: Variables, *, banks: bool = False) -> Variables:
    """The shapes of `variables` as the model's own tree holds them (`model_tree`), each layer's weights
    under its own name and each packed group's members apart, read without building it: what an adapter
    binds its projections by and sizes its factors from over a store held otherwise (a loaded task's, each
    run stacked by stage and its groups packed), whose arrays it reads only as a call reads them (`_View`);
    with `banks`, a banked store's runs too (`stored_layers`: a host-owned state's frozen weights), each
    row read as its shape."""
    held = thaw(variables)
    # Each run read lazily (`StoredRow`), its rows' shapes alone kept, planned without what an adapter holds
    # of a layer apart (`_bare`).
    layered = stored_layers(model, held, banks=banks, lazily=True, planned_from=_bare(held))
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), layered)
    return jax.eval_shape(functools.partial(unpacked, model), shapes)


type _Kernel = np.ndarray | jax.Array | jax.ShapeDtypeStruct
"""A kernel an adapter binds by: its value, or its shape alone (`layer_shapes`)."""


def _kernels(node: Mapping, path: Path) -> Iterator[tuple[Path, _Kernel]]:
    """Yield every `kernel` leaf under `node`, its value or its shape (`layer_shapes`), with the module path
    that holds it."""
    for name, child in node.items():
        if not isinstance(child, Mapping):
            continue
        kernel = child.get("kernel")
        if isinstance(kernel, (np.ndarray, jax.Array, jax.ShapeDtypeStruct)):
            yield (*path, name), kernel
        yield from _kernels(child, (*path, name))


def _kernel_layout(module: Path, kernel: _Kernel) -> WeightLayout:
    """Return one `[in, out]` kernel as the `[out, in]` weight a PEFT file names."""
    inner, out = kernel.shape
    return WeightLayout(f"{'.'.join(module)}.weight", (("params", *module, "kernel"),),
                        (out, inner), (1, 0))


def _components(layouts: Mapping[str, WeightLayout]) -> frozenset[str]:
    """Return the named components these layouts bind.

    A pipeline source names each weight under the component that holds it,
    `unet/down_blocks...`; a decoder and a registry-built model name theirs
    under the model's own root, which is the one unnamed component the
    reference injects into and matches its patterns against.
    """
    return frozenset(layout.name.partition("/")[0]
                     for layout in layouts.values() if "/" in layout.name)


def _component(components: frozenset[str], module: str) -> tuple[str, str]:
    """Split one module name of a file into (component, name relative to it)."""
    component, _, relative = module.partition(".")
    return (component, relative) if component in components else ("", module)


# --------------------------------------------------------------------------
# PEFT configuration
# --------------------------------------------------------------------------

_INERT_FIELDS = frozenset({"task_type", "inference_mode", "auto_mapping", "peft_version", "init_lora_weights",
                           "eva_config", "target_modules", "exclude_modules", "layers_to_transform",
                           "layers_pattern", "runtime_config", "megatron_core", "qalora_group_size"})
"""The PEFT `LoraConfig` fields (peft 0.21.2's) that change nothing a loaded adapter computes, so their values
need not be read: the config's record (its task, mode, auto classes and release), its initialization, which
its saved factors replace (EVA's records its ranks and scales in the patterns read), the modules it adapts,
which its weights state, how a run offloads it, Megatron's module path, and QA-LoRA's group size, which
only `use_qalora` reads. Every other field set to a value, beside those `_Config.read` reads, is one this
loader does not carry: an activated LoRA's invocation tokens, QA-LoRA, DoRA, a layer replication, Arrow's
or KaSA's routing, saved modules, trainable tokens or parameters, and any PEFT adds."""


_PEFT_FIELDS: Mapping[str, tuple[str, object]] = {
    "rank": ("r", None), "alpha": ("lora_alpha", None), "rank_pattern": ("rank_pattern", {}),
    "alpha_pattern": ("alpha_pattern", {}), "rslora": ("use_rslora", False), "dropout": ("lora_dropout", 0.0)}
"""Each number of an adapter's `_Config` by its PEFT `LoraConfig` field, which `_Config.read` reads and
`_Config.written` writes, with what a config leaving the field out means (None: a config must state it)."""

_PEFT_BASE = ("base_model_name_or_path", "revision")
"""The `LoraConfig` fields of an `AdapterBase`'s name and revision, each absent where it is None."""

_PEFT_FIXED: Mapping[str, object] = {"peft_type": "LORA", "bias": "none", "fan_in_fan_out": False,
                                     "init_lora_weights": True, "inference_mode": True}
"""The `LoraConfig` fields Dew builds its adapters one way by: a LoRA, its kernels' biases untrained, its
factors stored `[out, in]`, initialized as PEFT's and saved for inference. They are written so that a PEFT
reader finds the keys it expects; a config read back holds each Dew's way unless it is inert
(`_INERT_FIELDS`)."""


@dataclass(frozen=True)
class _Config:
    """Holds the fields of a PEFT `LoraConfig` an adapter's numerics depend on (`_PEFT_FIELDS`)."""

    rank: int
    alpha: float
    rank_pattern: Mapping[str, int]
    alpha_pattern: Mapping[str, float]
    rslora: bool
    dropout: float
    base: AdapterBase | None

    @classmethod
    def read(cls, config: Mapping[str, object], where: str) -> _Config:
        # Each field read is taken from what is left, so what remains is every field it does not read.
        left = dict(config)
        fixed = {field: left.pop(field, value) for field, value in _PEFT_FIXED.items()}
        if fixed["peft_type"] != _PEFT_FIXED["peft_type"]:
            raise ValueError(f"{where} is a {fixed['peft_type']} adapter, not LoRA")
        read = {field: left.pop(name, absent) for field, (name, absent) in _PEFT_FIELDS.items()}
        name, revision = (left.pop(field, None) for field in _PEFT_BASE)
        # A field unset is absent, null, false, zero or empty, as PEFT writes every field it leaves at rest.
        unset = (None, False, 0, "", [], {})
        refused = sorted(field for field, value in left.items()
                         if field not in _INERT_FIELDS and value not in unset)
        refused += [field for field, value in fixed.items()
                    if field not in _INERT_FIELDS and value != _PEFT_FIXED[field]]
        if refused:
            raise ValueError(f"{where} sets {', '.join(refused)}, which this loader does not carry")
        rank_pattern, alpha_pattern, rslora = read["rank_pattern"], read["alpha_pattern"], read["rslora"]
        if (not isinstance(rank_pattern, Mapping) or not isinstance(alpha_pattern, Mapping)
                or not isinstance(rslora, bool)):
            raise ValueError(f"{where} needs per-module patterns and a boolean {_PEFT_FIELDS['rslora'][0]}")
        if not isinstance(name, str | None) or not isinstance(revision, str | None):
            raise ValueError(f"{where} names its base model and revision as strings or not at all")
        return cls(_rank(where, read["rank"]), finite(read["alpha"], f"{where}: alpha"),
                   {module: _rank(f"{where} rank_pattern {module}", value)
                    for module, value in rank_pattern.items()},
                   {module: finite(value, f"{where} alpha_pattern {module}: alpha")
                    for module, value in alpha_pattern.items()},
                   rslora, _dropout(where, read["dropout"]),
                   None if name is None else AdapterBase(name, revision))

    def written(self, targets: Sequence[str]) -> Mapping[str, object]:
        """The `LoraConfig` of this config over the `targets` modules, as PEFT writes it (`read`'s)."""
        base = () if self.base is None else zip(_PEFT_BASE, (self.base.name, self.base.revision), strict=True)
        return {**_PEFT_FIXED, **{name: getattr(self, field) for field, (name, _) in _PEFT_FIELDS.items()},
                "target_modules": list(targets),
                **{field: value for field, value in base if value is not None}}

    def rank_of(self, relative: str) -> int:
        return self.rank_pattern.get(_pattern(self.rank_pattern, relative), self.rank)

    def alpha_of(self, relative: str) -> float:
        return self.alpha_pattern.get(_pattern(self.alpha_pattern, relative), self.alpha)


def _pattern(patterns: Mapping[str, object], relative: str) -> str:
    """Return PEFT's `get_pattern_key`: the first pattern that names this module,
    else the name itself, which no pattern table holds."""
    return next((key for key in patterns if re.match(rf"(.*\.)?({key})$", relative)), relative)


def _config(lora: Adapter, named: Mapping[str, Target], base: AdapterBase | None) -> Mapping[str, object]:
    """Build the PEFT config of `named` targets, keyed by the relative module name.

    The commonest rank and alpha become the defaults and the rest the patterns.
    """
    ranks = [target.rank for target in named.values()]
    alphas = [target.alpha for target in named.values()]
    rank = max(set(ranks), key=ranks.count)
    alpha = max(set(alphas), key=alphas.count)
    return _Config(rank, alpha, {name: target.rank for name, target in named.items() if target.rank != rank},
                   {name: target.alpha for name, target in named.items() if target.alpha != alpha},
                   lora.rslora, lora.dropout, base).written(sorted(named))


# --------------------------------------------------------------------------
# What LoRA.apply, LoRA.load and Adapter.save read and write the files with
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Entry:
    """Holds one adapted source module as a file names it, with its component's config."""

    module: str
    a: np.ndarray
    b: np.ndarray
    config: _Config


def _entries(components: frozenset[str], tensors: Mapping[str, np.ndarray],
             configs: Mapping[str, _Config], prefix: str) -> list[_Entry]:
    """Return every module's factor pair. `configs` is keyed by component."""
    factors: dict[str, dict[str, np.ndarray]] = {}
    for key, tensor in tensors.items():
        held = stored_factor(key.removeprefix(prefix)) if key.startswith(prefix) else None
        if held is None:
            named = " or ".join(stored_name(f"{prefix}<module>", factor) for factor in FACTORS)
            raise ValueError(f"{key} is not a LoRA tensor ({named}); kohya/sgm keys and embedding adapters "
                             "are not accepted")
        module, factor = held
        factors.setdefault(module, {})[factor] = tensor
    entries = []
    for module, pair in factors.items():
        if pair.keys() != set(FACTORS):
            raise ValueError(f"{module} has {next(iter(pair))} without its partner")
        component = _component(components, module)[0]
        if component not in configs:
            raise ValueError(f"the file carries no config for {module}'s component {component!r}")
        a, b = (pair[factor] for factor in FACTORS)
        entries.append(_Entry(module, a, b, configs[component]))
    return entries


def _place(model: nn.Module, layouts: Mapping[str, WeightLayout], variables: Variables, shapes: Variables,
           entries: Sequence[_Entry], base: AdapterBase | None = None) -> Adapter:
    """Build the adapter the entries describe over `variables`, each factor restored beside its layer's
    projection, whose shape `shapes` holds (`layer_shapes`), into the store as it is held, which keeps
    training what it trained where it came split (`freeze`)."""
    source, variables = variables, shapes
    components = _components(layouts)
    settings = {(entry.config.rslora, entry.config.dropout) for entry in entries}
    if len(settings) != 1:
        raise ValueError(
            "the components disagree on use_rslora or lora_dropout, which one adapter carries once"
        )
    (rslora, dropout), = settings
    # A pipeline file's components each name their own base, as the tool that wrote it bound each
    # (Diffusers writes each component's config apart).
    bases: dict[str, AdapterBase] = {}
    for entry in entries:
        named = base or entry.config.base
        if named is not None:
            bases[_component(components, entry.module)[0]] = named
    targets: dict[Path, Target] = {}
    bound: dict[str, WeightLayout] = {}
    leaves: dict = {}
    for entry in entries:
        layout = layouts.get(entry.module)
        if layout is None:
            raise ValueError(f"the adapter targets {entry.module}, which this source does not bind")
        if entry.a.ndim != 2 or entry.b.ndim != 2 or entry.a.shape[0] != entry.b.shape[1]:
            raise ValueError(
                f"{entry.module} carries lora_A {entry.a.shape} and lora_B {entry.b.shape}, "
                "not [r, in] and [out, r] of one rank")
        rank = entry.a.shape[0]
        relative = _component(components, entry.module)[1]
        declared = entry.config.rank_of(relative)
        if declared != rank:
            raise ValueError(f"{entry.module} stores rank {rank} but its config declares {declared}")
        factors = _factors(entry.module, layout, variables, rank)
        if (entry.b.shape[0], entry.a.shape[1]) != layout.shape:
            raise ValueError(
                f"{entry.module} carries a delta of {(entry.b.shape[0], entry.a.shape[1])} "
                f"on a weight the source stores as {layout.shape}")
        shape_a, shape_b = factors.shapes(rank)
        targets[factors.module] = Target(rank, entry.config.alpha_of(relative))
        bound[entry.module] = layout
        _insert_factors(leaves, factors.module, factors.a.restore(entry.a, shape_a),
                        factors.b.restore(entry.b, shape_b))
    return Adapter.bound(model, overlay(source, leaves), targets, rslora, dropout, bound, bases)


def _diffusers_configs(tensors: Mapping[str, np.ndarray], metadata: str | None,
                       where: str) -> dict[str, _Config]:
    """Read per-component PEFT configs from the header, or what Diffusers derives
    without one (utils.peft_utils.get_peft_kwargs): every module's rank from
    its tensors, and one alpha for the component, the rank of its first
    module in file order."""
    if metadata is not None:
        fields: dict[str, dict[str, object]] = {}
        for key, value in json.loads(metadata).items():
            component, _, field = key.partition(".")
            fields.setdefault(component, {})[field] = value
        return {
            component: _Config.read(config, f"{where} ({component})") for component, config in fields.items()
        }
    ranks: dict[str, dict[str, int]] = {}
    for key, tensor in tensors.items():
        component, _, rest = key.partition(".")
        held = stored_factor(rest)
        # The rank leads a stored `lora_B`, `[out, rank]` (`_factors`).
        if held is not None and held[1] == FACTORS[1]:
            module = held[0]
            ranks.setdefault(component, {})[module] = _rank(f"{where} {component}.{module}", tensor.shape[1])
    return {component: _Config(next(iter(found.values())), float(next(iter(found.values()))),
                               found, {}, rslora=False, dropout=0.0, base=None)
            for component, found in ranks.items()}


def _named(layouts: Mapping[str, WeightLayout], wanted: Sequence[str]) -> dict[str, WeightLayout]:
    """Return the projections PEFT's `target_modules` selects: a name relative to
    the model that is an entry, or ends in `.` and an entry."""
    components = _components(layouts)
    matched: dict[str, WeightLayout] = {}
    hit = set()
    for name, layout in layouts.items():
        relative = _component(components, name)[1]
        entries = {entry for entry in wanted if relative == entry or relative.endswith("." + entry)}
        if entries and layout.paths[0][-1] == "kernel":
            matched[name] = layout
            hit |= entries
    missed = [entry for entry in wanted if entry not in hit]
    if missed:
        raise ValueError(f"{', '.join(missed)} match no projection of this source")
    return matched


def unadapted(model: nn.Module) -> nn.Module:
    """`model` without its adapter: its base class over the same fields, in
    every other wrapper its class wraps that base in (a quantization), in
    order. A model no adapter wraps is itself."""
    _, layers = wrapper_layers(type(model))
    if not any("_dew_lora_interceptor" in vars(layer) for layer in layers):
        return model
    return rewrapped(model, kept=lambda record: None if isinstance(record, AdapterRecord) else record)


def rewrapped(model: nn.Module, changed: Callable[[nn.Module], nn.Module] = lambda base: base,
              kept: Callable[[Wrapper], Wrapper | None] = lambda record: record) -> nn.Module:
    """`model`'s base (the class its wrappers wrap, `registry.wrapper_layers`) with `changed` made to it,
    each of its wrappers' records as `kept` gives it (None leaves that wrapper off) applied over that base
    again, the innermost first, as a recorded run's model is built (`ModelConfig.build`): a wrapper reads
    the base it was applied to (an adapter its targets' sites, `_View`), so a base that changes is wrapped
    anew. A model no wrapper wraps is `changed(model)`."""
    base, layers = wrapper_layers(type(model))
    if not layers:
        return changed(model)
    wrapped = changed(rebuilt(base, model))
    for layer in reversed(layers):
        if (record := kept(layer._dew_wrapper())) is not None:
            wrapped = record.apply(wrapped)
    return wrapped


__all__ = ["Adapter", "AdapterRecord", "AdapterSet", "LoRA", "Target", "adapter_names",
           "rewrapped", "unadapted"]
