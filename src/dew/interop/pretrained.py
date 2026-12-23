"""Load native models and their host processors from a Hugging Face source.

`Pretrained.load` is the front door: it reads a source directory or repo,
translates its config and weights through `dew.interop.hf_decoders`, and
returns the kind of `Pretrained` the source is, holding the model, its
variables and its processor.
`Pretrained` also carries the source's own decoding controls and the layouts
that write every tensor back, so `Pretrained.save` restores what it read.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple, NoReturn, Protocol, Self

import jax
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict
from jax.typing import DTypeLike

from dew import _records
from dew.batch import Variables, unboxed
from dew.diffusion.process import Process
from dew.diffusion.schedules.source import SourceGrid, SourceSchedule
from dew.distributed.placement import Layout, MeshSpec, RefinesLayout
from dew.inference import BlockGeneration, MaskedGeneration, TextGeneration
from dew.inference.images import TextToImage
from dew.inference.loading import place
from dew.inference.tasks import Processor as TaskProcessor
from dew.inputs import InputSpec
from dew.interop import (
    decoder_parts,
    gguf,
    hf_decoders as decoders,
    loop_release,
    mamba2,
    quantized_loads,
    sources,
    unread,
)
from dew.interop.codecs import SourceQuantization, source_quantization
from dew.interop.composite import CompositeSource, NativeComponent
from dew.interop.config_records import NativeFields
from dew.interop.drawn import extension_drawn, initialized
from dew.interop.generation_config import (
    audit_masked,
    eos_ids,
    generation_config_of,
    generation_limit,
    masked_generation_config,
    pad_id,
    read_generation_config,
    return_sequences,
    source_cache,
    source_decoding,
    written_part,
)
from dew.interop.layouts import SourceLayout, Unwritable, rebased_config, unwritten_extension, unwritten_loop
from dew.interop.pipeline_assembly import (
    SourceTask,
    assemble_pipeline,
    component_present,
    native_variables,
    pipeline_denoiser,
    text_components,
)
from dew.interop.processors import Processor, hosts
from dew.interop.quantized_weights import (
    QuantizedWeight,
    decoded_weights,
    source_aliases,
    stored_grid,
    weight_records,
)
from dew.interop.release import load_settings, with_rounding
from dew.interop.routes import (
    DecoderRoute,
    DiffusionGemmaRoute,
    RoutedSource,
    SourceRoute,
    TorchRoute,
    VerifiedRoute,
    WrapperRoute,
    lazy_route,
    media_wrapper,
    routed_source,
    unread_overrides,
)
from dew.interop.safetensors_io import MAX_SHARD_SIZE, LazyTensors, tensor_specs
from dew.interop.saved_sources import (
    RunModel,
    RunPipeline,
    another_kind,
    native_release,
    native_source,
    of_kind,
    pinned_run,
    pipeline_of_run,
    released_source,
    saved_source,
)
from dew.interop.streaming import WeightLayout
from dew.interop.towers import tower_layout
from dew.interop.weights import AUTO, checkpoint_dtype, declared_dtype
from dew.interop.wrapper_export import bundle_media_sections, unprepared_export, wrapper_layouts
from dew.interop.wrappers import corrected
from dew.nn.autoencoders import AutoEncoder
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_names import group_layers
from dew.nn.diffusion_gemma import DiffusionGemma
from dew.nn.kernels.formats import NvFp4
from dew.nn.multimodal import MultimodalTransformer
from dew.nn.numerics import Numerics, numerics_of
from dew.nn.protocols import MediaWrapper
from dew.nn.sharding import boxed, current_boxes
from dew.objectives.base import SavedTask
from dew.registry import ModelConfig, from_record, projectors, record_fields, resolve_dtype, towers
from dew.sampling.text import Sampling

if TYPE_CHECKING:
    from jax.sharding import Mesh
    from jax.tree_util import KeyPath

    from dew.distributed.host import Leaf
    from dew.inference.tasks import SavedRun, TaskSettings
    from dew.interop.releases import ReleasePlan
    from dew.interop.torchax_fallback import TorchAdmission
    from dew.lora import Adapter, LoRA
    from dew.nn.cross_attention import CrossBlocks
    from dew.nn.dex import DifferentialExtension
    from dew.sampling.guidance import Guidance
    from dew.sampling.solvers.common import Solver



def _refined(layout: Layout | None, model: RefinesLayout | None) -> Layout | None:
    """`layout`, Dew's default where None, as `model` places its own tree (`RefinesLayout`); as it is
    where no model refines it."""
    return layout if model is None else model.placement(layout or Layout())


class Placing(Protocol):
    """A load's placement of what it read (`Pretrained.load`'s `mesh` and `layout`): its variables placed
    a leaf at a time, by the layout as `model`, where it places its own tree, refines it
    (`RefinesLayout`); as they are where the load places nothing."""

    def __call__(self, variables: Variables, model: RefinesLayout | None = None,
                 axes: Mapping[tuple[str, ...], tuple[str | None, ...]] | None = None) -> Variables: ...


def _as_read(variables: Variables, model: RefinesLayout | None = None,
             axes: Mapping[tuple[str, ...], tuple[str | None, ...]] | None = None) -> Variables:
    """The placement of a load that places nothing."""
    return variables


def on_default_device(variables: Variables, *, cast: Callable[[KeyPath, Leaf], Leaf] | None = None
                      ) -> Variables:
    """`variables` with each host leaf on JAX's default device as a `jnp` array is, uncommitted, so a
    jitted call reads it where it is and a placement moves it, one leaf at a time: a leaf's transfer
    completes before the next starts, and its host copy is released (a memory-mapped one's pages
    evicted, `dew.distributed.pages.evict`) once its device copy is written back in its place. A leaf is
    as `cast(path, leaf)` makes it where given, cast as it is placed."""
    from dew.distributed.host import onto_default_device

    # A freshly loaded tree's nodes are its own plain dicts, written in place so that no host leaf
    # outlives its device copy.
    return onto_default_device(variables, cast)


def site_norms_started(added: Variables, loaded: Variables) -> Variables:
    """`added` with each mixer input site's own input norm (a block's `site_norms`, under `depth_sites`)
    that it draws beside its layer's loaded input norm holding that norm's loaded values: the site read
    the layer's norm until the decoder gained sites of its own (DeepCrossAttention's query, key and value),
    so a decoder that gains them computes what its source computes. Starting there is the retrofit's
    choice, not the paper's, which states only that a gained decoder is the source at its start; a model
    drawn whole draws every norm afresh."""
    from flax.traverse_util import unflatten_dict

    from dew.batch import at_path, thaw
    from dew.nn.norms import NormSite

    own = f"{NormSite.INPUT}_"
    drawn: dict[tuple[str, ...], object] = dict(flatten_dict(dict(added.get("params", {}))))
    sites = [(path, at) for path in drawn for at, part in enumerate(path) if part.startswith(own)]
    if not sites:
        return added
    params = unboxed(thaw(loaded)).get("params", {})
    for path, at in sites:
        layer_norm = at_path(params, (*path[:at], str(NormSite.INPUT), *path[at + 1:]))
        if layer_norm is not None:
            drawn[path] = layer_norm
    return {**added, "params": unflatten_dict(drawn)}



@dataclass(frozen=True)
class Pretrained(decoders.ReleaseRecord):
    """A native model with explicit variables and its checkpoint's host processor.

    `Pretrained.load` returns a subclass for the kind of source it read, with the
    methods that work for that kind: `PretrainedDecoder` for an autoregressive
    decoder, `PretrainedMaskedDecoder` for a masked-diffusion one,
    `PretrainedBlockDecoder` for DiffusionGemma, `PretrainedPipeline` for a latent
    diffusion pipeline, and `PretrainedFallback` for transformers' own forward run
    through torchax. Every kind saves back to the source's format.

    `model_config` is the record the model was built from at its load, in Dew's
    own vocabulary with the run's compute dtype and attention kernel; `declaration`
    is the model's record as it is now, an adapter, DEX, cross-attention or a
    loop it was given since included, which a caller logs to name the model it ran.
    """

    model: nn.Module
    variables: Variables
    processor: Processor | None
    config: Mapping[str, object]
    source: Path | None
    """The directory the source was read from.

    None for a model trained in Dew (`PretrainedDecoder.from_model`).
    """
    model_config: Mapping[str, object]
    generation_config: Mapping[str, object] = field(default_factory=dict)
    weight_layouts: tuple[WeightLayout, ...] = ()
    retained_tensors: Mapping[str, unread.Stored] = field(default_factory=dict)
    """The source tensors no forward reads, kept as stored for `save` to write back.

    A pipeline keeps a text encoder's vision tower here, each tensor named
    under its component as its layouts are.
    """
    export_adapter: Callable[..., Mapping[str, np.ndarray]] | None = field(default=None, repr=False)
    """The encoder `export` writes through, installed by the route that built the model, or None
    for `weight_layouts`."""
    quantized: Mapping[str, QuantizedWeight] = field(default_factory=dict, repr=False)
    """Each weight a quantized source stored quantized, by its name, as the load holds it
    (`QuantizedWeight`): the one record its views (`quantized_tensors`, `quantized_specs`,
    `quantization_grid`, `quantized_dtypes`) read, and an export writes it back from."""
    quantized_scale_dtype: str | None = None
    """The dtype a quantized source stored its scales in, when its format leaves that to the checkpoint.

    DeepSeek-V4's `.scale`, for example, is float8_e8m0fnu, and float32 in the
    Base releases. `save` writes the scales back in this dtype.
    """
    revision: str | None = None
    """The Hub commit the source resolved to, whatever branch or tag was requested.

    None for a local directory.
    """
    origin: str | None = None
    """The Hub id the load resolved to `revision`, which an adapter's PEFT config names as its base
    (`AdapterBase`); None for a local directory, a payload a selector chose or a model trained in
    Dew, which a reader of an id alone does not load (`_published`)."""
    adapter: Adapter | None = None
    """The low-rank adapter that `adapt` attached to the model, or None for the source as published.

    The variables hold its factors under `params`, next to the base weights under
    `frozen`.
    """
    tokenizer: str | decoders.ExportTokenizer | None = None
    """The vocabulary `save` writes next to the weights, by name or as an object.

    It is used by a bundle that has no source processor to write (`from_model`).
    """
    code: decoder_parts.SourceCode | None = None
    """The source's own modeling code, where its config names it (`auto_map`), which `save` writes
    beside the weights, its modules and their relative imports (`sources.code_modules`), whether a load
    ran them (`trust_remote_code`) or, mapped natively, kept them unexecuted, so a save opens through the
    source's own transformers loader as the source does; read from the source's snapshot, which a
    weights conversion may not be, when the save writes it."""
    fresh: tuple[str, ...] = ()
    """What of `model` was drawn fresh beside the loaded weights, by its path under `params`: a module
    (`layers_1/cross_attention`, `with_cross_attention`'s) or a parameter a loaded module gained
    (`early_exit_gate/kernel`, `with_model`'s), which a run trains in a fresh group
    (`Objective.fresh_modules`, `dew.optim.OptimConfig.fresh_groups`)."""
    numerics: Numerics | None = None
    """The numerics the load was asked for (`load(precision=...)`), whose dtypes it computes and stores
    in and whose products' precision and forms its tasks trace under (`formed`), a saved run's those its
    step trained in (`SavedRun.precision`); None for its dtypes alone."""
    kernels: tuple[tuple[str, str], ...] = ()
    """The kernel choices its run pinned (`SavedRun.kernels`, a release's as its export wrote them), which
    its tasks trace under where their caller names none of its own (`formed`, `InItsForm.pinned`)."""
    settings: TaskSettings | None = None
    """A saved run's own task declaration (`from_saved`), which its tasks build from as the run's own
    loader builds them (`TextGeneration.from_settings`: its prefix, policy and budget), where a source
    read from its files builds them from its generation config, which an export writes as the
    representation its format's readers read (ledger 3007). An export writes it beside its config and a
    load reads it back (`dew.interop.release`, ledger 4314)."""
    released: Mapping[str, object] | None = None
    """The release's own config where `config` is a view of it (a wrapper's language model loaded alone:
    `RoutedSource`), whose lineage the source records (`lineage`); None where `config` is the release's."""
    names_tokenizer: ClassVar[bool] = True
    """Whether generation_config.json may record the tokenizer's name.

    It is False for a family whose reader treats that file as a closed set of
    fields.
    """


    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        """The end-of-sequence ids the source's generation stops at, from its generation config or
        its config (`eos_token_id`), none where neither names one."""
        return eos_ids(self.config, self.generation_config)
    @property
    def declaration(self) -> ModelConfig:
        """The record of the model this bundle holds now (`ModelConfig.from_model`): its class, every field
        and each wrapper it was made in, an extension given since its load included, where `model_config`
        keeps the record it was loaded as (ledger 3009). A tier-3 model, whose graph holds a live torch
        module, records nothing more than its load's record, which a caller reads instead."""
        return ModelConfig.from_model(self.model)

    def map_variables(self, transform: Callable[[Variables], Variables]) -> Self:
        """This bundle with its variable tree transformed, for placement or a shape-only load.
        Composite bundles apply the same transformation to each component."""
        return replace(self, variables=transform(self.variables))

    def pipeline(self) -> SavedTask:
        """The native task declared by this source kind."""
        raise TypeError(f"{type(self).__name__} has no native task")

    def formed[TaskT](self, task: TaskT) -> TaskT:
        """`task`, built from this source, under the numerics its load was asked for (`numerics`) and its
        run's kernel pins (`kernels`) where it traces under them (`dew.inference.tasks.InItsForm`)."""
        from dew.inference.tasks import InItsForm

        if not isinstance(task, InItsForm) or (self.numerics is None and not self.kernels):
            return task
        return replace(task, precision=task.precision if self.numerics is None else self.numerics,
                       kernels=self.kernels or task.kernels)

    @property
    def quantized_tensors(self) -> tuple[str, ...]:
        """The names of the weights the source stored quantized (`quantized`)."""
        return tuple(sorted(self.quantized))

    @property
    def quantized_specs(self) -> Mapping[str, jax.ShapeDtypeStruct]:
        """Every quantized weight's stored tensors as the source's headers state them (`QuantizedWeight`)."""
        return {part: spec for weight in self.quantized.values() for part, spec in weight.stored.items()}

    @property
    def quantization_grid(self) -> Mapping[str, unread.Stored]:
        """The scales and zeros every quantized weight encodes against, as the source stored them."""
        return stored_grid(self.quantized)

    @property
    def quantized_dtypes(self) -> Mapping[str, str | None]:
        """How the load holds each quantized weight (`QuantizedWeight.decoded`)."""
        return {name: weight.decoded for name, weight in self.quantized.items()}

    def packed(self) -> Self:
        """A serving view with packed projections, preserving this bundle's arrays for reuse."""
        from dew.nn.projections import inference_projections

        return replace(self, variables=inference_projections(self.model, self.variables))

    @property
    def text_processor(self) -> TaskProcessor | None:
        """Return what the bundle's tasks encode and decode text with.

        That is the source's processor, a saved run's processor of its user's own (`TaskSettings.custom`),
        or a run processor over a saved run's tokenizer (its held copy, `dew.data.text.tokenizer_for(...,
        held=run)`) or the vocabulary `tokenizer` names (Dew's byte vocabulary).
        """
        from dew.data.text import HFTokenizer, tokenizer_for
        from dew.inference.tasks import RunProcessor, saved_custom

        custom = None if self.settings is None else saved_custom(self.settings.custom)
        match self.tokenizer:
            case _ if custom is not None:
                # A saved run's processor of its user's own, its record built under the load's trust, before
                # the files its export wrote beside it.
                return custom
            case _ if self.processor is not None:
                return self.processor
            case HFTokenizer() as held:
                return RunProcessor(held)
            case str(name):
                return RunProcessor(tokenizer_for(name, local_files_only=True))
            case _:
                return self.processor

    @classmethod
    def from_run(cls, directory: str | Path, *, step: int | str | None = None,
                 ema: bool | None = None, trust: Sequence[str] = ()) -> Self:
        """Return a trained run's selected checkpoint, `step` or the one its task loads by default
        (`SavedRun.pinned`), rebuilt from the run's
        own inference record (`from_saved`). `trust` names the packages outside Dew the record may
        import (`TextGeneration.from_run`)."""
        from dew.inference.tasks import SavedRun

        return cls.from_saved(SavedRun.pinned(str(directory), step, trust), ema=ema)

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                   layout: Layout | None = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None, on_host: bool = False,
                   max_seq_len: int | None = None) -> Self:
        """Return the pinned checkpoint `run` (`SavedRun.pinned`), rebuilt from the run's own inference
        record, in the layout of the architecture the record names, computing in `dtype`, stored in
        `param_dtype` and its cache `max_seq_len` slots where given. A decoder no family's layout writes
        (`dew.interop.layouts.source_layout`) is held in its native layout: the bundle a run starts from,
        whose `export` refuses with the layout's reason (row 4785); so too a block decoder its published
        config does not hold (a subclass of DiffusionGemma, `diffusion_gemma.published_config`, row 15974).
        The kind it is (`saved_source`), a decision run's among them, builds it; another than this one is
        refused before a weight is read."""
        found = saved_source(run, cls, str(run.directory), "from_run", dtype=dtype, max_seq_len=max_seq_len)
        if found.built is None and found.kind is cls:
            # Its task names this kind, which has no loader of its own: its model's.
            found = found._replace(built=RunModel.of(run, dtype, max_seq_len))
        return found.loaded(run, ema=ema, mesh=mesh, layout=layout, dtype=dtype, param_dtype=param_dtype,
                            on_host=on_host, max_seq_len=max_seq_len)

    @classmethod
    def from_built(cls, built: RunModel, *, ema: bool | None, mesh: MeshSpec | Mesh | None,
                   layout: Layout | None, param_dtype: DTypeLike | None, on_host: bool) -> Self:
        """The checkpoint of a run whose record names this kind (`saved_source`), over its model as reading
        the record built it, computing in the load's dtype already."""
        from dew.data.text import ByteTokenizer, tokenizer_for
        from dew.inference.tasks import (
            BlockSettings,
            MaskedSettings,
            TaskSettings,
            TextSettings,
            saved_settings,
        )

        run, model, model_config, laid = built.run, built.model, built.config, built.bundle
        # Restored where `mesh` and `layout` place them, sharded as a run's own load is, or into host arrays.
        variables = run.variables(ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype, on_host=on_host)
        # The run's task as its loader reads it (`saved_settings`): its policy, budget, pad and
        # end-of-sequence ids and process, which the export writes in the format its readers read.
        held = None if run.objective.settings is None else saved_settings(run.record, run.objective.settings)
        task = held if isinstance(held, TaskSettings) else None
        budget = None if task is None else task.max_new_tokens
        # A run's tokenizer as its loaders build it, the copy the run holds (`tokenizer_for`), which its
        # export writes and a run started from it encodes with; the byte vocabulary by its name.
        read = None if task is None or task.tokenizer is None else tokenizer_for(
            task.tokenizer, files=task.tokenizer_files, held=run.directory)
        tokenizer = read.name if isinstance(read, ByteTokenizer) else read
        # A run over a source's own processor records its source, and the bundle writes its files.
        processor = None if task is None or task.processor is None else load_processor(task.processor, model)
        if laid.decoder is not None:
            # A wrapper's bundle is its family's release layout, a decoder's its family's. A run's
            # cross-attention is its source's extension, which no family writes: the bundle is its
            # source's, carrying the run's model, as `with_cross_attention` attaches it, and `save`
            # refuses it (`PretrainedDecoder.carrying`, a wrapper's and a decoder's alike).
            generation = (masked_generation_config(budget, None, held.eos_token_ids)
                          if isinstance(held, MaskedSettings) else
                          generation_config_of(written_part(held.sampling), budget)
                          if isinstance(held, TextSettings)
                          else None)
            from dew.interop.layouts import source_layout

            decoder = laid.decoder
            crossing = decoder.cross_attention is not None
            plain = decoder.with_cross_attention(None) if crossing else decoder
            stated = built.layout if plain is model else source_layout(plain)
            if isinstance(stated, Unwritable):
                # No family's layout writes it (a wrapper's or a decoder's alike): the run's own model,
                # in Dew's layout, which a run starts from and whose export states the layout's reason.
                bundle = PretrainedDecoder.native(decoder, variables, stated, tokenizer=tokenizer,
                                                  model_config=model_config.fields,
                                                  generation_config=generation)
            else:
                # Resolved once: the bundle is written in the layout just found.
                bundle = PretrainedDecoder.carrying(decoder, variables, tokenizer=tokenizer,
                                                    generation_config=generation, layout=stated)
            bundle = replace(bundle, processor=processor)
            if laid.kind is PretrainedMaskedDecoder:
                bundle = PretrainedMaskedDecoder(
                    from_record(CausalTransformer, model), bundle.variables, bundle.processor,
                    bundle.config, bundle.source,
                    bundle.model_config, bundle.generation_config,
                    export_adapter=bundle.export_adapter, tokenizer=bundle.tokenizer)
        else:
            from dew.interop import diffusion_gemma

            block = laid.block
            assert block is not None and isinstance(held, BlockSettings), "a block run's (`recorded_bundle`)"
            generation = diffusion_gemma.generation_config_of(held.process, max_new_tokens=budget,
                                                              pad_token_id=held.pad_token_id,
                                                              eos_token_ids=held.eos_token_ids)
            try:
                published, written = diffusion_gemma.published_config(block), diffusion_gemma.export_weights
            except ValueError as error:
                # No published config holds it (a subclass of DiffusionGemma, a text stack its fields do
                # not spell): the run's own model, in Dew's layout, its export refused stating why, as a
                # decoder's above (row 15974).
                published, written = {}, _unwritten(Unwritable(
                    f"transformers' DiffusionGemmaForBlockDiffusion does not hold this model: {error}"))
            bundle = PretrainedBlockDecoder(
                block, variables, processor, published, None, model_config.fields, generation,
                export_adapter=written, tokenizer=tokenizer)
        # The run's own declaration and numerics, which its tasks build under as the run's loader builds
        # them, beside the generation config its export writes (ledger 3007).
        bundle = replace(of_kind(bundle, cls, str(run.directory), "from_run"), settings=task,
                         numerics=run.precision, kernels=run.kernels)
        return bundle.bound(model, variables)

    def bound(self, model: nn.Module, variables: Variables) -> Self:
        """This bundle carrying the LoRA `model`'s class was made in binds over `variables`, as
        `Adapter.from_run` rebuilds it, so `export` and `save` merge its factors into their kernels and
        `adapter.save` writes them alone; the bundle itself where it carries none (`installed_adapter`)."""
        from dew.lora import Adapter, installed_adapter

        record = installed_adapter(model)
        return self if record is None else replace(self, adapter=Adapter.recorded(model, variables, record))

    @classmethod
    def load(cls, name_or_dir: str | Path, *, dtype: DTypeLike | None = None,
             param_dtype: DTypeLike | Literal["auto"] | None = None,
             max_seq_len: int | None = None,
             revision: str | None = None, subfolder: str | None = None, gguf_file: str | None = None,
             single_file: str | None = None, dduf_file: str | None = None,
             mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None,
             fallback: str | None = None, weights: bool = True, on_host: bool = False,
             modeling_overrides: Mapping[str, object] | None = None,
             trust_remote_code: bool | None = None, text_only: bool = False,
             prediction_depths: int | None = None, dex: DifferentialExtension | None = None,
             precision: Numerics | str | None = None,
             step: int | str | None = None, ema: bool | None = None, packed_weights: bool = False) -> Self:
        """Load a source as a native Flax model with explicit parameter trees, as the kind of source it is.

        `name_or_dir` is a local HF directory or a Hub model ID. Decoder, tower and projector weights keep
        their usual internal paths, and a wrapper's variables join under its existing component names.
        Processor files are loaded only when the source has them.

        `dtype` sets the compute dtype, and `param_dtype` separately sets the storage dtype of floating
        parameters: BF16 over FP32 master weights unless stated, or an exported run's own (`load_settings`);
        'auto' keeps each tensor's stored dtype; a quantized source's packed weights decode to the dtype it
        declares (`declared_dtype`). `precision`, a run's numerics or their name
        (`dew.nn.numerics.numerics_of`), sets both from its dtypes, and the bundle's tasks trace under its
        precision and forms (`formed`). Each is a dtype (`jnp.bfloat16`) or its name, and the model's record
        keeps the name. Frozen components (text encoders and the VAE) follow `param_dtype` too, while router,
        clipping, positional and safety state keep their own FP32 or integer dtypes.

        A loaded source is ready to run: without `mesh` or `layout` its variables are built on the host and
        then placed on JAX's default device (`jax.default_device`) one leaf at a time, uncommitted, as a
        `jnp` array is, so a call or a placement over other devices still takes them. With either, they are
        placed on that mesh (the default `MeshSpec()` when only `layout` is given) under that layout.
        `on_host=True` keeps them as host arrays instead, for a caller that places them itself, as a training
        start or an export does; a host tree passed to a jitted call is copied to the device at each call.
        With a mesh or layout, a decoder's or a diffusion pipeline's leaves are read from the memory-mapped
        checkpoint one device shard at a time, and cast and transposed there (`dew.interop.streaming`), so
        the host never holds the whole translated model. Towers, projectors, a quantized source's dequantized
        tensors and a pipeline's convolution kernels are still built whole on the host first.

        `gguf_file` names a GGUF file in the repo or directory. Its metadata is the config, its
        block-quantized tensors are dequantized to float32 (`dew.interop.gguf`), and its tokenizer is the
        processor when the repo ships no tokenizer.

        `single_file` selects an original diffusion checkpoint, converted through Diffusers' key maps
        (`dew.interop.single_file`); `dduf_file` selects a packed diffusion pipeline (`dew.interop.dduf`).
        Both load through the ordinary directory pipeline after conversion. `fallback="torchax"` selects the
        explicit transformers-forward route (`dew.interop.torchax_fallback`). `subfolder` selects a folder
        within the resolved snapshot; decision releases are assembled from their declared backbone and head
        components.

        `trust_remote_code=True` allows custom modeling, tokenizer and processor code. Where
        `tokenizer-compat/` provides a standard tokenizer, it takes precedence without running code. True
        also grants the source trust on subsequent loads in this process. None, the default, follows the
        process's grants (`trust=(name,)` or `--trust name`). False never runs it.

        Called on a specific kind (`PretrainedDecoder.load`), it refuses a source of another kind and names
        that kind.

        `text_only=True` loads a multimodal wrapper's language model alone, as its text family's own
        checkpoint states it (Qwen3.5's `Qwen3_5ForCausalLM`; DeepSeek-V4.1's bundle as its own text
        checkpoint): no tower, projector or audio encoder is built, nor their tensors read, and the source
        saves as that text checkpoint. A source that is a decoder already loads as it is; a pipeline or a
        fallback has no language model to take.

        `prediction_depths` keeps the first that many of a decoder's multi-token prediction depths (DeepSeek
        V3's, GLM's and Qwen3.5's `mtp` blocks): None the ones the checkpoint holds, 0 none, `n` the first
        `n`; a DSpark drafter, whose stages draft as one, is kept whole or at 0 not at all. The load reads
        the source as a checkpoint of those alone (`routes._kept_depths`): the others are neither built nor
        their tensors read, and it saves as that checkpoint. A source that holds fewer keeps what it holds;
        one with none holds none.

        Without `weights`, the variables are their shapes and dtypes alone (`jax.ShapeDtypeStruct`), read
        from the source's headers through the same translation: what a run that resumes from its own
        checkpoint builds its state around (`TrainerConfig.resumes`), as MaxText loads its base parameters
        only for a run with no checkpoint.

        `modeling_overrides` is a record of the form a release's config states under that key, read through
        the same reader over the release's own, kind by kind: `{"attention": {"full_attention":
        "block_bidirectional"}}` lets that layer kind's tokens read their whole block
        (`AttentionMixer.bidirectional_blocks`, a call's `block_groups`) on any decoder or wrapper this loads
        natively, and "causal" turns a release's back off. A saved model states it in its own config. `dex`
        attaches DEX (`with_dex`) from key 0. `packed_weights` serves a quantized source's 4-bit weights as
        their codes, frozen NVFP4 matrices (`quantized_loads.packed_banks`, exactly its values) in
        `QUANTIZATION` that their layers multiply (`gemm.nvfp4_product`) and an export decodes: an MXFP4
        source's routed experts (row 4516) and a ModelOpt source's W4A16_NVFP4 Linears (row 8550); one that
        is not stays dense, named in the log.
        A saved Dew run loads as `dew export` writes it, at `step` with `ema` (`released_run`).
        """
        name_or_dir, trust_remote_code = released_source(
            name_or_dir, trust_remote_code, step=step, ema=ema, mesh=mesh, layout=layout,
            kind=cls if fallback is None else None)  # The transformers forward runs it as another kind.
        if native_release(name_or_dir):
            return native_source(cls, name_or_dir, mesh=mesh, layout=layout, dtype=dtype,
                                 param_dtype=param_dtype, on_host=on_host, weights=weights,
                                 max_seq_len=max_seq_len, building={
                "revision": revision, "subfolder": subfolder, "gguf_file": gguf_file,
                "single_file": single_file, "dduf_file": dduf_file, "fallback": fallback,
                "text_only": text_only, "modeling_overrides": modeling_overrides or None,
                "prediction_depths": prediction_depths, "dex": dex, "precision": precision,
                "packed_weights": packed_weights})
        selected = _selected_payload(fallback, gguf_file=gguf_file, single_file=single_file,
                                     dduf_file=dduf_file)
        streaming, placed = _placement(mesh, layout, on_host=on_host, weights=weights)
        numerics = _load_settings(precision, dtype, param_dtype, prediction_depths)
        # The reference refuses a folder outside the source before anything is fetched.
        directory, reference, composite = _source_metadata(
            sources.SourceReference(str(name_or_dir), revision, subfolder, remote_code=trust_remote_code),
            selected, fallback, modeling_overrides)
        loading = load_settings(reference.directory(directory), numerics, dtype, param_dtype, max_seq_len)
        options = _Options(loading.dtype, loading.param_dtype, placed, streaming=streaming or not weights,
                           weights=weights, max_seq_len=loading.max_seq_len, overrides=modeling_overrides,
                           text_only=text_only, prediction_depths=prediction_depths,
                           packed_weights=packed_weights, dex=dex, kind=cls)
        loaded, extracted = _loaded_kind(reference, directory, composite, options, fallback=fallback,
                                         gguf_file=gguf_file, single_file=single_file, dduf_file=dduf_file)
        loaded = of_kind(loaded, cls, name_or_dir, "load")
        loaded = replace(loaded, model=with_rounding(loaded.model, loading.rounds))
        extended = _extended(_published(loaded, name_or_dir, selected=bool(selected) or extracted
                                        or reference.subfolder is not None), options)
        return replace(_resident(extended, weights=weights, streaming=streaming, on_host=on_host),
                       settings=loading.settings, numerics=loading.numerics, kernels=loading.kernels)

    @property
    def layouts(self) -> Mapping[str, WeightLayout]:
        """Map each source module name to the layout of its weight.

        The names are `model.<module>` for a decoder and `unet.<module>` for a
        pipeline component. A published adapter file uses these names, so `dew.lora`
        attaches a low-rank delta through them.
        """
        return {layout.name.removesuffix(".weight").replace("/", "."): layout
                for layout in self.weight_layouts if layout.name.endswith(".weight")}

    @property
    def _adaptable(self) -> Mapping[str, WeightLayout]:
        """The layouts an adapter binds: every one of a decoder's."""
        return self.layouts

    def adapt(self, lora: LoRA, *, key: int | jax.Array) -> Self:
        """Return this source with `lora` attached to its model and its factors drawn (`LoRA.apply`).

        The result holds the adapted model, the variables with the factors under
        `params` and the base weights under `frozen`, and the bound `adapter`. Any
        objective built over it trains only the factors, and since B starts at zero it
        computes what the source does. `adapter.save` writes the factors under the
        source's own names (PEFT's directory for a decoder, the Diffusers file for a
        pipeline), and `save` writes the source with them merged in. A pipeline
        adapts only its denoiser's projections, so the text towers and the VAE stay
        as published.
        """
        if self.adapter is not None:
            raise ValueError("this bundle already carries an adapter; adapt the source it was made from")
        from dew.lora import AdapterBase

        adapter = lora.apply(self.model, self.variables, key=key, layouts=self._adaptable,
                             base=None if self.origin is None else AdapterBase(self.origin, self.revision))
        return replace(self, model=adapter.model, variables=adapter.variables, adapter=adapter)

    def with_model(self, model: nn.Module, *, key: int | jax.Array) -> Self:
        """This source with `model` in its model's place and its adapter, where `model` carries one, bound to
        it (`bound`): the one boundary a model changed under its wrappers crosses (`dew.lora.rewrapped`). A
        parameter it declares that the source holds none of is drawn under `key`, named fresh (`fresh`), and
        so is a constant it declares the source holds none of (`constants`: a loop bridge's calibration),
        which no optimizer holds and no fresh name lists, the source's own kept as it holds them; but
        a mixer input site's norm, its layer's (`site_norms_started`); the source is read as training reads
        it (`projections.unpacked`). One reading none of a parameter the source holds is refused. Its config
        describes `model`: each field its family writes otherwise is rewritten (`rebased_config`), so a save
        publishes the model it holds (a loop rebound to another count of passes)."""
        from dew.batch import merge, thaw
        from dew.nn.cross_pass import MERGE_PREFIX
        from dew.nn.projections import unpacked
        from dew.optim import parameter_name

        variables = unpacked(self.model, self.variables)
        held = {("params", *path) for path in flatten_dict(dict(thaw(variables).get("params", {})))}
        declared = thaw(jax.eval_shape(functools.partial(initialized, model), jax.random.key(0)))
        named = {("params", *path) for path in flatten_dict(dict(declared.get("params", {})))}
        if held - named:
            dropped = sorted("/".join(path[1:]) for path in held - named)
            raise ValueError(f"this {type(model).__name__} reads none of the source's {dropped[:6]}: a "
                             "model in its place keeps every parameter it holds")
        # A parameter drawn beside a source's own (drawn fresh, or a loop's merges, whatever drew them) is
        # read again at the shape the new model declares, or refused: kept at another it would not apply.
        def shapes(tree) -> dict[str, tuple[int, ...]]:
            return {jax.tree_util.keystr(path, simple=True, separator="/"): np.shape(leaf)
                    for path, leaf in jax.tree_util.tree_leaves_with_path(unboxed(tree).get("params", {}))}

        def drawn_beside(name: str) -> bool:
            return name in self.fresh or any(part.startswith(MERGE_PREFIX) for part in name.split("/"))

        loaded, drawing = shapes(thaw(variables)), shapes(declared)
        reshaped = sorted(name for name, shape in drawing.items()
                          if name in loaded and loaded[name] != shape and drawn_beside(name))
        if reshaped:
            raise ValueError(f"this {type(model).__name__} declares {reshaped[:6]}, drawn fresh beside the "
                             "loaded weights, at shapes other than the source holds: draw it without them")
        # The source's config describing `model` in its place, each field it writes otherwise rewritten.
        config = rebased_config(self.config, self.model, model)
        constants = [{("constants", *path) for path in flatten_dict(dict(thaw(tree).get("constants", {})))}
                     for tree in (declared, variables)]
        missing = (named - held) | (constants[0] - constants[1])
        if not missing:
            return replace(self, model=model, variables=variables, config=config).bound(model, variables)
        shaped = any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(variables))
        drawn_fresh = extension_drawn(model, lambda path: tuple(path) in missing, key, shaped=shaped)
        added = site_norms_started(drawn_fresh, variables)
        drawn = {parameter_name(path)
                 for path, _ in jax.tree_util.tree_leaves_with_path(added.get("params", {}))}
        kept = merge(variables, added)
        return replace(self, model=model, variables=kept, config=config,
                       fresh=tuple(sorted({*self.fresh, *drawn}))).bound(model, kept)

    def with_cross_attention(self, cross: CrossBlocks, *, key: int | jax.Array,
                             frozen: bool = True) -> Self:
        """Return this source with gated cross-attention before the layers `cross` names, each
        block drawn from `key` (`dew.nn.cross_attention`).

        The blocks' gates start at zero, so the model computes what the source
        does until they train. The variables hold the blocks under `params` and,
        where `frozen`, the source's weights under `FROZEN`, so an objective
        built over the result trains the blocks alone; an adapter's factors that
        already train keep training, and `adapt` keeps the blocks training, so
        the two compose in either order. With `frozen=False` the source's own
        split stands: an unsplit source's every weight trains beside the
        blocks, a full fine-tune. The source's own format holds no
        cross-attention, so `save` and `export` refuse the result; a run's
        checkpoint keeps it.
        """
        from dew.batch import merge
        from dew.distributed.host import frozen_as_stored
        from dew.nn.cross_attention import NAME, crossing
        from dew.nn.protocols import CrossAttending
        from dew.optim import parameter_name

        if not isinstance(self.model, CrossAttending):
            raise TypeError(f"a {type(self.model).__name__} takes no cross-attention layers")
        if self.model.cross_attention is not None:
            raise ValueError("this bundle already reads a context; attach cross-attention to the source")
        model = self.model.with_cross_attention(cross)
        blocks = extension_drawn(model, lambda path: path[0] == "params" and crossing(path), key)
        variables = merge(self.variables, blocks)
        # Each block's module, its path under `params` to and with the block's own name.
        added = {"/".join(keys[1:keys.index(NAME) + 1]) for keys in (
            parameter_name(path).split("/") for path, _ in jax.tree_util.tree_leaves_with_path(blocks))}
        return replace(self, model=model,
                       variables=frozen_as_stored(variables, crossing) if frozen else variables,
                       fresh=tuple(sorted({*self.fresh, *added})))

    def with_dex(self, extension: DifferentialExtension, *, key: int | jax.Array) -> Self:
        """Return this source with DEX's differential on `extension`'s chosen heads (`dew.nn.dex`), its
        projections drawn from `key` under `params` and its lambdas zero, so the model computes what the
        source does until they train, and each layer's chosen heads and lambda_init held beside them
        (`dew.nn.dex.DEX_CONSTANTS`); the rest trains as the extension's recipe says
        (`DifferentialExtension.trains`: the paper's, the attention's key, value and output projections
        beside it and the rest under `FROZEN`, or all of it), a source's frozen weights staying frozen. A
        source loaded without its weights takes the extension's shapes. The source's own format holds no
        extension: `save` and `export` write each layer's differential at its learned lambda folded into
        its output projection (`dew.nn.dex.folded`), what the model computes outside a run, and refuse a
        layer whose heads' outputs pass through more before it; a run's checkpoint keeps the extension."""
        from dew.batch import FROZEN, merge
        from dew.distributed.host import frozen_as_stored
        from dew.nn.dex import DEX_COLLECTION, DEX_CONSTANTS, DEX_PARAMETERS
        from dew.nn.protocols import Differential

        if not isinstance(self.model, Differential):
            raise TypeError(f"a {type(self.model).__name__} takes no differential extension")
        model = self.model.with_dex(extension)
        shaped = any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(self.variables))
        added = extension_drawn(
            model, lambda path: (path[0] == "params" and path[-1] in DEX_PARAMETERS)
            or (path[0] == DEX_COLLECTION and path[-1] in DEX_CONSTANTS), key, shaped=shaped)
        variables = merge(self.variables, added)
        if extension.trains == "attention":
            decoder, attention = model.dex_sites()
            held = ("params", *decoder)
            # A source split before keeps its frozen weights frozen (`freeze` would take a recipe's
            # projection back from them): the recipe takes its projections from what trains now.
            training = (None if FROZEN not in self.variables else frozenset(
                ("params", *(entry.key for entry in path))
                for path, _ in jax.tree_util.tree_leaves_with_path(self.variables["params"])))

            def trains(path: tuple[str, ...]) -> bool:
                taken = extension.trainable(path, held, lambda name: _within(name, attention))
                return taken and (training is None or path in training or path[-1] in DEX_PARAMETERS)

            variables = frozen_as_stored(variables, lambda path: trains(tuple(map(str, path))))
        return replace(self, model=model, variables=variables)

    def export(self, variables: Mapping[str, object] | None = None) -> Mapping[str, np.ndarray]:
        """Return the tensors `save` writes, by their source names; `dew.inference.nccl.NCCLPush` sends these.

        An adapted bundle (`lora`) writes the source's own tensors with the factors
        merged into their kernels, as PEFT's `merge_and_unload` does, from its
        variables or a trainer's split of them; `adapter.save` writes the factors
        alone. A loaded task's tree, its projections packed for serving, is written
        as the source's own members (`dew.nn.projections.unpacked`). A model with DEX writes
        each layer's differential folded into its output projection (`dew.nn.dex.folded`).
        """
        from dew.batch import thaw
        from dew.nn.projections import model_tree
        from dew.nn.protocols import Differential

        if loop_release.held_loop(self.model):
            # The residual-read loop checkpoint extension: the decoder the loop repeats written as its family
            # writes it, the loop's own parameters beside its weights (`loop_release`).
            held = self.variables if variables is None else variables
            # Refused before a weight converts where the section restates the loop otherwise (`section`).
            own = loop_release.written(self.model, held, loop_release.prefix(self.config))
            unlooped = replace(self, model=loop_release.unlooped(self.model),
                               config=loop_release.without_section(self.config))
            return {**unlooped.export(loop_release.stripped(self.model, held)), **own}
        family = decoders.families().get(str(self.config.get("model_type")))
        if (reason := unwritten_extension(self.model, family)) is not None:
            raise ValueError(reason)
        # The source's inverse checks its published config against the model in unprepared_export.
        # A layout inferred from the model alone cannot express that source's cross-pass messages.
        inverse = family is not None and family.unprepare is not None and self.export_adapter is not None
        if not inverse and (looped := unwritten_loop(self.model)) is not None:
            raise decoder_parts.ExportRefused(f"no layout Dew writes holds this loop: {looped.reason}")
        # A tree enters plain: a draw's boxes are its model's table, which no export reads. A stage-local
        # fit's store, and a banked one, is read by its layers' names (`stored_layers`), a bank's rows read
        # home as they are written.
        from dew.quantization import deferred_packed

        # A packed load's banks are written as the dense matrices they hold, each decoded as it is written
        # (`deferred_packed`), which the source's format encodes back.
        held = unboxed(deferred_packed(self.variables if variables is None else variables))
        values = model_tree(self.model, held, banks=True)
        # A split tree is written whole: an adapter's factors merged, any other frozen weight (a partly frozen
        # backbone's) beside the rest, read by its route under `params` (row 15718).
        values = self.adapter.merge(values) if self.adapter is not None else thaw(values)
        if isinstance(self.model, Differential) and self.model.dex is not None:
            values = self.model.dex_exported(thaw(values))
        quantization = self._quantization()
        if self.export_adapter is not None:
            tensors = self.export_adapter(self.model, values, self.config)
        elif self.weight_layouts:
            tensors = decoder_parts.bound_tensors(self.weight_layouts, values, self.retained_tensors)
        else:
            raise ValueError("this source has no reversible weight layout")
        if quantization is not None:
            # Each weight encoded when its stored tensors are read, a group at a time.
            tensors = quantization.requantize(tensors, self.quantized_tensors, self.quantized_specs)
        return tensors

    def _quantization(self) -> SourceQuantization | None:
        """The config's quantization format, refused when the loader
        recorded no tensors to write back in it."""
        quantization = source_quantization(self.config, scale_dtype=self.quantized_scale_dtype,
                                           grid=self.quantization_grid, loaded=self.quantized_dtypes)
        if quantization is not None and not self.quantized:
            raise ValueError(
                "this source's config declares a quantization_config and the loader recorded "
                "no quantized tensors to write back in it")
        return quantization

    def parts(self, variables: Mapping[str, object] | None = None
              ) -> dict[str, tuple[Mapping[str, object], Mapping[str, np.ndarray]]]:
        """`export`'s tensors by the folder of the release that holds them, each with its config: the
        source's own config.json as published at the root (""), and a bundle's folders each their own
        (`DecoderFamily.wrapper_folders`), so the release loads as the source did; a residual-read loop's
        decoder section stating its loop (`loop_release.section`)."""
        tensors = self.export(variables)
        config = (loop_release.with_section(self.config,
                                            loop_release.section(loop_release.decoder_of(self.model)))
                  if loop_release.held_loop(self.model) else self.config)
        folders = {decoder_parts.folder_config(folder): folder for folder in _folders(config)
                   if decoder_parts.folder_config(folder) in config}
        root = {key: value for key, value in config.items() if key not in folders}
        parts: dict[str, tuple[Mapping[str, object], Mapping[str, np.ndarray]]] = {
            "": (root, _folder_part(tensors, "") if folders else tensors)}
        for key, folder in folders.items():
            parts[folder] = (dict(_records.record(config[key], key)),
                             _folder_part(tensors, decoder_parts.folder_name(folder, "")))
        return parts

    def release_plan(self, variables: Mapping[str, object] | None = None) -> ReleasePlan:
        """This bundle's release (`dew.interop.releases.bundle_plan`), which `save` writes."""
        from dew.interop.releases import bundle_plan

        return bundle_plan(self, variables)

    def save(self, directory: str | Path, *, variables: Mapping[str, object] | None = None,
             max_shard_size: int | str = MAX_SHARD_SIZE) -> None:
        """Write its release (`release_plan`): `export`'s tensors, the source's own config.json as published,
        and its tokenizer files, and the source's own Python modules a load ran (`code`), so the directory
        loads as the source did.

        The tensors are written in shards of at most `max_shard_size`.
        """
        self.release_plan(variables).write(directory, max_shard_size=max_shard_size)

    def push_to_hub(self, repo_id: str, *, variables: Mapping[str, object] | None = None,
                    private: bool = False, commit_message: str = "Upload dew export",
                    max_shard_size: int | str = MAX_SHARD_SIZE) -> None:
        """Upload what `save` writes to the Hub repo `repo_id`, creating the repo if it is missing.

        It calls `save` into a staging directory, then `huggingface_hub.HfApi`'s
        `create_repo` and `upload_folder`. The Hub client handles retries, progress
        and authentication.
        """
        import tempfile

        from huggingface_hub import HfApi

        with tempfile.TemporaryDirectory() as private_folder:
            # The release written inside the private folder, its staging and lock there, removed with it.
            staged = Path(private_folder) / "release"
            self.save(staged, variables=variables, max_shard_size=max_shard_size)
            api = HfApi()
            api.create_repo(repo_id, private=private, exist_ok=True)
            api.upload_folder(repo_id=repo_id, folder_path=staged, commit_message=commit_message)


@dataclass(frozen=True)
class PretrainedDecoder(Pretrained):
    """An autoregressive decoder, alone or inside a multimodal wrapper.

    It generates through its KV cache, fine-tunes on next-token prediction and
    takes a low-rank adapter.
    """

    model: CausalTransformer | MultimodalTransformer

    def pipeline(self):
        return self.packed().text_generation()

    @classmethod
    def from_model(cls, model: nn.Module, variables: Variables, *,
                   tokenizer: str | decoders.ExportTokenizer | None = None,
                   generation_config: Mapping[str, object] | None = None,
                   layout: SourceLayout | None = None) -> PretrainedDecoder:
        """Wrap a model trained in Dew as a bundle that `save` writes in its family's Hugging Face layout.

        The layout is the one every writer asks (`layouts.source_layout`): a wrapper's family's release
        layout, or a decoder's family's, the one its fields match, a differential extension and a
        low-rank adapter written as the decoder they extend; a model it cannot write is refused here,
        saying why. A decoder's every variable collection is encoded through the matching family, the
        same encoder a loaded source of the family exports through, so both write the same weights.
        Gemma 4 writes frozen or trainable layer-scalar values into HF buffers; reloading that layout
        reproduces the computation, but not which scalars were trainable.

        `tokenizer` is the vocabulary the weights were trained with, as an object or
        by name. `save` writes its files next to the weights, so the directory that
        `Pretrained.load` reads back includes its processor. `generation_config` is
        what generation_config.json records; None uses the native defaults with
        the exported model's cache mode. `layout` is the model's layout where the caller has resolved it
        already (`Pretrained.from_saved`), so it is resolved once.
        """
        from dew.interop.layouts import source_layout

        resolved = source_layout(model) if layout is None else layout
        if isinstance(resolved, Unwritable):
            raise decoder_parts.ExportRefused(
                f"{type(model).__name__} has no Hugging Face layout Dew writes: {resolved.reason}")
        return cls._of_layout(model, variables, resolved, tokenizer, generation_config)

    @classmethod
    def carrying(cls, model: nn.Module, variables: Variables, *,
                 tokenizer: str | decoders.ExportTokenizer | None = None,
                 generation_config: Mapping[str, object] | None = None,
                 layout: SourceLayout | None = None) -> PretrainedDecoder:
        """The bundle a run or a decision release holds of `model` (`Pretrained.from_saved`,
        `dew.decision.sources.PretrainedDecision.of`): a model that reads a context through cross-attention
        (`CrossAttending`) or runs a loop no layout holds (`unwritten_loop`) extends its source with what no
        family writes, so it is laid out as the model without it (`from_model`) and carries the model, a run
        starting from it reading it, its loop's parameters among them, and its export refusing it
        (`Pretrained.export`); a model no family's layout holds even so (a subclass of a decoder's class) is
        held whole in Dew's own layout (`native`), as a run's own release is; any other model is
        `from_model`'s. `layout`, the laid-out model's where the caller has resolved it already."""
        from dew.interop.layouts import source_layout
        from dew.nn.protocols import CrossAttending, Looping

        crossing = isinstance(model, CrossAttending) and model.cross_attention is not None
        laid: nn.Module = model.with_cross_attention(None) if crossing else model
        looping = layout is None and isinstance(laid, Looping) and unwritten_loop(laid) is not None
        laid = laid.with_loop(None) if looping else laid
        resolved = source_layout(laid) if layout is None else layout
        if isinstance(resolved, Unwritable):
            return cls.native(model, variables, resolved, tokenizer=tokenizer,
                              generation_config=generation_config)
        bundle = cls.from_model(laid, variables, tokenizer=tokenizer, generation_config=generation_config,
                                layout=resolved)
        return replace(bundle, model=model) if crossing or looping else bundle

    @classmethod
    def native(cls, model: nn.Module, variables: Variables, layout: Unwritable, *,
               model_config: Mapping[str, object] | None = None,
               tokenizer: str | decoders.ExportTokenizer | None = None,
               generation_config: Mapping[str, object] | None = None) -> PretrainedDecoder:
        """The bundle of `model` in Dew's own layout, which no family's layout writes (`layout`, saying why):
        the bundle a run starts from, its export refused stating the layout's reason (`_unwritten`), as a
        bundle built to be written refuses at once (`from_model`). `model_config`, the model's fields as its
        run records them, else as `model` states them (`ModelConfig.from_model`). A wrapper, or a decoder as
        its record witnesses it (`from_record`: a subclass of either is one too, kept as it is); any other
        model is refused."""
        try:
            held = (from_record(MultimodalTransformer, model) if isinstance(model, MediaWrapper)
                    else from_record(CausalTransformer, model))
        except ValueError as refused:
            raise decoder_parts.ExportRefused(
                f"{type(model).__name__} has no Hugging Face layout Dew writes: {layout.reason}") from refused
        return cls(held, variables, None, {}, None,
                   ModelConfig.from_model(model).fields if model_config is None else model_config,
                   dict(decoders.GENERATION_DEFAULTS) if generation_config is None else generation_config,
                   export_adapter=_unwritten(layout), tokenizer=tokenizer)

    @classmethod
    def _of_layout(cls, model: nn.Module, variables: Variables, layout: SourceLayout,
                   tokenizer: str | decoders.ExportTokenizer | None,
                   generation_config: Mapping[str, object] | None) -> PretrainedDecoder:
        """`from_model`'s bundle of `model` written in `layout`, its writable layout."""
        if isinstance(model, MediaWrapper):
            wrapper = from_record(MultimodalTransformer, model)
            return cls(wrapper, variables, None, layout.config, None,
                       record_fields(wrapper, MultimodalTransformer),
                       dict(decoders.GENERATION_DEFAULTS) if generation_config is None else generation_config,
                       export_adapter=lambda _, values, __: layout.tensors(values), tokenizer=tokenizer)
        decoder = from_record(CausalTransformer, model)
        # The layout's own writer reads a decoder bundle's export (`source_layout`), which encodes through
        # its family.
        return cls(decoder, variables, None, layout.config, None, record_fields(decoder, CausalTransformer),
                   {**decoders.GENERATION_DEFAULTS,
                    'use_cache': layout.config.get('use_cache', decoder.causal)}
                   if generation_config is None else generation_config,
                   export_adapter=decoders.export_decoder_weights, tokenizer=tokenizer, code=layout.code)

    def text_generation(self, *, sampling: Sampling | None = None) -> TextGeneration:
        """Build the text generation task this source describes.

        Without an override, the task runs the source's policy (`task.sampling` holds
        every common control its config sets), any transform chain the rarer controls
        need, and the strategy its config names. An explicit `sampling` replaces the
        policy and drops that chain, because the chain was built for the policy the
        caller replaced; the source's EOS and pad ids fill the ones it leaves None,
        and `num_return_sequences` still comes from the source.

        The task shares the bundle's weights and packs its decoder's projections inside
        each generation's compiled call; `dew.pipeline`'s task packs them once, after
        placing them. An adapted model whose factors are not merged keeps its
        projection paths and is not packed.
        """
        return _text_generation(self, sampling)


@dataclass(frozen=True)
class PretrainedMaskedDecoder(Pretrained):
    """A masked-diffusion decoder (LLaDA, Dream).

    It is a non-causal decoder with a mask id that generates by unmasking a whole
    response, or, where its family declares its release's walk (LLaDA2.0's
    blocks, Dream's grid), as the release does (`masked_walk`), which its task
    and an objective over it (`MaskedDiffusionObjective`) take alike.
    """

    model: CausalTransformer

    @property
    def masked_walk(self) -> decoder_parts.MaskedWalk | None:
        """The release's own walk this source generates by (`DecoderFamily.masked_walk` of its config,
        its generation config and its own code: LLaDA2.0's blocks, Dream's `origin`), or None for a
        source whose family declares none, an unregistered one among them, which unmasks the whole
        response with Dew's MDLM."""
        from dew.interop.hf_decoders import families

        family = families().get(str(self.config.get("model_type")))
        if family is None or family.masked_walk is None:
            return None
        return family.masked_walk(self.config, self.generation_config, self.code)

    def pipeline(self):
        return self.packed().text_generation()

    def text_generation(self) -> MaskedGeneration:
        """Build the masked generation task this source describes, walking as its release does where
        its family declares the walk (`masked_walk`), else refining a whole response with Dew's MDLM
        sampler (`Unmask`), not its family's own recipe.
        """
        from dew.diffusion.discrete import MDLM
        from dew.inference.tasks import MaskedSettings

        if isinstance(self.settings, MaskedSettings):
            # A saved run's own declaration, as its loader builds the task (ledger 3007).
            return self.formed(MaskedGeneration.from_settings(self.model, self.variables, self.settings,
                                                              self.text_processor))
        config, generation = self.config, self.generation_config
        mask_id = self.model.mask_token_id
        if mask_id is None:
            raise TypeError("a masked decoder generates by unmasking, and this model names no mask token")
        walk = self.masked_walk
        # The release's own walk reads its controls (Dream's `alg`, `steps` and `eps`), which a task
        # without it refuses as MDLM cannot honour them.
        audit_masked(config, generation, () if walk is None else walk.reads, mask_id)
        walked = {} if walk is None else {"solver": walk.solver, "steps": walk.steps, "block": walk.block}
        return self.formed(MaskedGeneration(self.model, self.variables,
                                MDLM(mask_id=mask_id, endpoint=None if walk is None else walk.endpoint)(),
                                self.text_processor, **walked,
                                eos_token_ids=self.eos_token_ids,
                                pad_token_id=pad_id(config, generation),
                                max_new_tokens=generation_limit(config, generation, "max_new_tokens"),
                                max_length=generation_limit(config, generation, "max_length"),
                                n=return_sequences(config, generation)))


@dataclass(frozen=True)
class PretrainedBlockDecoder(Pretrained):
    """A DiffusionGemma source, which decodes whole canvases."""

    model: DiffusionGemma
    # transformers reads its generation_config.json into
    # DiffusionGemmaGenerationConfig, which raises on any field it does not
    # declare (generation_diffusion_gemma.py, 5.16.1).
    names_tokenizer: ClassVar[bool] = False

    def pipeline(self):
        return self.packed().block_generation()

    def block_generation(self) -> BlockGeneration:
        """Build the DiffusionGemma canvas task, with the source's sampler config as its default, a
        saved run's its own declaration (`settings`)."""
        from dew.inference.tasks import BlockSettings
        from dew.interop import diffusion_gemma

        if isinstance(self.settings, BlockSettings):
            return self.formed(BlockGeneration.from_settings(self.model, self.variables, self.settings,
                                                             self.text_processor))

        return self.formed(BlockGeneration(
            self.model,
            self.variables,
            diffusion_gemma.generation_process(self.config, self.generation_config),
            self.text_processor,
            self.eos_token_ids,
            pad_id(self.config, self.generation_config),
            max_new_tokens=generation_limit(self.config, self.generation_config, "max_new_tokens"),
            max_length=generation_limit(self.config, self.generation_config, "max_length"),
            n=return_sequences(self.config, self.generation_config),
        ))


@dataclass(frozen=True, kw_only=True)
class PretrainedPipeline(Pretrained):
    """A latent diffusion pipeline: the denoiser as `model`, with its process, conditions and autoencoder.

    It also holds the policy the source samples with. It samples, fine-tunes by
    denoising and takes a low-rank adapter on its denoiser. `save` writes one
    tensor set per component, in the diffusers layout.
    """

    process: Process
    inputs: InputSpec
    autoencoder: AutoEncoder | None
    schedule: SourceSchedule
    task: SourceTask
    finish: Callable[[Mapping[str, object], jax.Array], jax.Array] | None = field(default=None, repr=False)

    def pipeline(self):
        return self.text_to_image()

    @property
    def solver(self) -> Solver:
        """The native solver its scheduler file names (`SourceSchedule.solver`)."""
        return self.schedule.solver

    @property
    def steps(self) -> int:
        """The step count its call samples with by default (`SourceTask.steps`)."""
        return self.task.steps

    @property
    def guidance(self) -> Guidance | None:
        """The guidance its call samples with by default (`SourceTask.guidance`)."""
        return self.task.guidance

    @property
    def grid(self) -> SourceGrid:
        """The sampling grid its call prepares (`SourceTask.grid`)."""
        return self.task.grid

    @property
    def grid_process(self) -> bool:
        """True: its process is its grid's training process at the grid's tokens, as `assemble` binds both
        at its size (`SourceSchedule.training_process`)."""
        return True

    def text_to_image(self) -> TextToImage:
        """Build the pipeline as a sampling task with its published policy.

        A video source's task (Wan's) samples clips of shape
        `[N, frames, height, width, 3]`.
        """
        return self.formed(TextToImage(
            self.model, self.process, self.inputs, self.variables, self.autoencoder, grid=self.grid,
            final_denoise=False, solver=self.solver, steps=self.steps, guidance=self.guidance,
            finish=self.finish, grid_process=self.grid_process))

    @property
    def _adaptable(self) -> Mapping[str, WeightLayout]:
        """The denoiser's layouts alone, the `params`-rooted ones."""
        return {name: layout for name, layout in self.layouts.items() if layout.paths[0][0] == "params"}

    def export(self, variables: Mapping[str, object] | None = None) -> Mapping[str, np.ndarray]:
        raise ValueError("a diffusion source writes one tensor set per component; save it instead")

    def save(self, directory: str | Path, *, variables: Mapping[str, object] | None = None,
             max_shard_size: int | str = MAX_SHARD_SIZE) -> None:
        """Write each component's tensors and config in the diffusers layout,
        its weights in shards of at most `max_shard_size` where they exceed it,
        the whole pipeline one generation: a save that fails at any file leaves
        the earlier pipeline at `directory` whole (`published_release`).

        An adapted bundle's factors are merged into the denoiser's kernels (PEFT's
        `merge_and_unload`), from its variables or a trainer's split of them;
        `adapter.save` writes the factors alone.
        """
        from dew.interop import diffusion
        from dew.interop.releases import published_release
        from dew.nn.backbones.layer_names import stored_layers

        self._quantization()
        self._text_encoder("a saved pipeline writes it back")
        # A stage-local fit's store, and a banked one, is read by its layers' names (`stored_layers`), a
        # bank's rows read home as they are written.
        values = stored_layers(self.model, self.variables if variables is None else variables, banks=True)
        if self.adapter is not None:
            values = self.adapter.merge(values)
        # The whole pipeline one generation, its index and configs and weights published together, as a
        # model's release is (`published_release`): staged apart and published at once, so no reader of the
        # directory finds its configs without its weights.
        published_release(directory,
                          lambda target: diffusion.save_source(self, values, target, max_shard_size))

    def _text_encoder(self, needed: str) -> None:
        """Refuse an operation the text encoder's weights take, on a pipeline
        `load_diffusion_source(text=False)` loaded without them."""
        held = self.variables.get("encoders", {})
        if any(keyword not in held for keyword in self.inputs.conditions):
            raise ValueError(f"this pipeline was loaded without its text encoder (text=False), and {needed}; "
                             "load it with its text encoder")


@dataclass(frozen=True)
class PretrainedFallback(Pretrained):
    """A causal LM run as transformers' PyTorch forward, lowered to JAX by torchax (tier 3).

    Fine-tune it like any source, `LMObjective(fallback, seq_len)`: weights placed by the model's
    tensor-parallel plan (`TorchLayout`), the parts Dew knows on Dew's kernels (`kernel_parts`), the rest
    on torchax. One on Dew's attention generates through Dew's decode cache (`text_generation`, as a
    native decoder's); one on transformers' own refuses a cache (`TorchCausalLM`).
    """

    def pipeline(self):
        return self.text_generation()

    def with_model(self, model: nn.Module, *, key: int | jax.Array) -> Self:
        """This source with `model`, which runs its torch forward (`torchax_fallback.replaced`), in place."""
        from dew.interop.torchax_fallback import replaced

        return replace(self, model=replaced(self.model, model))

    def export(self, variables: Mapping[str, object] | None = None) -> Mapping[str, np.ndarray]:
        """`Pretrained.export`, refused for a model whose release would lose its loop (`unlooped`)."""
        from dew.interop.torchax_fallback import unlooped

        unlooped(self.model)
        return super().export(variables)

    def text_generation(self, *, sampling: Sampling | None = None) -> TextGeneration:
        """The text generation task this source describes, as a native decoder's
        (`PretrainedDecoder.text_generation`)."""
        return _text_generation(self, sampling)


@dataclass(frozen=True)
class _Options:
    """What a load asks of its source, whatever kind it is (`Pretrained.load`)."""

    dtype: str
    param_dtype: str
    placed: Placing
    streaming: bool
    """Whether its leaves are translated as `SourceLeaf`s, each read as `placed` places it; without `weights`,
    views nothing reads."""
    weights: bool = True
    max_seq_len: int | None = None
    overrides: Mapping[str, object] | None = None
    text_only: bool = False
    prediction_depths: int | None = None
    packed_weights: bool = False
    dex: DifferentialExtension | None = None
    kind: type[Pretrained] = Pretrained
    """The kind of source the load was called on (`PretrainedDecoder.load`)."""

    def refuse_another(self, source: str, *kinds: type[Pretrained]) -> None:
        """Refuse `source`, which loads as one of `kinds`, where none is the kind asked for, before it reads a
        weight."""
        if not any(issubclass(found, self.kind) for found in kinds):
            raise another_kind(kinds[0], self.kind, source, "load")

    def refuse_unread(self, route: str) -> None:
        """Refuse the overrides, the packed weights and the extension on a `route` that takes none of them,
        before it reads a weight, rather than load without them."""
        unread_overrides(self.overrides, route)
        if self.packed_weights:
            raise ValueError(f"packed_weights serves the 4-bit weights of a model Dew translates; {route} "
                             "loads its weights dense")
        if self.dex is not None:
            raise TypeError(f"{route} takes no differential extension")

    def refuse_unserved(self, routed: RoutedSource,
                        headers: Callable[[], Mapping[str, unread.Stored] | None]) -> None:
        """Refuse what a source routed as `routed` states it cannot serve, before any of its weights is read:
        `refuse_unread`'s options where transformers' forward runs it, DEX on DiffusionGemma or over a layer
        or a head the decoder its config builds lacks or does not extend (`refuse_dex`), and packed weights
        where it states no quantization or quantizes an input they would round twice. Its tensors' `headers`
        (None where it has none to read) tell that, and the parts a verified decoder is assembled from."""
        match routed.route:
            case TorchRoute():
                self.refuse_unread("the transformers forward (tier 3)")
            case DiffusionGemmaRoute() if self.dex is not None:
                raise TypeError("DiffusionGemma takes no differential extension")
            case DecoderRoute(record=fields) | WrapperRoute(wrapper={"text": fields}) if self.dex is not None:
                from_record(CausalTransformer, {**fields, "dtype": self.dtype}).with_dex(self.dex)
            case VerifiedRoute(verified=verified) if self.dex is not None:
                held = headers()
                family = verified.entry(routed.config, None if held is None else held.keys())
                fields = verified.record(routed.config, family)
                from_record(CausalTransformer, {**fields, "dtype": self.dtype}).with_dex(self.dex)
        if self.packed_weights:
            codec = source_quantization(routed.config)
            if codec is None:
                raise ValueError("packed_weights serves a quantized source's 4-bit weights as their codes; "
                                 "this source states no quantization")
            if quantized_loads.rounds_inputs(codec, self.dtype) and (held := headers()) is not None:
                quantized_loads.refuse_rounded_inputs(held, codec, self.dtype)


class RecordedBundle(NamedTuple):
    """The bundle a saved run's model loads as (`recorded_bundle`), and the model as that bundle holds it."""

    kind: type[PretrainedDecoder | PretrainedMaskedDecoder | PretrainedBlockDecoder]
    decoder: CausalTransformer | MultimodalTransformer | None
    block: DiffusionGemma | None


def recorded_bundle(run: SavedRun, model: nn.Module) -> RecordedBundle:
    """The bundle a saved `run` of `model` loads as, off the run's record alone: a wrapper or a decoder as its
    record builds it (`from_record`, which witnesses the class; a subclass of either, an adapter's or a
    quantization's class over one, is one too), a masked run's its own; or a block decoder, a subclass of
    DiffusionGemma among them. Any other model is refused."""
    from dew.inference.tasks import BlockSettings, MaskedSettings

    declared = run.objective.settings
    try:
        laid = from_record(MultimodalTransformer if isinstance(model, MediaWrapper) else CausalTransformer,
                           model)
    except ValueError as unlaid:
        try:
            block = from_record(DiffusionGemma, model)
        except ValueError as error:
            raise TypeError(f"{type(model).__name__} has no maintained exported bundle layout, neither a "
                            f"decoder ({unlaid}) nor a block decoder ({error}); load diffusion runs with "
                            "TextToImage.from_run, and a release that is its model alone with dew.pipeline"
                            ) from error
        if declared is None or not issubclass(declared, BlockSettings):
            raise TypeError(f"a {type(model).__name__} run of {run.objective.__name__} records no block "
                            "process to export") from unlaid
        return RecordedBundle(PretrainedBlockDecoder, None, block)
    masked = declared is not None and issubclass(declared, MaskedSettings)
    return RecordedBundle(PretrainedMaskedDecoder if masked else PretrainedDecoder, laid, None)


def _text_generation(loaded: Pretrained, sampling: Sampling | None) -> TextGeneration:
    """The text generation task a causal source describes (`PretrainedDecoder.text_generation`): a saved
    run's from its own declaration (`settings`), as the run's loader builds it, `sampling` replacing
    its policy where given."""
    from dew.inference.tasks import TextSettings

    if isinstance(loaded.settings, TextSettings):
        task = TextGeneration.from_settings(loaded.model, loaded.variables, loaded.settings,
                                            loaded.text_processor)
        # A policy given in its place stops and pads where the run's does, where it names no ids.
        policy = None if sampling is None else sampling.with_defaults_of(task.sampling)
        return loaded.formed(task if policy is None else replace(task, sampling=policy))
    rows = return_sequences(loaded.config, loaded.generation_config)
    policy = source_decoding(loaded.config, loaded.generation_config, loaded.model, rows, sampling)
    return loaded.formed(TextGeneration(
        source_cache(loaded.config, loaded.generation_config, loaded.model),
        loaded.variables,
        loaded.text_processor,
        policy,
        max_new_tokens=generation_limit(loaded.config, loaded.generation_config, "max_new_tokens"),
        max_length=generation_limit(loaded.config, loaded.generation_config, "max_length"),
        n=rows,
    ))


def _no_language_model(name: str, kind: str) -> NoReturn:
    """Refuse `text_only` on a source of `kind`, which has no wrapper's language model to take."""
    raise ValueError(f"{name} is a {kind}, which has no wrapper's language model for text_only to take")


def _placement(mesh: MeshSpec | Mesh | None, layout: Layout | None, *, on_host: bool,
               weights: bool) -> tuple[bool, Placing]:
    """Whether a load places what it reads on `mesh` by `layout` (`Pretrained.load`), and its placement
    of a tree, a leaf at a time (`place`), by the layout as a model that places its own tree refines it
    (`_refined`), or none: refused beside `on_host`, which keeps the variables as host arrays, or a load
    without its weights, whose restore places them."""
    from dew.checkpoints import host_or_placed

    host_or_placed(on_host, mesh, layout)
    streaming = mesh is not None or layout is not None
    if streaming and not weights:
        raise ValueError("a source loaded without its weights has nothing to place; the restore that "
                         "fills it places it, so pass no mesh or layout")

    if not streaming:
        return False, _as_read

    def placed(variables: Variables, model: RefinesLayout | None = None,
               axes: Mapping[tuple[str, ...], tuple[str | None, ...]] | None = None) -> Variables:
        # A loaded tree is plain: the axes it is placed by are its model's draw's (`axes`).
        with boxed({**current_boxes(), **(axes or {})}):
            return place(variables, mesh, _refined(layout, model))

    return True, placed


def load_diffusion_source(checkpoint: str, *, dtype: str = "bfloat16", param_dtype: str = "float32",
                          revision: str | None = None,
                          size: tuple[int, ...] | None = None, variables: Variables | None = None,
                          mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None,
                          text: bool = True, text_only: bool = False,
                          prediction_depths: int | None = None,
                          modeling_overrides: Mapping[str, object] | None = None,
                          dex: DifferentialExtension | None = None,
                          packed_weights: bool = False,
                          step: int | str | None = None,
                          ema: bool | None = None, weights: bool = True) -> PretrainedPipeline | RunPipeline:
    """A published diffusion pipeline, to train from its own weights, or a saved Dew diffusion run
    (`RunPipeline`), its checkpoint at `step` with `ema` (`pinned_run`).

    `size` is the (height, width) in pixels the pipeline runs at instead of
    its own, or a video pipeline's (frames, height, width): the geometry its
    conditioning, its training shift and its sampling grid are bound to.
    Supplied `variables` are a saved tree of the same pipeline, as a run
    that fine-tuned it wrote them: the modules are built from the
    directory's metadata and bind those variables, and no weight downloads.
    Their layouts come from the source's weight headers, so `save` writes them
    back, with the tensors no leaf holds read from the source as it writes.
    `mesh` and `layout` place the weights it reads as `Pretrained.load`'s
    do, streamed one leaf at a time.

    `text=False` reads and downloads every component's weights but the text
    encoder's, which then need not share the host or the device with the
    denoiser: the conditioner is built from metadata and holds none, a call
    takes the prompts its conditioner encoded alone
    (`TextToImage.prepare(conditions=...)`), and a prompt, training or
    `save`, which read the text encoder, are refused.

    `text_only`, `prediction_depths`, `modeling_overrides`, `dex` and
    `packed_weights` read as `Pretrained.load`'s do: a pipeline has no
    wrapper's language model for `text_only` to take, its components hold no
    prediction depths, so any count keeps them all, and overrides, DEX and
    packed weights are refused.
    `weights=False` reads a published pipeline's weights' shapes alone, from its files' headers, as
    `Pretrained.load`'s does: a resumed run's start, which its checkpoint's restore fills. A saved run's
    tree is restored either way, its task built over it (`pipeline_of_run`).
    A saved run is no published pipeline: Dew writes no diffusers layout of one, so it loads as the parts
    and policy of the task its run built (`pipeline_of_run`), which a `DiffusionObjective` trains as it
    trains a pipeline. A step or EMA choice beside a pipeline is refused, as it selects nothing.
    """
    streaming = variables is None and (mesh is not None or layout is not None)
    options = _Options(
        dtype, param_dtype,
        lambda variables, model=None, axes=None: place(variables, mesh, layout) if streaming else variables,
        streaming=streaming or not weights, weights=weights, overrides=modeling_overrides,
        packed_weights=packed_weights, dex=dex)
    options.refuse_unread("a diffusion pipeline")
    if text_only:
        _no_language_model(checkpoint, "diffusion pipeline")
    run = pinned_run(checkpoint, step=step, ema=ema, mesh=mesh, layout=layout)
    if run is not None:
        stored = None if param_dtype == AUTO else param_dtype
        return pipeline_of_run(run, checkpoint, dtype=dtype, param_dtype=stored, revision=revision,
                               size=size, variables=variables, mesh=mesh,
                               layout=layout, text=text, ema=ema)
    directory = sources.snapshot(checkpoint, revision, weights=False)
    if variables is not None and not text:
        raise ValueError("supplied variables bind every component; text=False skips reading one")
    if size is not None and len(size) not in (2, 3):
        raise ValueError(f"size is (height, width) or (frames, height, width), not {size}")
    if not _is_pipeline(directory):
        raise ValueError(f"{checkpoint} is not a diffusion pipeline: it has no model_index.json, or its "
                         "config.json names the model it is")
    loaded = _pipeline_source(
        sources.SourceReference(checkpoint, None if os.path.isdir(checkpoint) else directory.name),
        directory, options, size=size, variables=variables, text=text)
    # Without its weights, their shapes alone, as `Pretrained.load`'s (`_resident`).
    return _published(loaded if weights else _resident(loaded, weights=False, streaming=False, on_host=False),
                      checkpoint, selected=False)


def _published[K: Pretrained](loaded: K, name_or_dir: str | Path, *, selected: bool) -> K:
    """`loaded` naming the Hub id it resolved (`origin`) where a reader on any machine loads the
    same weights from that id at `revision`: a Hub load of the repo's own weights. A local
    directory resolves on no other machine, and a payload a selector chose (`gguf_file`,
    `single_file`, `dduf_file`, a wrapper's language model `text_only` took) is not what a reader
    of the id alone loads, so neither names one."""
    return loaded if loaded.revision is None or selected else replace(loaded, origin=str(name_or_dir))


def _pipeline_weights(source: sources.SourceReference, root: Path, index: Mapping[str, object],
                      skipped: tuple[str, ...] = ()) -> Path:
    """The snapshot with the weights of every component `index` declares but
    `skipped`, fetched at the commit the metadata fetch returned as
    `directory`, so the weights come from that commit even if the requested
    branch moves."""
    return source.directory(source.weights(root, tuple(
        name for name in index if component_present(index, name) and name not in skipped)))


def pipeline_axes(loaded: PretrainedPipeline) -> dict[tuple[str, ...], tuple[str | None, ...]]:
    """The axes a loaded pipeline's parameters are drawn in: its denoiser's draw over its encoders'
    parameters' shapes, and each encoder's own table (`DiffusionObjective.denoiser_axes`, `tower_axes`).
    An encoder loaded without its weights (`load_diffusion_source(text=False)`) lends its draw's shapes
    (`ConditionEncoder.drawn`), so its denoiser is placed as the pipeline's that holds them: placed by
    shapes alone, its contractions summed in another order, the two walked apart (row 3709)."""
    from dew.objectives.diffusion import DiffusionObjective

    held = loaded.variables["encoders"]
    encoders = {keyword: jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype),
                                      held[keyword] if keyword in held else unboxed(encoder.drawn()))
                for keyword, encoder in loaded.inputs.encoders}
    # The objective over the pipeline as it would hold every encoder: one held without its text encoder
    # trains nothing (`DiffusionObjective`), and draws here alone.
    objective = DiffusionObjective(replace(loaded, variables={**loaded.variables, "encoders": encoders}))
    return {**objective.tower_axes(), **objective.denoiser_axes(encoders)}


def _wrapper_text_fields(config: Mapping[str, object], record: decoder_parts.WrapperFields,
                         max_seq_len: int | None) -> decoder_parts.DecoderFields:
    """Read the decoder fields a wrapper's text_config states, with the corrections
    its own family makes to them (`WRAPPER_FAMILIES`' layouts' `TextCorrection`s).

    Gemma 3 projects its logits without the causal-LM class's final tanh cap
    and attends its image spans both ways; Gemma 4 does the same on its
    sliding layers when the config asks for it; Gemma 4 Unified reads each
    vision block whole on every attention layer; Qwen3.5 splits its rotary
    into the three mrope sections its wrapper positions rows with.
    """
    config = decoders.release_view(config)
    family = config.get("model_type")
    text_config = decoders.text_scope(config)
    text_fields = record["text"].copy()
    if max_seq_len is not None:
        text_fields["max_seq_len"] = max_seq_len
    if family == "gemma3":
        text_fields["final_logit_softcap"] = None
    # What the wrapper adds to its decoder's kinds, which its writer takes back out
    # (`wrappers.uncorrected`): one declaration, both ways.
    layout = decoders.written_layout(str(family))
    if layout is not None:
        corrected(layout, text_config, text_fields)
    return text_fields


def _wrapper_model(config: Mapping[str, object], record: decoder_parts.WrapperFields,
                   language_model: CausalTransformer, *, dtype: str) -> MultimodalTransformer:
    """Build the wrapper its record describes: the decoder above, the towers and projectors it names, the
    placeholder ids its prompts carry, and its family the type it was read under (`dew._lineage.read_as`)."""
    family = _records.text(record["model_type"], "model_type")
    text_config = decoders.text_scope(config)
    audio_record = record["audio"]
    audio_projector = record["audio_projector"]
    return MultimodalTransformer(
        language_model, None if record["tower"] is None else towers.from_record(record["tower"]),
        None if record["projector"] is None else projectors.from_record(record["projector"]), family,
        record["image_token_id"], dtype=resolve_dtype(dtype),
        # A text_config that states a null pad id states none, and the
        # wrapper's own field defaults to 0 for exactly that.
        pad_token_id=_records.integer(text_config.get("pad_token_id") or 0, "pad_token_id"),
        extra_placeholder_ids=record["extra_placeholder_ids"],
        audio=None if audio_record is None else towers.from_record(audio_record),
        audio_projection=(None if audio_projector is None
                          else projectors.from_record(audio_projector)),
        audio_soft_tokens=record["audio_soft_tokens"])


def source_processor(directory: Path, config: Mapping[str, object], record: Mapping[str, object],
                      model: nn.Module, gguf_header: gguf.Header | None = None, *,
                      source: sources.SourceReference) -> Processor | None:
    """Build the host preprocessing a source ships, or None where it ships none; a GGUF file's holds its
    tokenizer (`gguf_header`).

    Prefer a complete standard tokenizer shipped beside custom code. Its files can live
    below the source, but the media processor and the recorded source stay at the root.
    """
    # A bundle may state its processing in its own config instead (MiMo-V2.6's `processor_config`).
    processor_files = config.get("processor_config") is not None or any(
        (directory / name).exists() for name in ("processor_config.json", "preprocessor_config.json"))
    # A bundle's language model alone (`text_only`) translates to a decoder's record, which reads no media.
    media = media_wrapper(config) and processor_files and "tower" in record
    standard = directory / "tokenizer-compat"
    portable = all((standard / name).is_file() for name in ("tokenizer_config.json", "tokenizer.json"))
    tokenizer_source = None
    if portable or (directory / "tokenizer_config.json").is_file() or (media and gguf_header is None):
        from dew.data.text import load_tokenizer

        tokenizer_source = (replace(source.component(standard.name), remote_code=False)
                            if portable else source)
        tokenizer = load_tokenizer(str(standard if portable else directory), local_files_only=True,
                                   trust_remote_code=tokenizer_source.remote_code)
    elif gguf_header is not None:
        tokenizer = gguf_header.tokenizer()
    else:
        return None
    if not hosts(tokenizer):
        raise TypeError(f"the tokenizer in {directory} lacks a host processor operation")
    return Processor(tokenizer, config, record if media else {}, model.vocab_size,
                     source=source if media or gguf_header is None else None,
                     directory=directory if media else None, tokenizer_source=tokenizer_source)


def load_processor(source: sources.SourceReference, model: nn.Module, *, run: str | None = None,
                   files: Mapping[str, str] | None = None) -> Processor | None:
    """Reload the original processor or its authorized copy without loading model weights."""
    from dew.data.text import held_copy

    required = (source.name, source.revision) if source.remote_code else None
    copied = held_copy(run, files, executable_for=required)
    if copied is None:
        root = sources.snapshot(source.name, source.revision, weights=False)
        if source.remote_code:
            sources.remote_code(source.name, root)
    else:
        root = Path(copied)
    directory = source.directory(root)
    description = _composite_description(directory)
    component = None if description is None else description.backbone
    if component is None:
        config = _source_config(source.name, directory, source.revision)
        # The folders' configs beside it, which its media read (`_with_folders`).
        config = _with_folders(config, source if copied is None else replace(
            source, name=copied, revision=None), root)
    else:
        config = component.config
        directory = directory / component.config_folder
    record = decoders.translate_wrapper_config(config) if media_wrapper(config) else {}
    loaded = source_processor(directory, config, record, model, source=source)
    return replace(loaded, files=files) if copied is not None and loaded is not None else loaded


def _pipeline_source(source: sources.SourceReference, root: Path, options: _Options, *,
                     single_file: str | None = None, dduf_file: str | None = None,
                     size: tuple[int, ...] | None = None, variables: Variables | None = None,
                     text: bool = True) -> PretrainedPipeline:
    """The source as the latent diffusion pipeline its directory holds (`_is_pipeline`), or its
    `single_file` converts into, or its `dduf_file` packs. A single file's conversion is kept
    only once its variables are placed too. `size`,
    supplied `variables` and `text` are a training run's (`load_diffusion_source`):
    the geometry the pipeline runs at, a saved tree a directory's components
    bind instead of downloading their weights, and whether its text encoder
    is read.
    """

    directory, commit, weights = source.directory(root), source.revision, options.weights

    def pipeline(directory: Path, stored: sources.StoredWeights | None = None) -> PretrainedPipeline:
        index = json.loads((directory / "model_index.json").read_text())
        if size is not None:
            index = {**index, "dew_height": size[-2], "dew_width": size[-1],
                     **({"dew_frames": size[0]} if len(size) == 3 else {})}
        loaded = PretrainedPipeline(processor=None, **assemble_pipeline(
            directory, index, dtype=options.dtype, param_dtype=options.param_dtype, variables=variables,
            lazy=options.streaming, text=text, stored=stored, weights=weights))
        # A pipeline placed on a mesh is placed by its denoiser's draw and its encoders' own tables, one
        # loaded without its text encoder as one loaded with it (`pipeline_axes`).
        axes = pipeline_axes(loaded) if options.streaming and weights else {}
        with boxed({**current_boxes(), **axes}):
            return replace(loaded, variables=options.placed(loaded.variables), revision=commit)

    if dduf_file is not None:
        from dew.interop import dduf
        if not weights:
            return pipeline(*dduf.metadata(source, root, dduf_file))
        return pipeline(dduf.unpacked(source.file(root, dduf_file)))
    if single_file is not None:
        from dew.interop import single_file as original
        # A repo or directory that describes the pipeline (model_index.json
        # and its component configs) is the configs, as from_single_file(config=)
        # takes; a Hub repo's are its metadata snapshot, so the weights of a
        # component the file lacks come from the repo at that commit.
        configs = directory if (directory / "model_index.json").is_file() else None
        hub = None if configs is None or commit is None else source
        if not weights:
            return pipeline(*original.metadata(source, root, single_file, configs, hub))
        with original.unpacked(source.file(root, single_file), configs, hub) as (
                converted, published):
            return replace(pipeline(converted), source=published)
    if variables is not None or not weights:
        return pipeline(directory, sources.StoredWeights(source.name, root, source.subfolder or ""))
    index = json.loads((directory / "model_index.json").read_text())
    skipped = () if text else text_components(pipeline_denoiser(directory, dtype=options.dtype).text, index)
    return pipeline(_pipeline_weights(source, root, index, skipped))


def _is_pipeline(directory: Path) -> bool:
    """Whether `directory` holds a diffusion pipeline: a model_index.json, beside no config.json that names a
    model by its `model_type`, as a decoder's that ships an index for its sampler does (DiffusionGemma)."""
    path = directory / "config.json"
    return (directory / "model_index.json").is_file() and not (
        path.is_file() and "model_type" in _records.record(json.loads(path.read_text()), "config.json"))


def _loaded_kind(reference: sources.SourceReference, directory: Path, composite: CompositeSource | None,
                 options: _Options, *, fallback: str | None, gguf_file: str | None,
                 single_file: str | None, dduf_file: str | None) -> tuple[Pretrained, bool]:
    """The source `Pretrained.load` resolved, loaded as its kind loads: a composite release, the
    transformers forward it asks for, a diffusion pipeline, or a natively translated decoder or
    wrapper; and whether it is a wrapper's language model, taken out of it."""
    # A selected GGUF file is a decoder, whatever pipeline index the repo also ships.
    pipeline = (single_file is not None or dduf_file is not None
                or (gguf_file is None and _is_pipeline(reference.directory(directory))))
    if gguf_file is not None and options.packed_weights:
        raise ValueError("packed_weights serves a quantized source's 4-bit weights as their codes; a GGUF "
                         "file's blocks are dequantized as it is read")
    if options.text_only and (pipeline or composite is not None or fallback is not None):
        _no_language_model(reference.name, "composite release" if composite is not None else
                           "model the transformers forward runs" if fallback is not None else
                           "diffusion pipeline")
    def code() -> Path | None:
        """The snapshot holding the source's own modules, which tier 2 reads where the load opted into
        running them, fetched for a loader that reads them alone: a native decoder's at its folder, a
        composite release's backbone's at its component's."""
        return sources.remote_code(reference.name, directory) if reference.remote_code else None

    if composite is not None:
        options.refuse_another(reference.name, Pretrained if composite.backbone is None else composite.kind)
        return _load_composite_source(reference, directory, composite, options,
                                      code=None if composite.backbone is None else code()), False
    if fallback is not None:
        options.refuse_another(reference.name, PretrainedFallback)
        options.refuse_unread("the transformers forward")
        return _torch_forward(reference, directory, options), False
    if pipeline:
        options.refuse_another(reference.name, PretrainedPipeline)
        options.refuse_unread("a diffusion pipeline")
        if options.max_seq_len is not None:
            raise ValueError("max_seq_len sizes a decoder's cache, and a diffusion pipeline keeps none")
        return _pipeline_source(reference, directory, options, single_file=single_file,
                                dduf_file=dduf_file), False
    remote = code()
    return _load_native_source(reference, directory, options, gguf_file=gguf_file,
                               remote=None if remote is None else reference.directory(remote))


def _torch_forward(source: sources.SourceReference, root: Path, options: _Options,
                   admission: TorchAdmission | None = None) -> PretrainedFallback:
    """The source through transformers' own forward (`dew.interop.torchax_fallback`)."""
    from dew.interop import torchax_fallback

    return torchax_fallback.load(source, root, dtype=options.dtype, param_dtype=options.param_dtype,
                                 max_seq_len=options.max_seq_len, admission=admission,
                                 weights=options.weights, placed=options.placed)


def _processor_code(directory: Path) -> Mapping[str, object]:
    """The `auto_map` entries a source's processor files name its own code by (LFM3-VL's processor and
    its image and video processors, each file's own and its components'), the files `Processor` saves
    beside a bundle (`Processor.save_pretrained`) and its tokenizer's."""
    named: dict[str, object] = {}
    for path in sorted({*directory.glob("*processor*.json"), *directory.glob("tokenizer_config.json")}):
        record = json.loads(path.read_text())
        for section in (record, *(value for value in record.values() if isinstance(value, Mapping))):
            if isinstance(section.get("auto_map"), Mapping):
                named.update(section["auto_map"])
    return named


def _kept_code(route: SourceRoute, remote: Path | None, config: Mapping[str, object],
               reference: sources.SourceReference, root: Path) -> decoder_parts.SourceCode | None:
    """The source's own code a bundle keeps for `save` (`Pretrained.code`), where its config or its
    processor's files name it (`auto_map`, `_processor_code`): in the snapshot a verification from parts
    ran it from, or, of a natively mapped source, beside the config the load read (`reference`, its
    component folder), at the metadata snapshot's commit (`root`), never run."""
    model_code = config.get("auto_map")
    auto_map = {**_processor_code(reference.directory(root)),
                **(model_code if isinstance(model_code, Mapping) else {})}
    if not auto_map:
        return None
    if isinstance(route, VerifiedRoute) and route.verified.source is not None and remote is not None:
        return decoder_parts.SourceCode(remote, None, auto_map)
    if Path(reference.name).is_dir():
        return decoder_parts.SourceCode(reference.directory(root), None, auto_map)
    return decoder_parts.SourceCode(reference.name, root.name, auto_map, folder=reference.subfolder)


def _gguf_file(source: sources.SourceReference, root: Path, name: str
               ) -> tuple[gguf.Header, Callable[[], Mapping[str, unread.Stored]]]:
    """What the GGUF file `name` of `source` states, off its header alone (`gguf.described` where only the Hub
    holds it), and its tensors' values, fetched and dequantized where they are asked for."""
    held = source.held_file(root, name)
    if held is not None:
        file = gguf.read(held)
        return file.header, file.tensors
    with source.streamed(root, name) as stream:
        header = gguf.described(stream)
    return header, lambda: gguf.read(source.file(root, name), header).tensors()


def _source_config(name_or_dir: str | Path, directory: Path, commit: str | None) -> Mapping[str, object]:
    """The decoder's config.json; refused, naming what the source ships instead, before any weight downloads
    where there is none."""
    if not (directory / "config.json").is_file():
        # A GGUF repo often ships none, and says which argument reads it.
        files = (sources.repo_files(str(name_or_dir), directory) if commit is not None else
                 {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()})
        shipped = sources.missing_weights(str(name_or_dir), files)
        raise FileNotFoundError(f"{name_or_dir} has no config.json, which says what model its weights "
                                f"are; {shipped}")
    with open(directory / "config.json") as handle:
        return _records.record(json.load(handle), "config.json")


def _folders(config: Mapping[str, object]) -> tuple[str, ...]:
    """The folders of a bundle whose media read their own config and weights
    (`DecoderFamily.wrapper_folders`); none for any other source."""
    family = config.get("model_type")
    return decoders.family_entry(family).wrapper_folders if decoders.bundles(config) and isinstance(
        family, str) else ()


def _with_folders(config: Mapping[str, object], source: sources.SourceReference,
                  root: Path) -> Mapping[str, object]:
    """`config` with each of its bundle's folders' configs beside its own (`_folders`), under
    `decoder_parts.folder_config`, as the source keeps them; a folder the source lacks adds none, for its
    family to refuse the media that read it."""
    folded = dict(config)
    for folder in _folders(config):
        path = source.component(folder).optional_file(root, "config.json")
        if path is not None:
            folded[decoder_parts.folder_config(folder)] = _records.record(json.loads(path.read_text()),
                                                                          f"{folder}/config.json")
    return folded


def _with_folder_tensors(tensors: Mapping[str, unread.Stored], config: Mapping[str, object],
                         source: sources.SourceReference, root: Path, *, weights: bool
                         ) -> Mapping[str, unread.Stored]:
    """`tensors` with each of the bundle's folders' (`_folders`) whose config the source holds
    (`_with_folders`) under `decoder_parts.folder_name`, read as the load reads the source's own: whole,
    or by their headers alone without its weights."""
    held = dict(tensors)
    for folder in (folder for folder in _folders(config) if decoder_parts.folder_config(folder) in config):
        part = source.component(folder)
        stored = (sources.load_shards(part.directory(part.weights(root))) if weights
                  else sources.stored_tensors(part, root) or {})
        held.update({decoder_parts.folder_name(folder, name): tensor for name, tensor in stored.items()})
    return held


def _folder_part(tensors: Mapping[str, np.ndarray], prefix: str) -> Mapping[str, np.ndarray]:
    """The tensors named under `prefix`, the prefix off, each built as `tensors` builds it; the empty
    prefix with no folder's name (`_folders`) keeps the rest, the root's."""
    specs = tensor_specs(tensors)
    names = {name.removeprefix(prefix): name for name in specs
             if (name.startswith(prefix) if prefix else "/" not in name)}
    return LazyTensors({local: specs[name] for local, name in names.items()},
                       lambda local: tensors[names[local]])


def _language_model_tensors(tensors: Mapping[str, unread.Stored], record: decoder_parts.WrapperFields
                            ) -> Mapping[str, unread.Stored]:
    """A wrapper's language model's tensors under its text family's names
    (`decoders.language_model_names`), each read only when the translation reads it; the media
    towers' are neither among them nor read."""
    names = decoders.language_model_names(tensors, tensors.__getitem__, record)
    specs = tensor_specs(tensors)
    return LazyTensors({local: specs[name] for local, name in names.items()},
                       lambda local: tensors[names[local]])


class _Built(NamedTuple):
    """A decoder source built and bound: the model, its variables, the
    record it was translated to, what it was built from, the source
    tensors' bindings and the ones none binds, and the encoder `export`
    writes through where the bindings do not (`Pretrained.export_adapter`)."""

    model: nn.Module
    variables: Variables
    record: Mapping[str, object]
    built: Mapping[str, object]
    layouts: tuple[WeightLayout, ...]
    retained: dict[str, unread.Stored]
    export_adapter: Callable[..., Mapping[str, np.ndarray]] | None = None
    # The axes `model` draws each parameter in (`decoder_parts.decoder_axes`), read off the draw its tree
    # was checked against where one was: the table its bundle is placed by.
    axes: Mapping[tuple[str, ...], tuple[str | None, ...]] | None = None
    # Packed release-tensor stacking declarations from the resolved family's `restacked` (`with_banks`).
    stacks: Mapping[str, decoder_parts.Stacked] | None = None


def _wrapper_source(config: Mapping[str, object], record: decoder_parts.WrapperFields,
                    tensors: Mapping[str, unread.Stored], directory: Path, options: _Options,
                    checked: decoders.Checked) -> _Built:
    """A multimodal wrapper, `record` its translated config: the decoder under its text_config and the
    towers beside it; `checked` the spellings the load checked equal before decoding."""
    text_fields = _wrapper_text_fields(config, record, options.max_seq_len)
    parts, language, media, names = decoders.read_wrapper(
        tensors, record, param_dtype=options.param_dtype, lazy=options.streaming, checked=checked)
    for fields in (text_fields, record['text']):
        decoders.held_depths(fields, parts["language_model"]["params"])
    text = NativeFields(CausalTransformer, {**text_fields, "dtype": options.dtype})
    wrapper: decoder_parts.WrapperFields = {**record, "text": text}
    language_model = from_record(CausalTransformer, wrapper["text"])
    model = _wrapper_model(config, record, language_model, dtype=options.dtype)
    variables = native_variables({**parts, "language_model": decoders.with_constants(
        parts["language_model"], record["text"], directory)})
    # Every component the record builds holds every leaf it computes with: a tower, projector or
    # prediction-depth tensor the checkpoint lacks is refused here, as a decoder's is.
    axes = decoder_parts.check_decoder_tree(variables, model)
    layouts, retained = wrapper_layouts(tensors, record, language, media, names)
    entry = decoders.family_entry(record["text_model_type"])
    export_adapter = None
    # Each local name's every wrapper spelling the source stores (`wrapper_route`): `unprepare` writes it back
    # under each, a checked alias (a head stored twice) as well as the name, and a packed bank is held under
    # the spelling it came by (`with_banks`).
    spelled: dict[str, tuple[str, ...]] = {}
    for name, held in names.items():
        spelled[held] = (*spelled.get(held, ()), name)
    if entry.unprepare is not None:
        local = {reading.name for reading in language}
        tower = record["tower"]
        layout = None if tower is None else tower_layout(
            _records.text(_records.record(tower, "tower")["class"], "tower class"))
        export_adapter = partial(unprepared_export, entry.unprepare, wrapper["text"], layouts, retained,
                                 local, spelled, None if layout is None else layout.written_back, None)
    stacks = (None if entry.restacked is None else
              {source: stack for stack in entry.restacked.stacks(wrapper["text"])
               for source in spelled.get(stack.name, (stack.name,))})
    return _Built(model, variables, record, wrapper, layouts, retained, export_adapter, axes=axes,
                  stacks=stacks)


def _spelled_source_weights(spelling: Mapping[str, str], model: CausalTransformer,
                            variables: Mapping[str, object], config: Mapping[str, object]
                            ) -> Mapping[str, np.ndarray]:
    """`decoders.export_decoder_weights` under the source's own names: `spelling` maps each name the
    family's encoder writes to the one the source stored it under (`DecoderFamily.spelling`); each tensor
    built as it is read, as the encoder's table builds it."""
    written = decoders.export_decoder_weights(model, variables, config)
    named = {spelling.get(name, name): name for name in written}
    specs = tensor_specs(written)
    return LazyTensors({stored: specs[name] for stored, name in named.items()},
                       lambda stored: written[named[stored]])


def _decoder_source(config: Mapping[str, object], tensors: Mapping[str, unread.Stored], directory: Path,
                    route: DecoderRoute | VerifiedRoute, options: _Options, checked: decoders.Checked, *,
                    quantized: bool) -> _Built:
    """A decoder of a registered family, or of one it was verified as (tier 2), as `route` read it.
    `quantized` says the source ships weights in a quantization format; `checked` names the
    spellings the load checked equal before decoding."""
    match route:
        case DecoderRoute(record=translated):
            verified = None
            # The route's record is its own; this load edits a copy of it.
            record = NativeFields(CausalTransformer, translated)
            # translate_config refused every model_type but a registered family's name.
            family = _records.text(config.get("model_type"), "model_type")
        case VerifiedRoute(verified=verified):
            family = verified.entry(config, tensors.keys())
            record = verified.translate(config, tensors, family)
    if options.max_seq_len is not None:
        record["max_seq_len"] = options.max_seq_len
    # A bundle's language model alone (`text_only`) reads its decoder's tensors under the bundle's names, and
    # retains its media's by name, unread (`decoders.bundle_media`).
    media = decoders.bundle_media(config, tensors.keys()) if decoders.bundles(config) else frozenset()
    held = tensors
    if media:
        specs = tensor_specs(tensors)
        tensors = LazyTensors(
            {name: spec for name, spec in specs.items() if name not in media}, tensors.__getitem__)
    read, readings = decoders.read_decoder(tensors, record, family, param_dtype=options.param_dtype,
                                           lazy=options.streaming, checked=checked)
    variables = decoders.with_constants(read, record, directory)
    decoders.held_depths(record, variables["params"])
    built = {**record, "dtype": options.dtype}
    model = from_record(CausalTransformer, built)
    axes = decoder_parts.check_decoder_tree(variables, model)
    # The bindings are what an adapter loader resolves source names through
    # and what a quantized source is written back through, so a
    # derived-export family binds too; `save` picks its writer by
    # preserve_source_layout and quantization, not by whether bindings exist.
    # A family whose tensors are rewritten before the path map reads them
    # (GPT-2's and GPT-NeoX's prepare), or whose names a checkpoint may spell
    # otherwise (a bare GPT2Model's or ModernBertModel's, `DecoderFamily.spelling`),
    # has no raw-name bindings.
    entry = decoders.family_entry(family)
    layouts, retained = ((), {})
    if entry.preserve_source_layout or (entry.prepare is decoder_parts.DecoderFamily.prepare
                                        and entry.spelling is decoder_parts.as_stored):
        layouts, retained = decoder_parts.decoder_layouts(readings, record, entry)
    if media:
        retained = {**retained, **{name: held[name] for name in sorted(media)}}
    export_adapter = None
    if entry.unprepare is not None:
        # A bundle's language model alone checks its retained towers' sections against its load's.
        export_adapter = partial(unprepared_export, entry.unprepare, built, layouts, retained,
                                 {layout.name for layout in layouts} | set(retained), {}, None,
                                 bundle_media_sections(config) if media else None)
    elif verified is None and not entry.preserve_source_layout:
        # The family's own encoder, the inverse `PretrainedDecoder.from_model` writes
        # through too. A quantized source keeps its packed format by going back
        # over its source names (`weight_layouts`) where it binds them; a family
        # whose `prepare` rewrites its tensors first (GPT-2, GPT-J, GPT-NeoX)
        # binds none, and its encoder undoes that rewrite, under the source's own
        # names (`DecoderFamily.spelling`), before the format encodes the weights
        # again (`export`).
        if not quantized:
            export_adapter = decoders.export_decoder_weights
        elif not layouts:
            export_adapter = partial(_spelled_source_weights, {
                entry.spelling(name): name for name in tensors if entry.spelling(name) != name})
    stacks = (None if entry.restacked is None else
              {stack.name: stack for stack in entry.restacked.stacks(record)})
    return _Built(model, variables, record, built, layouts, retained, export_adapter, axes, stacks)


def _extended[Loaded: Pretrained](loaded: Loaded, options: _Options) -> Loaded:
    """`loaded` with DEX attached where a load names it (`Pretrained.with_dex`), drawn from key 0, its
    parameters placed as the load places the source's, before the load's residency."""
    return loaded if options.dex is None else loaded.with_dex(options.dex, key=0).map_variables(
        options.placed)


def _unwritten(layout: Unwritable) -> Callable[..., Mapping[str, np.ndarray]]:
    """The export of a source held in Dew's own layout because no family's writes it (`layout`): refused,
    stating why, as a bundle of it is refused at once where one is built to be written
    (`PretrainedDecoder.from_model`)."""
    def refused(*_) -> Mapping[str, np.ndarray]:
        raise decoder_parts.ExportRefused(
            f"no Hugging Face layout Dew writes holds this model: {layout.reason}")
    return refused


def _within(name: str, layers: frozenset[int]) -> bool:
    """Whether the layer module `name` (`layers_3`, a scanned run's `layers_3_7`) runs only `layers`."""
    run = group_layers(name)
    return run is not None and all(index in layers for index in run)


def _resident[Loaded: Pretrained](loaded: Loaded, *, weights: bool, streaming: bool, on_host: bool) -> Loaded:
    """`loaded`'s variables as the load asked for them: their shapes and dtypes alone without its
    weights, host arrays where it keeps them on the host, else on JAX's default device unless the
    load placed them as it streamed them. A composite applies each to every component."""
    if not weights:
        return loaded.map_variables(lambda tree: jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), tree))
    if on_host:
        return loaded.map_variables(lambda tree: jax.tree.map(np.asarray, tree))
    return loaded if streaming else loaded.map_variables(on_default_device)


def _selected_payload(fallback: str | None, **files: str | None) -> list[str]:
    """The payload `files` `Pretrained.load` was given by name (`gguf_file`, `single_file`,
    `dduf_file`), refusing more than one, a fallback beside any, and a fallback no loader is."""
    if fallback not in (None, "torchax"):
        raise ValueError(f"fallback={fallback!r} names no loader; the one fallback is 'torchax', "
                         "tier 3 through transformers' PyTorch forward")
    selected = [name for name, given in files.items() if given is not None]
    if len(selected) > 1:
        raise ValueError(f"{' and '.join(selected)} each name the whole payload to load; pass one")
    if fallback is not None and selected:
        raise ValueError(f"fallback='torchax' builds the transformers model the repo's config.json "
                         f"and weights describe, and {' and '.join(selected)} selects another payload; "
                         "load it without fallback")
    return selected


def _load_settings(precision: Numerics | str | None, dtype: DTypeLike | None,
                   param_dtype: DTypeLike | Literal["auto"] | None, prediction_depths: int | None
                   ) -> Numerics | None:
    """A load's numerics, where `precision` names them, whose dtypes another dtype stated beside them
    would contradict (`Pretrained.load`); `prediction_depths` is refused where it is no count of
    depths."""
    if prediction_depths is not None and (isinstance(prediction_depths, bool) or prediction_depths < 0):
        raise ValueError(f"prediction_depths keeps the first that many depths, 0 or more, not "
                         f"{prediction_depths!r}")
    numerics = None if precision is None else numerics_of(precision)
    if numerics is not None and (dtype is not None or param_dtype is not None):
        raise ValueError("precision sets a load's dtype and param_dtype; pass the numerics or the dtypes, "
                         "not both")
    return numerics


def _source_metadata(requested: sources.SourceReference, selected: list, fallback: str | None,
                     overrides: Mapping[str, object] | None
                     ) -> tuple[Path, sources.SourceReference, CompositeSource | None]:
    """Resolve one metadata snapshot of `requested` before any component's weights are read: the
    snapshot, the reference pinned to its commit (none for a local directory), and the composite
    release its selected folder describes under the load's `overrides`. Explicit payload/fallback
    selections take precedence over composite metadata."""
    directory = sources.snapshot(requested.name, requested.revision, weights=False)
    commit = None if os.path.isdir(requested.name) else directory.name
    reference = replace(requested, revision=commit, subfolder=requested.subfolder or None)
    composite = (None if selected or fallback is not None
                 else _composite_description(reference.directory(directory), overrides))
    return directory, reference, composite


def _composite_description(directory: Path,
                           overrides: Mapping[str, object] | None = None) -> CompositeSource | None:
    """A registered composite's metadata under the load's `overrides`, without reading or placing its
    weights."""
    from dew.registry import source_kinds

    for provider in source_kinds.values():
        description = provider.describe(directory, overrides)
        if description is not None:
            return description
    return None


def _load_composite_source(source: sources.SourceReference, root: Path, description: CompositeSource,
                           options: _Options, *, code: Path | None) -> Pretrained:
    """Materialize the described components through the native backbone and tensor-map owners.
    All Hub paths remain relative to the resolved snapshot root, including a selected subfolder. `code`
    is the snapshot holding the source's own modules where the load runs them (`trust_remote_code`),
    which the backbone's route and load read at its component's folder, as a decoder alone reads its."""
    from dew.interop.streaming import materialize
    from dew.interop.weights import record_layouts

    component = description.backbone
    head_source = description.head
    directory = source.directory(root)
    backbone = None
    shared: Mapping[str, unread.Stored] = {}
    if component is not None:
        pinned = source.component(component.config_folder)
        remote = None if code is None else pinned.directory(code)
        routed = routed_source(component.config, remote=remote, pinned=pinned, text_only=False,
                               overrides=options.overrides, prediction_depths=options.prediction_depths)
        weight_source = source.component(component.weights_folder)

        config_root = root

        @functools.cache
        def stored() -> Mapping[str, unread.Stored] | None:
            return sources.stored_tensors(weight_source, config_root)

        @functools.cache
        def headers() -> Mapping[str, unread.Stored] | None:
            held = stored()
            return None if held is None else _routed_tensors(component.own_tensors(held), component.config,
                                                             routed, pinned, config_root, options,
                                                             weights=False)

        options.refuse_unserved(routed, headers)
        forwarded = isinstance(routed.route, TorchRoute)
        reads_shared = not forwarded or bool(head_source.weight_file is None and component.tensor_prefix)
        own = None
        if not options.weights and reads_shared and (listed := stored()) is not None:
            shared, reads_shared = listed, False
            own = None if forwarded else headers()
        if options.weights or reads_shared:
            root = weight_source.weights(root)
            directory = source.directory(root)
            if source.revision is not None:
                source = replace(source, revision=root.name)
            if reads_shared:
                shared = sources.load_shards(weight_source.directory(root))
                if not forwarded:
                    own = _routed_tensors(component.own_tensors(shared), component.config, routed,
                                          source.component(component.config_folder), root, options,
                                          weights=options.weights)
        backbone, _ = _load_native_source(
            source, root, options, component=component, tensors=own,
            remote=remote, routed=routed, config_root=config_root)
    else:
        options.refuse_unread("a release without a native backbone")
    missing = False
    if head_source.weight_file is None:
        head_tensors = {} if component is None else component.other_tensors(shared)
    elif not options.weights:
        stored_head = source.stored_file(
            root, head_source.weight_file, optional=head_source.initialize is not None
        )
        missing = stored_head is None
        head_tensors = {} if stored_head is None else stored_head
    else:
        path = (source.file(root, head_source.weight_file) if head_source.initialize is None
                else source.optional_file(root, head_source.weight_file))
        missing = path is None
        head_tensors = {} if path is None else sources.tensor_file(path)
    head = head_source.build(backbone, options.dtype,
                             shapes=None if missing else {name: unread.held(tensor).shape
                                                          for name, tensor in head_tensors.items()})
    if missing:
        if backbone is None or head_source.initialize is None:
            raise ValueError("initializing a missing readout requires its backbone and initializer")
        initialize = head_source.initialize

        def drawn(variables):
            initialized = initialize(head, replace(backbone, variables=variables))
            return jax.tree_util.tree_map_with_path(
                lambda path, leaf: leaf.astype(checkpoint_dtype(
                    np.dtype(leaf.dtype), options.param_dtype,
                    path=tuple(jax.tree_util.keystr((key,), simple=True) for key in path))), initialized)

        if options.weights:
            variables = drawn(backbone.variables)
        else:
            shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
                                   backbone.variables)
            variables = jax.eval_shape(drawn, shapes)
    else:
        params, _ = record_layouts("", decoder_parts.split_packed(head_tensors, head_source.packed),
                                   head_source.path, (), param_dtype=options.param_dtype, lazy=True)
        if head_source.reshape is not None:
            params = head_source.reshape(head, params)
        if options.weights and not options.streaming:
            params = materialize(params)
        variables = {"params": params}
    if backbone is None:
        # A readout released alone reads no backbone to draw it over: placed by its shapes alone.
        return Pretrained(head, options.placed(variables), None, {}, directory,
                          record_fields(head, type(head)), revision=source.revision)
    return description.bundle(backbone, head,
                              options.placed(variables, axes=head_source.axes(head, backbone)), directory,
                              description.tokenizer_folder, **description.fields)


class _Translated(NamedTuple):
    """A native source translated (`_translated`): its model bound, and what `save` needs to write a
    quantized source back (`_decoded`)."""

    built: _Built
    quantized: Mapping[str, QuantizedWeight]
    scale_dtype: str | None


def _translated(config: Mapping[str, object],
                route: DecoderRoute | WrapperRoute | DiffusionGemmaRoute | VerifiedRoute,
                tensors: Mapping[str, unread.Stored], directory: Path, options: _Options) -> _Translated:
    """`config`'s native model and variables over `tensors`, as `route` reads them: a quantized source's
    weights decoded, or its 4-bit weights held packed (`packed_weights`, `quantized_loads.packed_banks`),
    the decoder, media wrapper or DiffusionGemma translated and checked against its tree, and any stored
    input scales bound. No processor, generation config or bundle is built."""
    banks: dict[str, NvFp4] = {}
    packed: tuple[dict[str, QuantizedWeight], str | None] | None = None
    aliases: tuple[tuple[str, str], ...] | None = None
    given, param_dtype, reading = tensors, options.param_dtype, options
    # The source's quantization, resolved once for every reader of it below.
    codec = source_quantization(config)
    if options.packed_weights:
        assert codec is not None, "a load asks that its source is quantized first (`refuse_unserved`)"
        quantized_loads.refuse_rounded_inputs(tensors, codec, options.dtype)
        packing, banks, compared = quantized_loads.packed_banks(tensors, codec)
        # Every spelling of a weight checked equal on the source's values, a packed one's and a dense
        # alias's alike, before the banks' unread leaves take their places (`source_aliases`).
        aliases = source_aliases(tensors, config, codec, media=isinstance(route, WrapperRoute),
                                 packed=compared)
        tensors = packing
        # Its leaves translated as views read when placed, as a streaming load's: the banks' unread leaves
        # are replaced before any is read (`quantized_loads.with_banks`), the rest read below where the
        # load places none.
        reading = replace(options, streaming=options.streaming or bool(banks))
        # The banks are the source's quantized weights, written back as stored, on their codec's grid,
        # served packed, undecoded.
        packed = (weight_records(codec, given, banks, None), codec.scale_dtype(given)) if banks else None
    tensors, quantized, scale_dtype, checked = decoded_weights(
        tensors, config, codec, declared_dtype(config, tensors) if param_dtype == AUTO else param_dtype,
        media=isinstance(route, WrapperRoute), aliases=aliases)
    if packed is not None:
        quantized, scale_dtype = {**quantized, **packed[0]}, packed[1]
    grid = stored_grid(quantized)
    match route:
        case DiffusionGemmaRoute():
            from dew.interop import diffusion_gemma

            model = diffusion_gemma.build(config, dtype=options.dtype, max_seq_len=options.max_seq_len)
            # The vision layouts are the export's alone: the bundle's own are derived from its tree, as
            # every adapter (LoRA's projections) reads them.
            variables, vision = diffusion_gemma.translate_weights(
                tensors, config, param_dtype=param_dtype, lazy=reading.streaming, checked=checked)
            built = _Built(model, variables, config, {**config, "dtype": options.dtype}, (), {},
                           partial(diffusion_gemma.export_weights, vision=vision))
        case WrapperRoute(wrapper=wrapper):
            built = _wrapper_source(config, wrapper, tensors, directory, reading, checked)
        case DecoderRoute() | VerifiedRoute():
            built = _decoder_source(config, tensors, directory, route, reading, checked,
                                    quantized=codec is not None)
    model, variables = quantized_loads.input_quantization(built.model, built.variables, built.layouts, codec,
                                                          grid)
    variables = quantized_loads.with_banks(variables, built.layouts, banks, stacks=built.stacks)
    if banks and not options.streaming:
        from dew.interop.streaming import SourceLeaf

        variables = jax.tree.map(lambda leaf: leaf.read() if isinstance(leaf, SourceLeaf) else leaf,
                                 variables, is_leaf=lambda leaf: isinstance(leaf, NvFp4))
    # A model the source's input scales changed holds none of the checked draw's axes: a bundle draws them.
    axes = built.axes if model is built.model else None
    return _Translated(built._replace(model=model, variables=variables, axes=axes), quantized, scale_dtype)


def _with_loop(translated: _Translated, stated: Mapping[str, object], tensors: Mapping[str, unread.Stored],
               release: Mapping[str, object], dtype: str) -> _Translated:
    """`translated`, the decoder a residual-read loop repeats, running the loop its release's `stated`
    section states, the loop's own parameters read from the release's `tensors` in `dtype`
    (`loop_release.read`), its axes the looped model's own."""
    built = translated.built
    decoder = loop_release.decoder_of(built.model)
    model = loop_release.with_decoder(built.model,
                                      decoder.clone(loop=loop_release.looped(stated, decoder.norm_eps)))
    at = loop_release.prefix(release)
    held = {name: tensors[name] for name in loop_release.loop_tensors(tensors, at)}
    params = built.variables["params"]
    own = loop_release.read(held, at, loop_release.decoder_params(built.model, params), dtype)
    variables = {**built.variables, "params": loop_release.with_decoder_params(built.model, params, own)}
    return translated._replace(built=built._replace(model=model, variables=variables, axes=None))


def native_backbone(directory: str | Path, *, param_dtype: str) -> tuple[Mapping[str, object], Variables]:
    """The native backbone a local source holds, its config and variables, every leaf a `SourceLeaf`
    that reads its tensor from the read-only memory-mapped safetensors only when it is read: a decoder,
    a media wrapper around one, or the backbone a release with a separately stored readout describes,
    translated and checked as `Pretrained.load` translates it, with no processor, generation config or
    bundle. Its route is a lazy one (`lazy_route`); a source without safetensors weights is refused
    before any translation. `param_dtype` is a dtype name or 'auto'."""
    from dew.interop.safetensors_io import read_weights

    folder = Path(directory)
    description = _composite_description(folder)
    component = (NativeComponent(_source_config(str(folder), folder, None)) if description is None
                 else description.backbone)
    if component is None:
        raise ValueError(f"{folder} holds a standalone readout and no native backbone")
    translated = _translated(component.config, lazy_route(component.config),
                             component.own_tensors(read_weights(folder / component.weights_folder)), folder,
                             _Options("float32", param_dtype, _as_read, streaming=True))
    return component.config, translated.built.variables


def _kept_tensors(tensors: Mapping[str, unread.Stored], config: Mapping[str, object], route: SourceRoute,
                  kept: int) -> Mapping[str, unread.Stored]:
    """`tensors` without those of the prediction depths past the first `kept`, none read: the depth of
    each as its family places it (`decoders.source_depth`), a decoder's by its route's record, a
    wrapper's language model's through the wrapper's names."""
    match route:
        case DecoderRoute(record=record):
            depth = decoders.source_depths(record, _records.text(config.get("model_type"), "model_type"))
        case WrapperRoute(wrapper=wrapper):
            depth = decoders.wrapper_source_depths(wrapper)
        case VerifiedRoute(verified=verified):
            # The record alone: the names checked are the kept ones, which the load translates.
            family = verified.entry(config, tensors.keys())
            depth = decoders.source_depths(verified.record(config, family), family)
        case _:
            return tensors
    specs = tensor_specs(tensors)
    kept_specs = {name: spec for name, spec in specs.items() if (held := depth(name)) is None or held < kept}
    return LazyTensors(kept_specs, tensors.__getitem__)


def _routed_tensors(tensors: Mapping[str, unread.Stored], stated: Mapping[str, object], routed: RoutedSource,
                    configured: sources.SourceReference, root: Path, options: _Options, *,
                    weights: bool) -> Mapping[str, unread.Stored]:
    """`tensors`, those of a native source whose own config is `stated`, as `routed`'s translation reads
    them, each file beside them read whole or, without `weights`, by its header alone: its sidecars' and a
    bundle's folders' among them (`configured`'s), none of a prediction depth the load discards, and a
    wrapper's language model's alone, under its text family's names, where that is taken alone."""
    config, route, language = routed.config, routed.route, routed.language
    if routed.loop is not None:
        # The loop's own tensors read apart (`_with_loop`): its decoder's family reads the decoder it repeats.
        own = loop_release.loop_tensors(tensors, loop_release.prefix(stated))
        tensors = {name: held for name, held in tensors.items() if name not in own}
    if mamba2.is_mamba_ssm(stated):
        tensors = mamba2.tensors_from_mamba_ssm(tensors)
    tensors = sources.with_sidecars(tensors, decoders.sidecars(config), configured, root, weights=weights)
    if language is None and (isinstance(route, WrapperRoute) or decoders.bundles(config)):
        # A bundle's folders' tensors, read whole or, its language model alone, retained by name.
        tensors = _with_folder_tensors(tensors, config, configured, root, weights=weights)
    if options.prediction_depths is not None:
        # Before a wrapper's language model is taken out of it, by the wrapper's own names: a discarded
        # depth's spellings are neither read nor compared (`_language_model_tensors`).
        held = route if language is None else WrapperRoute(language)
        tensors = _kept_tensors(tensors, config, held, options.prediction_depths)
    return tensors if language is None else _language_model_tensors(tensors, language)


def _load_native_source(source: sources.SourceReference, root: Path, options: _Options, *,
                        gguf_file: str | None = None, component: NativeComponent | None = None,
                        tensors: Mapping[str, unread.Stored] | None = None,
                        remote: Path | None = None, routed: RoutedSource | None = None,
                        config_root: Path | None = None) -> tuple[Pretrained, bool]:
    """Decode native source weights and bind their processors and export layout, and whether the
    bundle is a wrapper's language model taken alone (`text_only`). `remote` is the source's own code
    where the load runs it. `routed` is the route a caller decided for this config already
    (`routed_source`), a composite's for its backbone before reading its weights, which the load takes
    rather than route the config, and verify its code, again.
    `tensors` are its tensors as that route's translation reads them (`_routed_tensors`), where the caller
    read them. `config_root` is the snapshot the source's config was read from, which pins its own code
    (`_kept_code`): a composite's, before its weights resolve; `root` where None.

    Diffusers pipelines and the explicit torchax fallback have already taken
    their own routes; this boundary handles native decoders and media wrappers,
    and hands an unregistered causal LM tier 3 runs (`TorchRoute`) to it.
    """
    name_or_dir, commit = source.name, source.revision
    # Before any weights resolve: a conversion's snapshot may be another commit than the config's.
    config_root = root if config_root is None else config_root
    directory = source.directory(root)
    gguf_header = payload = None
    # The config's own folder, where a source keeps the code it names (`_kept_code`).
    configured = source if component is None else source.component(component.config_folder)
    if component is not None:
        config = component.config
        directory = configured.directory(root)
    elif gguf_file is not None:
        gguf_header, payload = _gguf_file(source, root, gguf_file)
        config = gguf_header.config
    else:
        config = _source_config(name_or_dir, directory, commit)
    stated, family = config, config.get("model_type")

    @functools.cache
    def stored() -> Mapping[str, unread.Stored] | None:
        # Read once, by the refusals and by a load of shapes alone.
        return sources.stored_tensors(source, root) if gguf_header is None else gguf_header.shapes()

    if routed is None:
        def inventory() -> Collection[str] | None:
            held = stored()
            return None if held is None else held.keys()

        routed = routed_source(config, remote=remote, pinned=source, text_only=options.text_only,
                               overrides=options.overrides, prediction_depths=options.prediction_depths,
                               inventory=inventory, folders=lambda raw: _with_folders(raw, configured, root))
        options.refuse_another(name_or_dir, *_routed_kinds(routed.route))
    chosen = routed

    @functools.cache
    def headers() -> Mapping[str, unread.Stored] | None:
        held = stored()
        return None if held is None else _routed_tensors(held, stated, chosen, configured, root, options,
                                                         weights=False)

    if component is None:
        # A composite refused its backbone's before it read a tensor (`_load_composite_source`).
        options.refuse_unserved(chosen, headers)
    config, route, language, released, stated_loop = chosen
    if isinstance(route, TorchRoute):
        return _torch_forward(configured, root, options, route.admitted), False
    raw = tensors
    if tensors is None and not options.weights:
        tensors, raw = headers(), stored()
    if tensors is None:
        if payload is not None:
            read = payload()
        else:
            root = source.weights(root)
            directory = source.directory(root)
            read = sources.load_shards(directory)
        tensors, raw = _routed_tensors(read, stated, chosen, configured, root, options,
                                       weights=options.weights), read
    translated = _translated(config, route, tensors, directory, options)
    if stated_loop is not None:
        translated = _with_loop(translated, stated_loop, {} if raw is None else raw, stated,
                                declared_dtype(config, tensors) if options.param_dtype == AUTO
                                else options.param_dtype)
    model, variables, record, built, layouts, retained, export_adapter, drawn, _ = translated.built
    quantized, scale_dtype = translated[1:]
    resolved_commit = commit
    if component is None and commit is not None:
        resolved_commit = root.name
    source = replace(source, revision=resolved_commit)
    processor = source_processor(directory, config, record, model, gguf_header, source=source)
    generation_config = read_generation_config(directory)

    # Dew's byte vocabulary has no files: an export names it in
    # generation_config.json, and the name is the whole record of it.
    named = generation_config.get("tokenizer_name") if processor is None else None

    def bundle[K: Pretrained](kind: type[K]) -> K:
        # The checked draw's axes, or, where no draw checked this model's tree, its own.
        table = decoder_parts.decoder_axes(model) if drawn is None else drawn
        axes = quantized_loads.bank_axes(table, variables)
        return kind(model, options.placed(variables, axes=axes),
                    processor, config,
                    directory, built, generation_config,
                    layouts, retained, export_adapter, quantized=quantized, quantized_scale_dtype=scale_dtype,
                    # The weights' commit: a pickle repo's may be its conversion's.
                    revision=resolved_commit,
                    tokenizer="byte" if named == "byte" else None,
                    code=_kept_code(route, remote, config, configured, config_root), released=released)

    if family == "diffusion_gemma":
        return bundle(PretrainedBlockDecoder), False
    return bundle(decoder_kind(record)), language is not None


def decoder_kind(record: Mapping[str, object]) -> type[PretrainedMaskedDecoder] | type[PretrainedDecoder]:
    """The kind a translated decoder's `record` loads as. The masked-diffusion families' attend both ways and
    reserve a mask id to denoise; a wrapper's nests its decoder's."""
    masked = record.get("causal") is False and record.get("mask_token_id") is not None
    return PretrainedMaskedDecoder if masked else PretrainedDecoder


def _routed_kinds(route: SourceRoute) -> tuple[type[Pretrained], ...]:
    """The kinds a source routed by `route` may load as, which the route settles but for a decoder verified
    against transformers' class, whose tensors complete its record."""
    match route:
        case TorchRoute():
            return (PretrainedFallback,)
        case DiffusionGemmaRoute():
            return (PretrainedBlockDecoder,)
        case DecoderRoute(record=record):
            return (decoder_kind(record),)
        case WrapperRoute():
            return (PretrainedDecoder,)
        case VerifiedRoute():
            return (PretrainedDecoder, PretrainedMaskedDecoder)
