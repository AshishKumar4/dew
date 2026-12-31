"""Load an unregistered decoder through a registered family's convention, verified against transformers.

This is the second loading tier. A registered family (tier 1) is parity-tested
against a pinned transformers release. A `model_type` Dew does not register
loads here as the first registered family whose convention it follows: its
config reads as that family reads one and every tensor name maps as that
family maps it. The candidates (`CONVENTIONS`) are the Llama convention,
which reads every field the families share (`decoder_config.PLAIN_DECODER`), and
then every registered causal family in `decoder_families.ENTRIES` order.
The fields a candidate does not read are not trusted by name. Before any
weight downloads, the installed transformers builds its own class for the
type from the same config with the sizes shrunk, gives it random weights and
runs it; Dew loads that checkpoint through each candidate and runs it too.
The load goes ahead as the first candidate that agrees. A type none computes
is `Unmapped`, with each candidate's reason and the probe's shrunken config,
on which tier 3 decides whether transformers' own forward runs it
(`torchax_fallback.admitted`). A type whose probe cannot run (the config does
not shrink by the standard sizes, or transformers builds or runs no shrunken
model) is refused as `ProbeUnavailable`, naming the generic route
(`fallback="torchax"`).
The probe runs LENGTH tokens, past every position-dependent length the config
states that `shrink` knows to shrink: a window, a chunk and a rope ramp's
original context. A field of another name that acts only past LENGTH
positions agrees there and is not caught.

The same probe tools/hf_reference.py writes the committed fixtures with:
`scatter_weights`, `probe_ids` and `reference_logits` live here, so the
fixtures and the load-time check run one reference recipe.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import multiprocessing.spawn
import tempfile
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import NoneType
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import traverse_util as flax_traverse

from dew import _lineage, _records
from dew._code import whole_digest
from dew._isolated import Isolated, prepared_script, reused
from dew.interop import codecs, decoder_config, decoder_parts, hf_decoders as decoders, parts, sources
from dew.interop.decoder_families import ENTRIES
from dew.interop.probe import BATCH, LENGTH, probe_ids
from dew.interop.unread import Stored
from dew.nn.blocks import padded_row
from dew.nn.kernels import generation
from dew.nn.kernels.options import owned_program
from dew.nn.protocols import prediction_depths
from dew.nn.sharding import abstract
from dew.objectives.base import Variables
from dew.parity_rows import _scaled_rms
from dew.registry import from_record, models, record_fields, to_record

if TYPE_CHECKING:
    import torch
    from flax import linen as nn
    from transformers import PretrainedConfig, PreTrainedModel

CONVENTIONS: tuple[tuple[str, decoder_parts.DecoderFamily], ...] = (
    # Llama's convention reads every field the shared decoder states, windows
    # included (`decoder_config.PLAIN_DECODER`), where the registered Llama
    # family reads only what LlamaConfig declares; the probe, not the
    # reference's declarations, is what admits a type's reading.
    ('llama', replace(decoders.families()['llama'], config=decoder_config.decoder_layout())),
    # A family whose tensors are rewritten or split before its path map
    # reads them (`prepare`, `packed`: GPT-2's buffers, fused experts) is
    # left out: its names cannot be checked before the weights are read.
    *((family.model_types[0], family) for family in ENTRIES
      if family.model_types[0] != 'llama' and not family.bidirectional
      and family.prepare is decoder_parts.DecoderFamily.prepare and not family.packed),
)
"""The registered families an unregistered type is tried as, in order, each
by its name and the entry it translates and maps through."""

PARTS = 'parts'
"""The candidate assembled from the registered families' parts (`dew.interop.parts`), tried first: each of
its parts is read from the source's own modeling code."""

_DRAWN = (8, 16)
"""Each draw's token grid of tier 2's verdict (`_mapped`), its logits' and its gradients': past LENGTH, so a
window, a chunk and a ramp's context the probe shrinks below it (`shrink`) act on every draw, forward and
backward."""
_DRAWS = 2
"""The draws tier 2's verdict reads (`_mapped`): two float64 computations of one function agree to float64's
rounding on every draw, so the verdict is decided on its first, the second a different draw's ids and
cotangent; it sizes nothing."""

_HEAD_DIM = 16
_PROBE_TENSOR = 1 << 24
"""The most entries one parameter of a probe's shrunken reference holds, read on its meta skeleton before it
is built: `shrink` states every size it reads at most a few hundred (a table of `_VOCAB` rows, widths of a
few `_HEAD_DIM`s, four experts), so a tensor past this keeps a size no field it reads states at the release's
own (Qwen 4's n-gram table, 160 GB in float32 before `shrink` read it), which the probe refuses, naming it,
rather than allocate. Its depth, which may stay whole, stacks no tensor."""

_VOCAB = 256
# Below LENGTH, so a window the reference applies and the convention does not
# (or the reverse) shows in the probe's logits.
_WINDOW = 4
# A rope ramp's original context, below LENGTH too: a ramp rescales the
# frequencies whose wavelengths pass the original context, which within it
# turn too little to show, so a ramp the reference applies and the convention
# does not (or the reverse) shows only past it.
_CONTEXT = 8
# The groups a type splits its heads into, which its heads stay a multiple of at the probe's size:
# CodeGen's fused qkv in four (transformers' `mp_num`).
_HEAD_GROUPS = {'codegen': 4}
# A rope record's per-frequency factors, one per rotated pair (Phi-3's and PhiMoE's LongRoPE).
_FREQUENCY_FACTORS = frozenset({'long_factor', 'short_factor'})
# Probe fields Dew never reads that would change what the reference builds or
# runs, not what it computes: `auto_map` asks transformers to run the
# checkpoint's own code, and the probe runs in fp32 whatever the checkpoint
# stores. The quantization record is the codec's, and the probe's weights are
# plain floats.
_PROBE_DROPPED = frozenset({'auto_map', 'dtype', 'torch_dtype'}) | codecs.CODEC_FIELDS
_INSTALL = "pip install 'dewml[torch]'"
_FALLBACK = 'Pretrained.load(..., fallback="torchax")'
# Tier 2 verifies a mapping, that Dew's decoder computes the source's function (docs/design/testing.md,
# "Tier 2's verdict"): Dew's float64 model against the source's float64 twin, its logits and every
# parameter's gradient, each leaf and each of its rows departing no further than the source's own float32
# rounding moves it (`_mapped`). A correct mapping sits at float64's rounding of the same computation, about
# 2^-29 of that; a computation Dew does not share, in the forward or in a backward the forward does not
# show (a hook, a custom autograd function), moves a value by a share of itself. Float32 accuracy is each
# family's check 1 in Dew's tests, not tier 2's.


_log = logging.getLogger(__name__)

_REMOTE_CLASSES = ('AutoConfig', 'AutoModelForCausalLM')
"""The `auto_map` entries a remote source's verification builds from: its config and its causal LM."""


@dataclass(frozen=True)
class ModelSource:
    """Where an unregistered type's classes come from: transformers' own, or, only where the user opted
    in (`Pretrained.load(..., trust_remote_code=True)`, transformers' own flag), the repository's remote
    code at `remote`, each class its config's `auto_map` names (`references`) by its own and the rest
    transformers', as transformers resolves them."""

    model_type: str
    remote: Path | None = None
    references: Mapping[str, str] = field(default_factory=dict)
    """Each auto class's remote class reference, for the classes the `auto_map` names."""
    pinned: sources.SourceReference | None = None
    """Where the remote code was fetched: its repository, the Hub commit the load resolved and the folder
    `subfolder` selected, which together name that code (a commit names the whole repository, whose
    folders may each hold code of their own); None for transformers' own classes. A local directory's
    reference names no commit, so no code."""

    def config_class(self) -> type[PretrainedConfig]:
        from transformers import AutoConfig

        if 'AutoConfig' not in self.references:
            return type(AutoConfig.for_model(self.model_type))
        return self._remote_class('AutoConfig')

    def configured(self, fields: Mapping[str, object]) -> PretrainedConfig:
        """The source's config of `fields`, a config's JSON, its records of infinite floats read back as
        its own load reads them (`_records.decoded_floats`)."""
        from transformers import AutoConfig

        stated = _records.decoded_floats(fields)
        if 'AutoConfig' not in self.references:
            return AutoConfig.for_model(self.model_type, **stated)
        return self.config_class().from_dict(dict(stated))

    def causal_lm(self, config: PretrainedConfig) -> PreTrainedModel:
        """The source's causal LM of `config`, float32, on torch's current device."""
        from transformers import AutoModelForCausalLM

        if 'AutoModelForCausalLM' not in self.references:
            return AutoModelForCausalLM.from_config(config, trust_remote_code=False)
        return self._remote_class('AutoModelForCausalLM')(config)

    def recordable(self) -> bool:
        """Whether a verification of these classes may be recorded for a later load (`_record_key`):
        transformers' own, which its release names, or remote code at the commit and folder that name
        it."""
        return self.remote is None or (self.pinned is not None and self.pinned.revision is not None)

    def _remote_class(self, auto: str):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        return get_class_from_dynamic_module(self.references[auto], str(self.remote))

    @classmethod
    def of(cls, model_type: str, hf_config: Mapping[str, object], remote: Path | None,
           pinned: sources.SourceReference | None = None) -> ModelSource:
        """The classes `hf_config` names: with `remote` (the opted-in repository's code, fetched where
        `pinned` names), each of `_REMOTE_CLASSES` its `auto_map` names is the repository's own, the
        others transformers'. A class in another repository (transformers' `repo--module.Class`) is
        refused: its code is neither the repository's, which the load pinned, nor named by the reference
        a verification is recorded under (`pinned`)."""
        held = _records.record(hf_config.get('auto_map') or {}, 'auto_map')
        if remote is None or not any(auto in held for auto in _REMOTE_CLASSES):
            return cls(model_type)
        references = {auto: _records.text(held[auto], f'auto_map {auto}') for auto in _REMOTE_CLASSES
                      if auto in held}
        elsewhere = sorted(auto for auto, reference in references.items() if '--' in reference)
        if elsewhere:
            raise _refuse(model_type, f"its auto_map names {elsewhere} in another repository, whose code the "
                          "load neither pinned nor verifies; load a repository that holds its own code")
        return cls(model_type, Path(remote), references, pinned)


class VerifiedMappingWarning(UserWarning):
    """A checkpoint loaded through the verified Llama convention (tier 2), not a registered family."""


def scatter_weights(model: torch.nn.Module, seed: int = 1234) -> None:
    """Random weights with something in every tensor.

    A freshly constructed model leaves the RMSNorm scales at their identity
    value, and a fixture whose norms are all ones or all zeros would pass a
    parity test that had the (1 + w) offset backwards.
    """
    import torch

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in model.named_parameters():
            noise = torch.randn(tensor.shape, generator=generator) * 0.05
            tensor.copy_(tensor + noise if "norm" in name or "layernorm" in name
                         else noise * 4.0)
        # DeepSeek's balancing bias is a buffer the checkpoint carries, and
        # the reference selects on it: nonzero, or the load path that reads
        # it would agree with one that drops it. LFM2-MoE's and AFMoE's hold
        # it as `expert_bias`.
        for name, tensor in model.named_buffers():
            if name.endswith(("e_score_correction_bias", "expert_bias")):
                tensor.copy_(torch.linspace(-0.4, 0.4, tensor.shape[0]))



def twin_logits(twin: PreTrainedModel, ids: np.ndarray) -> np.ndarray:
    """A source's float64 twin's (`source_twin`) logits over `ids`, run inside `_wide`: the truth tier
    2's parities measure both arms from."""
    import torch

    with _wide(), torch.no_grad():
        out = twin(input_ids=torch.from_numpy(ids).to(twin.device), use_cache=False)
    return out.logits.to(torch.float64).cpu().numpy()


def source_twin(model: PreTrainedModel, build: Callable[[], PreTrainedModel]) -> PreTrainedModel:
    """`model`'s float64 twin, eager attention and eager experts (torch's grouped product takes no
    float64): built by `build`, the source's own constructor, inside `_dew_torch.precision.float64`, so
    its constructor's tables are float64's and whatever its code attaches to what it builds (a hook on
    a gradient) is attached as it was to `model`, and its weights `model`'s (`float64_twin`). Run it
    inside `_wide`, under which the float32 pins the source's code carries (a rotary's `.float()`, eager
    softmax's `dtype=torch.float32`) are widened too."""
    from _dew_torch.precision import float64_twin

    twin = float64_twin(model, build)
    twin.set_attn_implementation("eager")
    twin.set_experts_implementation("eager")
    return twin


def _wide():
    """The context a float64 twin runs in (`_dew_torch.precision.float64`)."""
    from _dew_torch.precision import float64

    return float64()


def reference_logits(model: PreTrainedModel, ids: np.ndarray) -> np.ndarray:
    """Run a transformers model in eval mode with eager attention on its
    device and return fp32 logits."""
    import torch

    model.eval()
    model.set_attn_implementation("eager")
    with torch.no_grad():
        out = model(input_ids=torch.from_numpy(ids).to(model.device), use_cache=False)
    return out.logits.to(torch.float32).cpu().numpy()


_SPELLED = frozenset({'hidden_size', 'num_attention_heads', 'num_hidden_layers'})
"""The sizes a config class may spell under its own keys that the probe reads by the class's
spelling (`PretrainedConfig.attribute_map`). A class's map also aliases other names to fields of
another meaning (GLM-4.7-Flash's `head_dim` to its rotary width), which the probe reads as stated."""


@dataclass(frozen=True)
class _Sizes:
    """A source config's standard sizes as its transformers config class reads them: the width, the
    heads and the depth under the config's own key for each (`_SPELLED`: OpenAI-GPT's `n_embd` for
    `hidden_size`), and one the config leaves unstated at the class's default."""

    config: Mapping[str, object]
    keys: Mapping[str, str]
    defaults: PretrainedConfig | None

    @classmethod
    def of(cls, hf_config: Mapping[str, object], source: ModelSource | None = None) -> _Sizes:
        """`hf_config`'s sizes as its `source`'s config class reads them; a type transformers does not
        know and no remote code states reads its keys as they are, with no defaults."""
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        model_type = hf_config.get('model_type')
        if source is None:
            if not isinstance(model_type, str) or model_type not in CONFIG_MAPPING:
                return cls(hf_config, {}, None)
            source = ModelSource(model_type)
        # A remote class may take required arguments, which the config states: read it whole.
        stated = {key: value for key, value in hf_config.items() if key != 'model_type'}
        defaults = source.configured(stated) if 'AutoConfig' in source.references else source.config_class()()
        spelled = {name: key for name, key in type(defaults).attribute_map.items() if name in _SPELLED}
        return cls(hf_config, spelled, defaults)

    def aliased(self, name: str) -> str:
        """The key the config class reads `name` under through its attribute map (Longcat Flash's
        `moe_topk` for `num_experts_per_tok`), every alias of it: for the routed and latent sizes the
        probe shrinks by their meaning, which each alias keeps."""
        return name if self.defaults is None else type(self.defaults).attribute_map.get(name, name)

    def key(self, name: str) -> str:
        """The config's own key for the standard size `name`."""
        return self.keys.get(name, name)

    def given(self, name: str) -> int | None:
        """The size `name` as the config states it under its own key or the standard one, which its
        class reads alike, else None, a null stating nothing (CWM's `head_dim`, derived from the width
        and the heads); a stated size that is no whole number is a ValueError."""
        for spelled in (self.key(name), name):
            if self.config.get(spelled) is not None:
                return _records.integer(self.config[spelled], spelled)
        return None

    def stated(self, name: str) -> int:
        """The size `name` as the config states it, else its class's default, a KeyError naming it
        where neither gives it."""
        size = self.given(name)
        if size is None and name in _SPELLED and getattr(self.defaults, name, None) is not None:
            size = _records.integer(getattr(self.defaults, name), name)
        if size is None:
            raise KeyError(name)
        return size


def shrink(hf_config: Mapping[str, object], source: ModelSource | None = None) -> Mapping[str, object]:
    """Return a config with the sizes the convention reads made small and the rest kept.

    The layer count stays here: a per-layer field the convention does not
    read (SmolLM3's `no_rope_layers`, one entry per layer with every fourth
    layer off) would read as all-on over two layers and hide the difference,
    so `shallow` cuts it only to the layers that hold every kind the stated
    depth builds. The query-to-key-head ratio stays, and so does whether the hidden width
    is the heads' total width; a stated window or chunk, and a rope ramp's
    stated original context, shrink below the probe's length so each acts,
    and a token id past the probe's vocabulary moves inside it. Each standard
    size is read and written under the source's own key for it (`_Sizes`), a
    size the network needs (the heads, the width, the depth) the config leaves
    unstated at its class's default, and a size neither states is a KeyError.
    """
    sizes = _Sizes.of(hf_config, source)
    key = sizes.key
    heads, hidden = sizes.stated('num_attention_heads'), sizes.stated('hidden_size')
    kv_heads = sizes.given('num_key_value_heads') or heads
    head_dim = sizes.given('head_dim') or hidden // heads
    # Two key heads, or as many as a type splits its heads into (`_HEAD_GROUPS`).
    small_kv = max(min(kv_heads, 2), _HEAD_GROUPS.get(str(hf_config.get('model_type')), 1))
    small_heads = small_kv * (heads // kv_heads)
    small_hidden = small_heads * _HEAD_DIM * (1 if hidden == heads * head_dim else 2)
    # Each spelled size is written once, under the config's own key: a standard name its class
    # aliases (`_SPELLED`) would set the size again over it.
    aliases = {name for name in _SPELLED if key(name) != name}
    fields = {key: value for key, value in hf_config.items()
              if key not in _PROBE_DROPPED and key != 'model_type' and key not in aliases}
    fields.update({key('hidden_size'): small_hidden, key('num_attention_heads'): small_heads,
                   key('intermediate_size'): 2 * small_hidden, key('vocab_size'): _VOCAB})
    if isinstance(unpadded := hf_config.get('unpadded_vocab_size'), int):
        # The rows a padded table's head computes (Inkling 2's) stay short of the table where they are: the
        # source pads its stored rows up to `vocab_size` as it loads them.
        fields['unpadded_vocab_size'] = _VOCAB - 2 if unpadded < sizes.stated('vocab_size') else _VOCAB
    if (depth := sizes.given('num_hidden_layers')) is not None:
        # The depth stays as stated, under the config's own key for it.
        fields[key('num_hidden_layers')] = depth
    # A routed or latent-attention type keeps its structure at small widths:
    # four experts, two per token, and small latent ranks.
    # A stated query-key width is the latent heads' two parts together; identity ('zero') experts keep
    # their place beside the routed ones.
    small = {'num_experts': 4, 'n_routed_experts': 4, 'num_local_experts': 4, 'num_experts_per_tok': 2,
             'moe_intermediate_size': 2 * small_hidden, 'shared_expert_intermediate_size': 2 * small_hidden,
             'expert_ffn_hidden_size': 2 * small_hidden, 'zero_expert_num': 2,
             'kv_lora_rank': _HEAD_DIM, 'q_lora_rank': 2 * _HEAD_DIM, 'qk_nope_head_dim': _HEAD_DIM,
             'qk_rope_head_dim': _HEAD_DIM // 2, 'qk_head_dim': _HEAD_DIM + _HEAD_DIM // 2,
             'v_head_dim': _HEAD_DIM, 'n_group': 1, 'topk_group': 1}
    fields.update({sizes.aliased(name): value for name, value in small.items()
                   if sizes.aliased(name) in hf_config})
    if 'first_k_dense_replace' in hf_config:
        fields['first_k_dense_replace'] = min(_records.integer(hf_config['first_k_dense_replace'],
                                                              'first_k_dense_replace'), 1)
    if 'ngram_vocab_size_base' in hf_config:
        # A per-layer n-gram table (Qwen 4's PLE: 10M rows a part, in 128 parts) at the vocabulary's size,
        # in two parts: at its own, the probe's float32 reference held 160 GB before it ran.
        fields.update({'ngram_vocab_size_base': _VOCAB, 'split_ngram_parts': 2,
                       'make_ngram_vocab_size_divisible_by': 2})
    if key('num_key_value_heads') in hf_config:
        fields[key('num_key_value_heads')] = small_kv
    if isinstance(per_layer := hf_config.get('num_attention_heads_per_layer'), list):
        # Each layer's own query heads (Laguna's) keep their share of the key heads.
        counts = _records.integers(per_layer, 'num_attention_heads_per_layer')
        fields['num_attention_heads_per_layer'] = [count // kv_heads * small_kv for count in counts]
    if key('head_dim') in hf_config:
        # A latent-attention config whose head_dim states its rotary width (Longcat Flash's) keeps the
        # two equal.
        stated = hf_config[key('head_dim')]
        rotary = 'qk_rope_head_dim' in hf_config and stated == hf_config['qk_rope_head_dim']
        fields[key('head_dim')] = _HEAD_DIM // 2 if rotary else _HEAD_DIM
    # A window, a chunk and a ramp's original context shrink below the probe's length, so the probe runs
    # past each. A state space layer's scan chunk is one too: its chunks are the scan's own exact
    # arithmetic, which the probe crosses between chunks only below its length, and a stated one past it
    # (Falcon-H1-3B's 128) pads each of the gradients' four-token rows to the whole chunk, where
    # transformers' torch scan holds a [rows, chunk, chunk, heads, head width] product: its float32
    # gradient of 128 rows took 9.8 GiB.
    for positional in ('sliding_window', 'attention_chunk_size', 'mamba_chunk_size', 'chunk_size'):
        if isinstance(hf_config.get(positional), int):
            fields[positional] = _WINDOW
    small_head_dim = _HEAD_DIM if key('head_dim') in hf_config else small_hidden // small_heads
    partial = _records.number(hf_config.get('partial_rotary_factor', 1.0), 'partial_rotary_factor')
    if isinstance(rotary := hf_config.get('rotary_dim'), int):
        # A stated rotary width (CodeGen's, GPT-J's) keeps its share of the head (`_HEAD_DIM`'s).
        fields['rotary_dim'] = max(2, rotary * small_head_dim // head_dim // 2 * 2)
    for record in ('rope_parameters', 'rope_scaling'):
        if isinstance(rope := hf_config.get(record), Mapping):
            fields[record] = _within_probe(rope, small_head_dim, partial)
    if 'mamba_n_heads' in hf_config:
        # A Mamba mixer's heads tile its expanded width, which GraniteMoeHybrid's config validates: two
        # heads, one group, a small state.
        # A stated inner width (Falcon-H1's mamba_d_ssm) is the expanded hidden's, shrunk with it.
        width = _records.integer(hf_config.get('mamba_expand', 2), 'mamba_expand') * small_hidden
        fields['mamba_n_heads'] = 2
        if isinstance(hf_config.get('mamba_d_head'), int):
            fields['mamba_d_head'] = width // 2
        if isinstance(hf_config.get('mamba_d_ssm'), int):
            fields['mamba_d_ssm'] = width
        fields.update({name: value for name, value in (('mamba_n_groups', 1), ('mamba_d_state', _HEAD_DIM))
                       if name in hf_config})
    if isinstance(hf_config.get('original_max_position_embeddings'), int):
        fields['original_max_position_embeddings'] = _CONTEXT
    for sliding, own in (('swa_head_dim', 'head_dim'), ('swa_num_attention_heads', 'num_attention_heads'),
                         ('swa_num_key_value_heads', 'num_key_value_heads')):
        # A sliding layer's size stated as its global one's (Inkling 2's) stays that size, shrunk with it.
        if sliding in hf_config and key(own) in fields and hf_config[sliding] == hf_config.get(key(own)):
            fields[sliding] = fields[key(own)]
    for key in ('pad_token_id', 'bos_token_id', 'eos_token_id'):
        value = hf_config.get(key)
        if isinstance(value, int):
            fields[key] = min(value, _VOCAB - 1)
        elif isinstance(value, list):
            fields[key] = [min(token, _VOCAB - 1) for token in _records.integers(value, key)]
    return fields


def _within_probe(record: Mapping[str, object], head_dim: int, partial: float) -> Mapping[str, object]:
    """A rope record with the original context it states at `_CONTEXT`, and its per-frequency factors
    (LongRoPE's `long_factor` and `short_factor`, one per rotated pair) cut to the pairs the probe's
    `head_dim` rotates, the record's partial rotary share where it states one, else the config's
    `partial`: a record's own, or each layer type's of a record nested by layer type."""
    if 'original_max_position_embeddings' in record or _FREQUENCY_FACTORS & set(record):
        share = _records.number(record.get('partial_rotary_factor', partial), 'partial_rotary_factor')
        half = int(head_dim * share) // 2
        cut = {name: factors[:half] for name in _FREQUENCY_FACTORS
               if isinstance(factors := record.get(name), list)}
        stated = 'original_max_position_embeddings' in record
        return {**record, **({'original_max_position_embeddings': _CONTEXT} if stated else {}), **cut}
    return {key: _within_probe(value, head_dim, partial) if isinstance(value, Mapping) else value
            for key, value in record.items()}


def _unmapped(names: Collection[str], record: decoder_parts.DecoderFields,
              family: decoder_parts.DecoderFamily) -> list[str]:
    """Return the tensor names `family` has no path for; a `packed` one is placed by its parts'
    paths, which reading it checks."""
    missing = []
    for name in sorted(names):
        try:
            if family.packing(name) is None:
                family.weight_path(name, record)
        except ValueError:
            missing.append(name)
    return missing


def _refuse(model_type: str, detail: str) -> ValueError:
    return ValueError(
        f"model_type {model_type!r} is not a registered family and cannot load through a "
        f"registered family's verified convention (tier 2): {detail}. To run transformers' own "
        f"forward instead, opt into the generic route with {_FALLBACK}")


class ProbeUnavailable(ValueError):
    """An unregistered type whose probe cannot run: its config does not shrink by the standard sizes,
    or transformers builds or runs no shrunken model of it. Tier 2 cannot map such a source; tier 3 may
    qualify it on its full config, each program it runs proven causal (`torchax_fallback.qualified`,
    ledger 1595)."""


def _unavailable(model_type: str, detail: str) -> ProbeUnavailable:
    return ProbeUnavailable(*_refuse(model_type, detail).args)


@dataclass(frozen=True)
class Unmapped:
    """The verdict on an unregistered type no registered convention computes: why each candidate did
    not (`reasons`), and the probe's shrunken config (`fields`, `shrink`), on which tier 3 decides
    whether transformers' own forward runs the source (`torchax_fallback.admitted`)."""

    model_type: str
    reasons: Mapping[str, str]
    fields: Mapping[str, object]


class _Mismatch(ValueError):
    """One candidate convention that does not compute the reference's model."""


def _translate(hf_config: Mapping[str, object], convention: str,
               family: decoder_parts.DecoderFamily) -> tuple[decoder_parts.DecoderFields, set[str]]:
    """`convention`'s reading of `hf_config` (the full config or the probe's shrunken one): a release of a
    lineage under verification read as its candidate (`_lineage.read_as`), its reference the release's own
    class."""
    # Another family's reader on a foreign config may trip on a field's
    # type or length as well as refuse it; all mean it does not read it.
    try:
        return decoder_parts.translate_family_config(_lineage.read_as(hf_config), family)
    except (KeyError, ValueError, TypeError, IndexError) as error:
        raise _Mismatch(f"its config does not read as {convention}'s ({error!r})") from error


@contextmanager
def _quiet() -> Iterator[None]:
    """Hold transformers' progress bars and warnings while the probe runs out of sight."""
    from transformers.utils import logging

    verbosity, bars = logging.get_verbosity(), logging.is_progress_bar_enabled()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    try:
        yield
    finally:
        logging.set_verbosity(verbosity)
        if bars:
            logging.enable_progress_bar()


@dataclass(frozen=True)
class VerifiedMapping:
    """The outcome of a passed probe: what agreed, by how much, against what."""

    model_type: str
    family: str
    """The registered family the type loads as (a `CONVENTIONS` name)."""
    reference: str
    """The transformers class and release the probe ran."""
    draws: int
    """The probe's draws its verdict read (`_mapped`, `_DRAWS`): Dew's float64 logits, and from parts every
    parameter's float64 gradient, within the reference's own float32 rounding of its float64 twin's."""
    inert: tuple[str, ...]
    """The config fields the convention does not read, which changed nothing on the probe's shrunken
    instance: a field whose effect starts past a context the probe never reaches (one `shrink` does not
    know to shrink below it) is not shown inert by it."""
    source: ModelSource | None = field(default=None, metadata={"record": False})
    """Where the type's classes came from, where not transformers' own (remote code, opted into): the load's,
    attached after the verdict is read or recorded, never part of it (`_recorded`)."""

    def entry(self, hf_config: Mapping[str, object],
              inventory: Collection[str] | None = None) -> decoder_parts.DecoderFamily:
        """The family the real config loads through: the convention's, or, for a type verified from parts,
        the one its real-sized skeleton assembles (`parts.family`), its stored names read over the
        checkpoint's `inventory` (`parts.assemble`)."""
        if self.family == PARTS:
            source = self.source or ModelSource(self.model_type)
            return parts.family(self.model_type, _assembled(source, hf_config, inventory))
        return dict(CONVENTIONS)[self.family]

    def record(self, hf_config: Mapping[str, object],
               entry: decoder_parts.DecoderFamily | None = None) -> decoder_parts.DecoderFields:
        """The real config's record through `entry` (`entry`'s family by default), its tensor names
        unchecked: what a load's selection of the checkpoint's tensors (its prediction depths,
        `DecoderFamily.prediction_depth`) reads before `translate` checks the selection's names."""
        entry = self.entry(hf_config) if entry is None else entry
        try:
            record, _ = _translate(hf_config, self.family, entry)
        except _Mismatch as error:
            raise _refuse(self.model_type, str(error)) from error
        return record

    def translate(self, hf_config: Mapping[str, object], tensor_names: Collection[str],
                  entry: decoder_parts.DecoderFamily | None = None) -> decoder_parts.DecoderFields:
        """Translate the real config and check the real tensor names, then warn once.

        The probe held the shrunk config; the real one differs only in sizes,
        and its tensors may carry names the shrunk reference did not build.
        `entry` is the family `entry` gave for this config, where the caller holds it.
        """
        entry = self.entry(hf_config, tensor_names) if entry is None else entry
        record = self.record(hf_config, entry)
        unmapped = _unmapped(tensor_names, record, entry)
        if unmapped:
            raise _refuse(self.model_type, f"the tensors {unmapped[:8]} have no path in the {self.family!r} "
                          "convention it was verified as")
        loads = ("from the parts of the registered families, each read from its own modeling code"
                 if self.family == PARTS else f"as the registered {self.family!r} family")
        warnings.warn(
            f"tier 2: verified mapping: model_type {self.model_type!r} loads {loads}; "
            f"its float64 logits on a random shrunken instance agree with {self.reference}'s float64 twin's "
            f"within {self.reference}'s own float32 rounding over {self.draws} draws; it does not read the "
            "config fields "
            f"{list(self.inert)}, which changed nothing on that instance",
            VerifiedMappingWarning, stacklevel=3)
        return record


def _saved_names(directory: Path) -> frozenset[str]:
    """The tensor names a source's `save_pretrained` wrote to `directory`, read from its safetensors'
    headers."""
    from safetensors import safe_open

    names: set[str] = set()
    for shard in sorted(directory.glob("*.safetensors")):
        with safe_open(shard, "np") as stored:
            names.update(stored.keys())
    return frozenset(names)


def _assembled(source: ModelSource, hf_config: Mapping[str, object],
               inventory: Collection[str] | None = None) -> parts.Assembly:
    """The source's causal LM at `hf_config`'s own sizes, built on torch's meta device (so no layer
    allocates), assembled from parts over the checkpoint's `inventory` (`parts.assemble`)."""
    import torch

    fields = {key: value for key, value in hf_config.items()
              if key not in _PROBE_DROPPED and key != 'model_type'}
    with torch.device('meta'):
        skeleton = source.causal_lm(source.configured(fields))
    try:
        return parts.assemble(skeleton, inventory)
    except parts.Ambiguous as error:
        raise _refuse(source.model_type, f"its real-sized model does not assemble as its probe did "
                      f"({error})") from error


_LAYER_INDEXES = frozenset({'layer_idx', 'layer_id', 'layer_index', 'layer_number'})
"""The attributes a layer's modules hold its own place under, which tell layers apart without telling
their computations apart."""


def _skeleton(source: ModelSource, fields: Mapping[str, object]) -> tuple[PretrainedConfig, PreTrainedModel]:
    """transformers' config for the type at `fields` and the causal LM it builds on torch's meta device, so
    an unshrunk layer allocates nothing; `ProbeUnavailable` where it builds none."""
    model_type = source.model_type
    try:
        import torch
        from transformers import __version__
    except ImportError as error:
        raise _refuse(model_type, f"the check runs transformers' {model_type} model, which needs torch "
                      f"({error}); install it with {_INSTALL}") from error
    # The reference is transformers' code (or the opted-into remote code) for a type Dew does not
    # know, so anything it raises means the probe cannot run, not a Dew bug.
    try:
        config = source.configured(fields)
        with torch.device('meta'):
            return config, source.causal_lm(config)
    except Exception as error:
        raise _unavailable(model_type, f"transformers {__version__} builds no causal LM from its shrunken "
                           f"config ({type(error).__name__}: {error})") from error


def _module_kind(path: str, module: torch.nn.Module) -> tuple:
    """A module's kind: its place under its layer or model, its class, its public scalar attributes (a
    layer's place aside, `_LAYER_INDEXES`) and its own parameters' and buffers' shapes."""
    return (path, type(module).__module__, type(module).__qualname__,
            tuple(sorted((key, value) for key, value in vars(module).items()
                         if not key.startswith('_') and key not in _LAYER_INDEXES
                         and isinstance(value, (bool, int, float, str, NoneType)))),
            tuple((name, tuple(tensor.shape)) for name, tensor in (
                *module.named_parameters(recurse=False), *module.named_buffers(recurse=False))))


def _layer_kinds(
    source: ModelSource, fields: Mapping[str, object], listed: Collection[str] | None = None
) -> tuple[PretrainedConfig, PreTrainedModel, tuple[list[tuple], tuple, tuple[str, ...]] | None]:
    """The config and meta skeleton `fields` builds (`_skeleton`) beside the kinds of its model: each
    decoder layer's, its entry in each of the config's per-layer lists (one as long as the depth, stated or
    derived: SmolLM3's `no_rope_layers`, HY-3's `mlp_layer_types`; those `listed` by name where given, so a
    list as long as a shallower depth by chance, Falcon-H1's two `mlp_multipliers` at two layers, is no
    layer's) and each of its modules' (`_module_kind`) across every module list as long as the depth; every
    module's outside those lists (its table, its rotary, its final norm); and the lists' names. The kinds
    are None where no module list is as long as the depth, or where the model is not built by
    transformers' own code of transformers' and torch's own classes (a remote source; a config class, or a
    causal LM class the auto registry resolves it to, registered from elsewhere), whose layers differ only
    as their kinds show: a source's own code may add what no kind shows (a hook on its later layers, a
    rotary built by its depth)."""
    import torch

    config, model = _skeleton(source, fields)
    depth = _records.integer(config.num_hidden_layers, 'num_hidden_layers')
    # The code that built the model, a remote class's constructor or a class registered from elsewhere, is
    # the source's own even where what it returns is transformers' classes.
    from transformers import MODEL_FOR_CAUSAL_LM_MAPPING

    if source.remote is not None:
        return config, model, None
    builders = (type(config), MODEL_FOR_CAUSAL_LM_MAPPING[type(config)])
    own = ('transformers.', 'torch.')
    if any(not built.__module__.startswith('transformers.') for built in builders) or any(
            not type(module).__module__.startswith(own) for module in model.modules()):
        return config, model, None
    stacks = [module for module in model.modules() if isinstance(module, torch.nn.ModuleList)
              and len(module) == depth]
    if not stacks:
        return config, model, None
    lists = sorted((name, tuple(value)) for name, value in vars(config).items()
                   if isinstance(value, (list, tuple))
                   and (len(value) == depth if listed is None else name in listed))
    inside = {id(module) for stack in stacks for module in stack.modules()}
    outside = tuple(_module_kind(path, module) for path, module in model.named_modules()
                    if id(module) not in inside)
    layers = [(tuple(json.dumps(values[index], sort_keys=True, default=str) for _, values in lists),
               tuple(tuple(_module_kind(path, module) for path, module in stack[index].named_modules())
                     for stack in stacks)) for index in range(depth)]
    return config, model, (layers, outside, tuple(name for name, _ in lists))


def _shallow_skeleton(
    source: ModelSource, fields: Mapping[str, object]
) -> tuple[Mapping[str, object], PretrainedConfig, PreTrainedModel]:
    """`shallow`'s fields with the config and meta skeleton they build, the skeleton its analysis built
    kept for the probe (`_reference_config`), never built again."""
    config, model, deep = _layer_kinds(source, fields)
    if deep is None:
        return fields, config, model
    kinds, outside, listed = deep
    firsts: dict[tuple, int] = {}
    for index, layer in enumerate(kinds):
        firsts.setdefault(layer, index)
    count = max(max(firsts.values()) + 1, min(2, len(kinds)))
    if count == len(kinds):
        return fields, config, model
    key = _Sizes.of(fields, source).key('num_hidden_layers')
    cut = {name: (list(value[:count]) if isinstance(value, (list, tuple)) and len(value) == len(kinds)
                  and name != key else value) for name, value in fields.items()}
    cut[key] = count
    cut_config, cut_model, cut_kinds = _layer_kinds(source, cut, listed)
    if cut_kinds == (kinds[:count], outside, listed):
        return cut, cut_config, cut_model
    return fields, config, model


def shallow(source: ModelSource, fields: Mapping[str, object]) -> Mapping[str, object]:
    """`fields` (`shrink`'s) cut to the fewest first layers that hold every kind of layer its stated depth
    builds (`_layer_kinds`), at least two, each stated per-layer list cut alike: HY-3's 80 layers probe as
    its dense first and a routed one, SmolLM3's 36 as its first four, the fourth without positions. The
    cut holds only where its layers are the deep model's first ones kind for kind and every module
    outside them is the deep model's; the depth stays otherwise, and where no kind is told
    (`_layer_kinds`' kinds None)."""
    return _shallow_skeleton(source, fields)[0]


def _reference_config(
    source: ModelSource, config: PretrainedConfig, skeleton: PreTrainedModel
) -> tuple[PretrainedConfig, int, str]:
    """`config`, the parameter count of `skeleton`, the model the probe's fields built on torch's meta device
    (`_shallow_skeleton`, so an unshrunk layer allocates nothing), and the class's name and release."""
    from transformers import __version__

    size = sum(parameter.numel() for parameter in skeleton.parameters())
    origin = f"transformers {__version__}'s" if source.remote is None else f"{source.remote.name}'s remote"
    return config, size, f"{origin} {type(skeleton).__name__}"


def _built(model_type: str, convention: str, family: decoder_parts.DecoderFamily,
           fields: Mapping[str, object]) -> tuple[nn.Module, decoder_parts.DecoderFields, set[str], int]:
    """A candidate's model at the probe's sizes, its record, the fields it
    left unread and its parameter count."""
    record, inert = _translate({**fields, 'model_type': model_type}, convention, family)
    model = models.build("causal_transformer", {**record, "dtype": "float32"})
    # The model's own record (`to_record`), the one codec of a configuration, as its key.
    key = json.dumps(to_record(model, type(model)), sort_keys=True)
    if key not in _PARAMETER_COUNTS:
        try:
            template = abstract(lambda: model.init(jax.random.PRNGKey(0), jnp.zeros(
                (1, 2 + prediction_depths(model)), jnp.int32)))
        except ValueError as error:
            raise _Mismatch(f"{convention}'s model does not build at the probe's sizes ({error})") from error
        _PARAMETER_COUNTS[key] = sum(math.prod(leaf.shape) for leaf in jax.tree.leaves(template['params']))
    return model, record, inert, _PARAMETER_COUNTS[key]


_PARAMETER_COUNTS: dict[str, int] = {}
"""Each record's decoder's parameter count at the probe's sizes (`_built`), its initialization traced
abstractly once a process for a record: a census asks for each configuration's candidates once in each
order, and candidates of other types may state the same decoder."""


def _read(tensors: Mapping[str, Stored], record: decoder_parts.DecoderFields,
          family: decoder_parts.DecoderFamily, checkpoint: Path) -> Variables:
    """The candidate's variables of the reference's saved `checkpoint`, as a load reads them: its tensors
    through the family's tables and the constants the family derives beside them (Qwen4-Exp's n-gram token
    map, `DecoderFamily.constants`)."""
    variables = decoders.translate_weights(tensors, record, family)
    derived = family.constants(checkpoint, record)
    return {**variables, "constants": {**variables.get("constants", {}), **derived}} if derived else variables


def _agreement(convention: str, family: decoder_parts.DecoderFamily, model: nn.Module,
               record: decoder_parts.DecoderFields, inert: set[str], name: str, source: _Source,
               checkpoint: Path, pad: int | None) -> int:
    """One candidate against the reference's saved checkpoint, `source` the reference and its float64
    twin: the draws check 1 held its logits on par over, or `_Mismatch` naming how it differs. `pad` is
    the row the reference's own table pads (its `padding_idx`, which torch counts from
    the table's end where negative), which takes no gradient there (ledger
    1593) and which eval logits do not show, so the candidate pads that row,
    its own id read as its lookup reads it (`padded_row`), or is no reading
    of the reference."""
    stated = record.get('padding_idx')
    row = padded_row(None if stated is None else _records.integer(stated, 'padding_idx'),
                     _records.integer(record['vocab_size'], 'vocab_size'))
    if row != pad:
        raise _Mismatch(f"{convention} pads row {row} of the token table where {name}'s table pads {pad}")
    tensors = sources.load_shards(checkpoint)
    unmapped = _unmapped(tensors, record, family)
    if unmapped:
        raise _Mismatch(f"the tensors {unmapped[:8]} have no {convention} path")
    try:
        variables = _read(tensors, record, family, checkpoint)
        decoder_parts.check_decoder_tree(variables, model)
    except (KeyError, ValueError) as error:
        # A candidate's reading of tensors it does not hold disqualifies that candidate alone.
        raise _Mismatch(f"its tensors do not fill {convention}'s model ({error})") from error
    departed = logits_mapped(source.logits, record, variables)
    if departed:
        raise _Mismatch(f"{convention}'s float64 logits on a random shrunken instance depart from {name}'s "
                        f"float64 twin's past {name}'s own float32 rounding ({'; '.join(departed[:4])}), so "
                        f"its config fields {sorted(inert)} or its modeling compute something {convention} "
                        "does not")
    return _DRAWS


@dataclass(frozen=True)
class _Source:
    """The probe's reference at float32, in the load's process, and its float64 twin, built and run in a
    process of its own (`twin`, `dew._isolated`: the twin sets torch's defaults process-wide),
    whose runs over each draw tier 2's verdict reads (`_mapped`)."""

    reference: PreTrainedModel
    twin: Isolated

    def logits(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The reference's float32 logits over `ids` and its twin's float64 ones, as float64."""
        return (np.asarray(reference_logits(self.reference, ids.astype(np.int64)), np.float64),
                self.twin.call(_twin_logits, ids.astype(np.int64)))

    def gradients(self, ids: np.ndarray, cotangent: np.ndarray) -> dict[str, np.ndarray]:
        """The twin's float64 gradient of every trained parameter by name over `ids` against
        `cotangent` (`_probe_gradients`)."""
        return self.twin.call(_twin_gradients, ids, cotangent)


_TWIN: dict[str, PreTrainedModel] = {}
"""The twin process's float64 twin (`_twin_built`), built once."""


def _twin_built(origin: ModelSource, kind: type[PretrainedConfig], stated: Mapping[str, object],
                weights: Mapping[str, np.ndarray], registered: tuple[type, object] | None) -> None:
    """In the twin's process: the reference's float32 model of the config `kind` reads off `stated` (its
    `to_dict`) and `weights`, and its float64 twin, each built by the source's own constructor (`origin`,
    `source_twin`) as the probe built the reference, so whatever its code attaches to what it builds (a
    hook on a gradient) is attached here too. `registered` is the config class and causal LM a process
    registered with transformers' auto classes at runtime, which this process registers alike."""
    import torch
    from transformers import AutoModelForCausalLM

    from _dew_torch.precision import widened_config

    if registered is not None:
        AutoModelForCausalLM.register(*registered, exist_ok=True)
    config = kind.from_dict(dict(stated))
    reference = origin.causal_lm(copy.deepcopy(config)).float()
    reference.load_state_dict({name: torch.from_numpy(np.asarray(value)) for name, value in weights.items()})
    _TWIN['twin'] = source_twin(reference, lambda: origin.causal_lm(widened_config(copy.deepcopy(config))))


_FRESH: dict[str, tuple] = {}
"""The twin process's torch state as it started (`_twin_reset`)."""


def _twin_reset() -> None:
    """In a reused twin's process (`dew._isolated.reused`), as a probe's use of it begins: the last probe's
    twin dropped, and torch's process-wide state as the process held it fresh, captured at its first use,
    set again: its default dtype, its deterministic algorithms and whether they only warn, its threads,
    whether it records gradients, and its random generator's state, so a probe computes in it what it
    computes in a process of its own."""
    import torch

    _TWIN.clear()
    state = (torch.get_default_dtype(), torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(), torch.get_num_threads(),
             torch.is_grad_enabled(), torch.get_rng_state())
    if not _FRESH:
        _FRESH["state"] = state
        return
    dtype, deterministic, warn_only, threads, grad, generator = _FRESH["state"]
    torch.set_default_dtype(dtype)
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.set_num_threads(threads)
    torch.set_grad_enabled(grad)
    torch.set_rng_state(generator)


def _twin_logits(ids: np.ndarray) -> np.ndarray:
    """In the twin's process: its float64 logits over `ids` (`twin_logits`)."""
    return twin_logits(_TWIN['twin'], ids)


def _twin_gradients(ids: np.ndarray, cotangent: np.ndarray) -> dict[str, np.ndarray]:
    """In the twin's process: its float64 gradient of every trained parameter by name."""
    with _wide():
        return _probe_gradients(_TWIN['twin'], ids, cotangent.astype(np.float64), train=False)[1]


def _departed(ours: Mapping[str, np.ndarray], theirs: Mapping[str, np.ndarray],
              truth: Mapping[str, np.ndarray], draw: int) -> list[str]:
    """Each leaf of Dew's float64 `ours`, and each row of it along its last axis, that departs from the
    source's float64 `truth` past the source's own float32 rounding of it (`theirs`), RMS against RMS, named
    with both: tier 2's verdict at one draw (docs/design/testing.md, "Tier 2's verdict"). A row the
    float32 source computes exactly must be exact. A leaf's RMS alone would let a departure on one row (an
    embedding row, one head's parameter) hide by its share. Each RMS is scaled by its row's largest
    magnitude first (`dew.parity_rows._scaled_rms`), so no square underflows to an exact zero or overflows,
    and a value any arm holds that is not finite departs, which no comparison of RMS would show."""
    found = []
    for name in ours:
        arms = {"Dew's": ours[name], "the source's float32": theirs[name], "the twin's": truth[name]}
        held = {arm: np.asarray(values, np.float64) for arm, values in arms.items()}
        broken = [arm for arm, values in held.items() if not np.all(np.isfinite(values))]
        if broken:
            found.append(f"{name} at draw {draw}: {' and '.join(broken)} values are not all finite")
            continue
        mine, own = (held[arm] - held["the twin's"] for arm in ("Dew's", "the source's float32"))
        if not (np.all(np.isfinite(mine)) and np.all(np.isfinite(own))):
            found.append(f"{name} at draw {draw}: its arms' differences from the twin overflow float64")
            continue
        whole = (_scaled_rms(mine.reshape(1, -1))[0], _scaled_rms(own.reshape(1, -1))[0])
        width = mine.shape[-1] if mine.ndim >= 2 else mine.size
        each = (_scaled_rms(mine.reshape(-1, width)), _scaled_rms(own.reshape(-1, width)))
        past = np.flatnonzero(each[0] > each[1])
        if whole[0] > whole[1]:
            found.append(f"{name} at draw {draw}: {whole[0]:.3g} from the twin where the source's float32 is "
                         f"{whole[1]:.3g}")
        elif past.size:
            row = int(past[0])
            found.append(f"{name}'s row {row} at draw {draw}: {each[0][row]:.3g} from the twin where the "
                         f"source's float32 is {each[1][row]:.3g}")
    return found


def _mapped(draw: Callable[[int], tuple[dict, dict, dict]]) -> list[str]:
    """Tier 2's verdict over its draws (`_DRAWS`), `draw(seed)` Dew's float64 tree, the source's float32
    and its twin's float64: every departure `_departed` names, none where Dew computes the source's
    function."""
    return [found for seed in range(_DRAWS) for found in _departed(*draw(seed), seed)]


def _wide_dew(record: decoder_parts.DecoderFields, variables: Variables) -> tuple[nn.Module, Variables]:
    """Dew's decoder of `record` in float64, and `variables` widened, built and read under x64, attending as
    the reference path does (`verdict_kernels`)."""
    model = models.build('causal_transformer', {**record, 'dtype': 'float64'})
    return model, jax.tree.map(lambda leaf: np.asarray(leaf, np.float64), variables)


@contextmanager
def verdict_kernels() -> Iterator[None]:
    """Within the block, Dew's decoder computes a tier 2 verdict's side: in float64 (x64), its attention
    the reference path's, which alone reads its dtype and precision (`dew.nn.attention.AttentionImpl`),
    whatever the run's context names."""
    with jax.enable_x64(new_val=True), generation.chosen(attention="reference"):
        yield


def logits_mapped(source: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
                  record: decoder_parts.DecoderFields, variables: Variables) -> list[str]:
    """Tier 2's verdict on the logits (`_mapped`): Dew's decoder of `record` in float64 over the probe's
    draws of ids (`probe_ids`) against the source's float64 twin, within the source's float32 rounding,
    `source` the two over a draw's ids (`_Source.logits`). The departures it finds, none where Dew
    computes the source's forward."""
    with verdict_kernels():
        model, held = _wide_dew(record, variables)
        # Held by this verdict alone, which a closure over its probe's arrays is (`owned_program`).
        forward = owned_program(lambda ids: model.apply(held, ids))

        def draw(seed: int):
            ids = probe_ids(_VOCAB, seed, _DRAWN)
            theirs, truth = source(ids)
            ours = np.asarray(forward(ids), np.float64)
            return {'logits': ours}, {'logits': theirs}, {'logits': truth}

        return _mapped(draw)


def _probe_gradients(model: PreTrainedModel, ids: np.ndarray, cotangent: np.ndarray, *,
                     train: bool) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The source's logits over `ids` and every trained parameter's gradient of their sum against
    `cotangent`, by the parameter's stored name, in training or eval mode, eager attention. A trained
    parameter the backward reaches no path to (one read under `torch.no_grad`, as DeepSeek V3.2's
    lightning indexer is, whose top-k selection carries no gradient) has a gradient of zeros, which torch
    leaves unset."""
    import torch

    model.train(train)
    model.zero_grad()
    logits = model(input_ids=torch.from_numpy(ids.astype(np.int64)), use_cache=False).logits
    (logits * torch.from_numpy(cotangent)).sum().backward()
    gradients = {name: (np.zeros(tuple(parameter.shape), np.float32) if parameter.grad is None
                        else parameter.grad.detach().numpy().copy())
                 for name, parameter in model.named_parameters() if parameter.requires_grad}
    model.eval()
    return logits.detach().numpy(), gradients


def _as_stored(model: PreTrainedModel, tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`tensors`, by `model`'s parameter names, as its `save_pretrained` stores them: through the reverse of
    the checkpoint conversion its load applies (`revert_weight_conversion`; a routed type's fused experts
    are stored one tensor per expert), so each lands where its parameter's stored tensor does."""
    import torch
    from transformers.core_model_loading import revert_weight_conversion

    stored = revert_weight_conversion(model, {name: torch.from_numpy(np.asarray(value))
                                              for name, value in tensors.items()})
    return {name: tensor.numpy() for name, tensor in stored.items()}


def _gradient_inputs(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The ids and float32 cotangent of the gradients' draw `seed` (`gradients_mapped`)."""
    ids = probe_ids(_VOCAB, seed, _DRAWN)
    return ids, np.random.RandomState(11 + seed).standard_normal((*_DRAWN, _VOCAB)).astype(np.float32)


def gradients_mapped(source: _Source, family: decoder_parts.DecoderFamily,
                     record: decoder_parts.DecoderFields, variables: Variables) -> list[str]:
    """Tier 2's verdict on every parameter's gradient (`_mapped`), each a leaf of its own: Dew's float64
    gradient of its logits against a drawn cotangent, against the source's float64 twin's within the
    source's float32 rounding. The source's eval-mode gradients are stored as `save_pretrained` stores its
    weights (`_as_stored`) and read into Dew's tree as they are (`translate_weights`; a gradient rearranges
    as its parameter does). The departures it finds, none where Dew computes the source's backward."""

    def stored(gradients: Mapping[str, np.ndarray], dtype: str) -> dict:
        tree = decoders.translate_weights(_as_stored(source.reference, gradients), record, family,
                                          param_dtype=dtype)
        return {'/'.join(path): np.asarray(leaf, np.float64)
                for path, leaf in flax_traverse.flatten_dict(tree['params']).items()}

    with verdict_kernels():
        model, held = _wide_dew(record, variables)

        def gradient(params, ids, cotangent):
            return jax.grad(lambda params: jnp.sum(model.apply({**held, 'params': params}, ids) * cotangent))(
                params)

        compiled = owned_program(gradient)

        def draw(seed: int):
            ids, cotangent = _gradient_inputs(seed)
            theirs = stored(_probe_gradients(source.reference, ids, cotangent, train=False)[1], 'float32')
            truth = stored(source.gradients(ids, cotangent), 'float64')
            ours = {'/'.join(path): np.asarray(leaf, np.float64) for path, leaf in flax_traverse.flatten_dict(
                compiled(held['params'], ids, cotangent.astype(np.float64))).items()}
            if set(ours) != set(theirs):
                raise _Mismatch(f"its gradients fill {sorted(set(ours) ^ set(theirs))[:4]} apart")
            return ours, theirs, truth

        return _mapped(draw)


def _trained(source: _Source, assembly: parts.Assembly, family: decoder_parts.DecoderFamily,
             record: decoder_parts.DecoderFields, name: str) -> None:
    """The training qualification of a decoder assembled from parts, beside the probe's eval logits:
    the source's training forward and gradients, its attention dropout set to zero, are its eval ones
    bitwise (no training-only behavior, a hook or another branch, that Dew's decoder lacks), and
    Dew's float64 gradients agree with its float64 twin's within its float32 rounding (`gradients_mapped`:
    no backward the forward does not show). `_Mismatch` names what differs."""
    reference = source.reference
    for path, attribute in assembly.dropouts:
        setattr(reference.get_submodule(path), attribute, 0.0)
    ids = probe_ids(_VOCAB)
    cotangent = np.random.RandomState(11).standard_normal((BATCH, LENGTH, _VOCAB)).astype(np.float32)
    trained, evaluated = (_probe_gradients(reference, ids, cotangent, train=train) for train in (True, False))
    if not (np.array_equal(trained[0], evaluated[0]) and trained[1].keys() == evaluated[1].keys()
            and all(np.array_equal(trained[1][key], evaluated[1][key]) for key in trained[1])):
        raise _Mismatch(f"{name}'s training forward or gradient differs from its eval one with its dropout "
                        "zeroed, a training behavior Dew's decoder does not have")
    with tempfile.TemporaryDirectory() as folder:
        reference.save_pretrained(folder)
        _backward(source, family, record, name, Path(folder))


def _backward(source: _Source, family: decoder_parts.DecoderFamily, record: decoder_parts.DecoderFields,
              name: str, checkpoint: Path) -> None:
    """Dew's float64 gradients over the reference's saved `checkpoint` against its float64 twin's within
    its float32 rounding (`gradients_mapped`): no backward the forward does not show. `_Mismatch` names
    what departs."""
    variables = _read(sources.load_shards(checkpoint), record, family, checkpoint)
    departed = gradients_mapped(source, family, record, variables)
    if departed:
        raise _Mismatch(f"Dew's float64 gradients depart from {name}'s float64 twin's past {name}'s own "
                        f"float32 rounding ({'; '.join(departed[:4])}), so its backward computes something "
                        "Dew's does not")


def verify_mapping(hf_config: Mapping[str, object], *, remote: Path | None = None,
                   pinned: sources.SourceReference | None = None) -> VerifiedMapping | Unmapped:
    """Check an unregistered model_type against transformers before its weights download.

    The first candidate is the decoder assembled from the registered families' parts (`PARTS`,
    `dew.interop.parts`), each read from the source's own code; the whole-family `CONVENTIONS`
    follow. `remote` is the repository whose remote code the user opted into running
    (`Pretrained.load(..., trust_remote_code=True)`): the type's config and model classes are then
    its own, by its config's `auto_map`, and `pinned` the repository, Hub commit and folder that code
    was fetched at. A verification passed before, under the same config, transformers release, Dew
    implementation and remote code at the same commit and folder, is read back without the probe
    (`_recorded`); a local directory's code, which no commit names, is verified at each load.

    transformers builds its class for the type from `shrink(hf_config)` with
    random weights (`scatter_weights`) and saves it as safetensors; each
    `CONVENTIONS` candidate whose reading takes the real config loads that
    directory and runs the probe's ids in float64. The first whose logits agree with the reference's
    float64 twin's within the reference's own float32 rounding (`logits_mapped`), and from parts whose
    every gradient does too (`gradients_mapped`), is the mapping. When several read the config and match,
    the `CONVENTIONS` order is the tie-break: each computed the probe's
    logits, so any of them is sound. With none, the type is `Unmapped`, with
    every candidate's reason and the shrunken config. A type transformers has
    no class for is refused (its repo's own code is not run), and one whose
    probe cannot run is refused as `ProbeUnavailable`.
    """
    model_type = hf_config.get('model_type')
    if not isinstance(model_type, str):
        raise ValueError("config.json states no model_type, so neither a family nor a reference "
                         "class can be chosen for it")
    from transformers import __version__
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    source = ModelSource.of(model_type, hf_config, remote, pinned)
    if model_type not in CONFIG_MAPPING and len(source.references) < len(_REMOTE_CLASSES):
        raise _refuse(model_type, f"transformers {__version__} has no class for it, and its repo's own "
                      "code is run only where the load opts in (trust_remote_code=True) and its config's "
                      f"auto_map names both {list(_REMOTE_CLASSES)}")
    held = None if source.remote is None else source
    key = _record_key(hf_config, source) if source.recordable() else None
    recorded = None if key is None else _recorded(key)
    if recorded is not None:
        return replace(recorded, source=held)
    _log.warning("tier 2: model_type %r is no registered family; verifying which convention computes it "
                 "against its %s code in float64 on a shrunken instance, its forward and its backward over "
                 "two drawn inputs: seconds, done once a type%s.", model_type,
                 'remote' if source.remote is not None else "transformers'",
                 ' and recorded' if key is not None else ' (its local code at each load)')
    verdict = _verified(hf_config, source)
    if isinstance(verdict, VerifiedMapping):
        if key is not None:
            _record(key, verdict)
        return replace(verdict, source=held)
    if source.remote is not None:
        # Tier 3 runs transformers' own classes, which a remote type has none of.
        raise _refuse(model_type, f"its remote code assembles from no known parts and follows no "
                      f"registered convention ({verdict.reasons})")
    return verdict


_VERIFIED = 'verified'
"""The directory under Dew's cache a passed verification is recorded in, one file per key."""


def _record_key(hf_config: Mapping[str, object], source: ModelSource) -> str:
    """What a verification holds for: the config, the transformers and torch releases, Dew's own
    implementation (`dew._code.whole_digest`, so any change of a reader, the shrink or a model verifies
    again) and the repository, commit and folder the remote code was fetched at (`ModelSource.pinned`), as
    one digest."""
    import importlib.metadata

    from transformers import __version__

    remote = None if source.pinned is None else asdict(source.pinned)
    return hashlib.sha256(json.dumps({'config': hf_config, 'transformers': __version__, 'remote': remote,
                                      'torch': importlib.metadata.version('torch'),
                                      'dew': whole_digest()},
                                     sort_keys=True, default=str).encode()).hexdigest()


def _recorded(key: str) -> VerifiedMapping | None:
    from dew._builds import dew_cache_dir

    path = Path(dew_cache_dir()) / _VERIFIED / key / 'mapping.json'
    if not path.is_file():
        return None
    return from_record(VerifiedMapping, _records.record(json.loads(path.read_text()), 'verified mapping'),
                       dtypes=False)


def _record(key: str, verified: VerifiedMapping) -> None:
    from dew import _files
    from dew._builds import dew_cache_dir

    directory = Path(dew_cache_dir()) / _VERIFIED / key
    _files.staged(directory, lambda staging: (staging / 'mapping.json').write_text(
        json.dumps(record_fields(verified, VerifiedMapping))))


def _verified(hf_config: Mapping[str, object], source: ModelSource,
              conventions: Sequence[tuple[str, decoder_parts.DecoderFamily]] = CONVENTIONS
              ) -> VerifiedMapping | Unmapped:
    """The probe itself (`verify_mapping`), over `conventions` (a lineage's one candidate family where
    tools/lineage_reference.py verifies a release against it)."""
    model_type = source.model_type
    reasons: dict[str, str] = {}
    candidates = []
    # Remote code is admitted by its code alone (`parts`): a whole family's convention is checked on the
    # probe's eval forward, which another training forward, gradient or rotary past the probe's sizes
    # would pass.
    for convention, family in () if source.remote is not None else conventions:
        try:
            _translate(hf_config, convention, family)
            candidates.append((convention, family))
        except _Mismatch as error:
            reasons[convention] = str(error)
    with _quiet():
        try:
            shrunk = shrink(hf_config, source)
            _Sizes.of(hf_config, source).stated('num_hidden_layers')
        except (KeyError, ValueError) as error:
            # A reader may take a config by its own names or its defaults (OPT's
            # defaults every size); the probe shrinks it by the standard names.
            raise _unavailable(model_type, f"its config states no {error.args[0]!r} the probe shrinks it "
                               "by") from error
        fields, raw_config, skeleton = _shallow_skeleton(source, shrunk)
        config, size, name = _reference_config(source, raw_config, skeleton)
        unshrunk = [(path, tuple(tensor.shape)) for path, tensor in skeleton.named_parameters()
                    if tensor.numel() > _PROBE_TENSOR]
        if unshrunk:
            raise _unavailable(model_type, f"{name} keeps {unshrunk[:3]} past the probe's {_PROBE_TENSOR} "
                               "entries a tensor: a size its shrink reads no field of, at the release's own")
        # A candidate that builds another architecture is dismissed on its
        # parameter count before its own model is run.
        sized = []
        for convention, family in candidates:
            try:
                model, record, inert, expected_size = _built(model_type, convention, family, fields)
            except _Mismatch as mismatch:
                reasons[convention] = str(mismatch)
                continue
            if expected_size == size:
                sized.append((convention, family, model, record, inert))
            else:
                reasons[convention] = (f"{name} holds {size} parameters at the probe's sizes where "
                                       f"{convention}'s model holds {expected_size}")
        # The probe runs whether or not a candidate is left, so a type no convention computes is
        # one whose shrunken model ran (`Unmapped`), and one whose model does not run is
        # `ProbeUnavailable`, whatever the candidates.
        try:
            reference = source.causal_lm(config).float()
            scatter_weights(reference)
        except Exception as error:
            raise _unavailable(model_type, f"{name} does not run its shrunken config "
                               f"({type(error).__name__}: {error})") from error
        registered = _registered(source, config)
        # A type transformers ships runs its twin in the process every such probe shares, as fresh as a new
        # one (`_twin_reset`), built by transformers' own mapping, registering nothing there; a source's
        # remote code and a type a module or script registers runs its own, which registers it.
        shipped = _shipped(model_type, registered)
        with reused("tier2-twin", _twin_reset, _TWIN_READS) if shipped else Isolated() as twin:
            probed = _Source(reference, twin)
            try:
                weights = {key: value.detach().cpu().numpy() for key, value in reference.state_dict().items()}
                if registered is not None and any(kind.__module__ == '__main__' for kind in registered):
                    # The script that defines the type's classes, imported there as spawn imports it.
                    twin.call(multiprocessing.spawn.prepare, prepared_script())
                # The config as it serializes, without the implementations a build resolved onto it (its
                # experts', its attention's), which the twin's process resolves for itself.
                twin.call(_twin_built, source, type(config), config.to_dict(), weights,
                          None if shipped else registered)
                probed.logits(probe_ids(_VOCAB))
            except Exception as error:
                raise _unavailable(model_type, f"{name} does not run its shrunken config "
                                   f"({type(error).__name__}: {error})") from error
            return _candidates(model_type, name, reasons, sized, probed, fields,
                               assembled=conventions is CONVENTIONS)


_TWIN_READS = ("OMP_", "MKL_", "OPENBLAS_", "KMP_", "GOMP_", "TORCH", "PYTORCH_", "ATEN_", "TRANSFORMERS_",
               "PYTHON")
"""The environment variables a twin's process reads as it starts that its results depend on: its math
libraries' and torch's threads and settings, transformers' and Python's own (`dew._isolated.reused`); a
test's cache directories, which the twin of a shipped type never reads, are not among them."""


def _shipped(model_type: str, registered: tuple[type, object] | None) -> bool:
    """Whether `registered` (`_registered`) is a type transformers ships: its causal LM the class
    transformers' own mapping names for `model_type` (`MODEL_FOR_CAUSAL_LM_MAPPING_NAMES`), and it and its
    config class defined in transformers, not a class a module or script registered at runtime (under a
    shipped name or its own)."""
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if registered is None:
        return False
    config_class, causal_lm = registered
    named = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(model_type)
    return (named is not None and isinstance(causal_lm, type) and causal_lm.__name__ == named
            and all(kind.__module__.startswith("transformers.") for kind in (config_class, causal_lm)))


def _registered(source: ModelSource, config: PretrainedConfig) -> tuple[type, object] | None:
    """The config class of `config` and the causal LM transformers' auto classes register for it, the
    constructor `ModelSource.causal_lm` builds by (which may return another class, a factory's), which the
    twin's process registers alike (`_twin_built`), so a type a script or a module registered at runtime
    builds there (`dew._isolated`); None for a source's remote code, which its auto classes do not
    build."""
    from transformers import MODEL_FOR_CAUSAL_LM_MAPPING

    return None if source.remote is not None else (type(config), MODEL_FOR_CAUSAL_LM_MAPPING[type(config)])


def _candidates(model_type: str, name: str, reasons: dict[str, str], sized: list, probed: _Source,
                fields: Mapping[str, object], *, assembled: bool = True) -> VerifiedMapping | Unmapped:
    """The probe's candidates against its reference and twin (`_verified`), parts first where `assembled`
    (not for a lineage's one family, whose gradients are held as an assembly's are, `_backward`): the first
    whose mapping tier 2's verdict holds, or `Unmapped` with every candidate's reason."""
    reference = probed.reference
    # The row the source's table pads, nn.Embedding's notion (Gemma's scaled table is one); a lookup
    # of another kind has no padding_idx to pad by. The reference ran, so torch is installed.
    import torch

    lookup = reference.get_input_embeddings()
    pad = lookup.padding_idx if isinstance(lookup, torch.nn.Embedding) else None
    with tempfile.TemporaryDirectory() as scratch:
        # Saved first: the parts read the checkpoint's names as its load does, over its whole
        # inventory where its conversion renames a key by another's presence (`parts.assemble`).
        reference.save_pretrained(scratch)
        assembly = None
        try:
            if not assembled:
                raise parts.Ambiguous("a lineage verifies its one candidate family alone")
            assembly = parts.assemble(reference, _saved_names(Path(scratch)))
        except parts.Ambiguous as ambiguous:
            reasons[PARTS] = str(ambiguous)
        else:
            record = assembly.fields
            try:
                model = models.build("causal_transformer", {**record, "dtype": "float32"})
            except ValueError as refused:
                # Parts each read alike may still combine into a decoder Dew refuses to build.
                reasons[PARTS] = f"Dew builds no decoder of its assembled parts ({refused})"
            else:
                sized.insert(0, (PARTS, parts.family(model_type, assembly), model, record, set()))
        if sized:
            for convention, family, model, record, inert in sized:
                try:
                    draws = _agreement(convention, family, model, record, inert, name, probed,
                                       Path(scratch), pad)
                    if convention == PARTS:
                        assert assembly is not None
                        _trained(probed, assembly, family, record, name)
                    elif not assembled:
                        # A lineage's one candidate, recorded for every load of its releases: its backward
                        # held too, as an assembly's is.
                        _backward(probed, family, record, name, Path(scratch))
                except _Mismatch as mismatch:
                    reasons[convention] = str(mismatch)
                    continue
                return VerifiedMapping(model_type, convention, name, draws, tuple(sorted(inert)))
    # Every candidate's reason in the census's order, a lineage's one candidate (no convention of it) last.
    order = (PARTS, *dict(CONVENTIONS))
    ranked = sorted(reasons, key=lambda name: order.index(name) if name in order else len(order))
    return Unmapped(model_type, {name: reasons[name] for name in ranked},
                    {**fields, 'model_type': model_type})
