"""One trained source-format export per routed decoder family, measured.

The reproduction command behind the numbers in tests/test_decoder_export.py.
Each case loads a committed tiny checkpoint through `Pretrained.load`, runs
one real `Trainer` step of plain SGD under `LMObjective`, writes the trained
weights back into the source's own tensor names with `Pretrained.save`, and
reads the export back twice: with `Pretrained.load` for the parameter tree
and the logits, and with transformers 5.16.1 for the reference logits on the
same ids. It prints what moved, what the export holds and where the two
implementations disagree.

    JAX_PLATFORMS=cpu PYTHONPATH=src:. python tools/decoder_export_reference.py

Nothing is downloaded and nothing is written outside the temporary
directory it works in. The tests import `round_trip` from here, so the
numbers below and the assertions come from one pipeline.
"""

from __future__ import annotations

import functools
import json
import math
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from torch.overrides import TorchFunctionMode

from dew.batch import Variables
from dew.interop.pretrained import Pretrained
from dew.interop.sources import load_shards
from dew.nn.kernels import generation
from dew.objectives.lm import LMObjective
from dew.objectives.routing import ExpertBalance
from dew.state import TrainState

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "hf"
RATE = 5e-2
SEED = 3


@dataclass(frozen=True)
class Case:
    """A family's fixture, the loss terms its checkpoint supports and the
    class the reference reads it with.

    `balance_rate` needs a mixture that keeps a routing bias, so only the
    sigmoid-scored families carry one; `mtp_weight` needs a configured
    prediction depth, which GLM's checkpoint is the one to ship.

    `reference_class` names the transformers class for a released
    model_type `AutoModelForCausalLM` reads no mapping for. Kimi K2 and
    Kimi K2.5 are the families that ship that way. K2's `auto_map` points
    at its own copy of DeepSeek V3's modeling code, and transformers says
    the same thing where it does read the name:
    `Kimi_K25Config.__post_init__` turns a text config of model_type
    `kimi_k2` into a `deepseek_v3` one
    (models/kimi_k25/configuration_kimi_k25.py:80-92), so
    `DeepseekV3ForCausalLM` is upstream's implementation of these weights.
    K2.5's class exists but is registered for image-text-to-text, not
    causal LM, so the case names `Kimi_K25ForConditionalGeneration` and the
    export runs on input_ids alone, which is its text half.
    `AutoModelForCausalLM` reads every other family here off its model_type.

    `orders` holds the trained logits over ORDERS residual orders
    (tests/reference_error.py's K-order rule) where one run is a coin flip:
    two tokens of qwen3_next's trained export carry most of either
    implementation's distance from float64, so each one's single runs
    spread from 0.4 to 2.7 times its RMS over the orders, and one run
    against one reached 3.84 with XLA capped to AVX, where the RMS ratio is
    0.98 (1.18 by default).

    `rate` is the step this case trains with, `RATE` unless it says
    otherwise. Torch and JAX can choose different valid indexer sets at
    equal scores. The V4 MTP-enabled step preserves the observed tied-score
    failure at 5e-3; a smaller step is not evidence resolving that failure.
    """

    name: str
    fixture: str
    balance_rate: float | None = None
    mtp_weight: float | None = None
    reference_class: str | None = None
    reference_module: str = 'transformers'
    conversion_type: str | None = None
    rate: float = RATE
    orders: bool = False
    text_only: bool = False
    """Whether the case is a bundle's language model alone (`Pretrained.load`'s `text_only`), its
    towers retained by name and written back byte for byte: a decoder export's claims are the decoder's."""


CASES = (
    Case("mixtral", "mixtral-tiny"),
    Case("qwen3_moe", "qwen3-moe-tiny"),
    Case("glm4_moe", "glm4-moe-tiny", balance_rate=1e-2, mtp_weight=0.3),
    Case("glm_moe_dsa", "glm-moe-dsa-tiny", balance_rate=1e-2, mtp_weight=0.3),
    Case("deepseek_v2", "deepseek-v2-tiny"),
    Case("deepseek_v3", "deepseek-v3-tiny", balance_rate=1e-2),
    Case("deepseek_v32", "deepseek-v32-tiny", balance_rate=1e-2),
    Case("deepseek_v4", "deepseek-v4-tiny", balance_rate=1e-2, mtp_weight=0.3, rate=5e-3),
    Case("kimi_k2", "kimi-k2-tiny", balance_rate=1e-2,
         reference_class="DeepseekV3ForCausalLM"),
    Case("kimi_k25", "kimi-k25-tiny", balance_rate=1e-2,
         reference_class="Kimi_K25ForConditionalGeneration", text_only=True),
    Case("llama4_text", "llama4-tiny"),
    Case("olmo3", "olmo3-yarn-tiny"),
    Case("qwen3_next", "qwen3-next-tiny", mtp_weight=0.3, orders=True),
    Case("opt", "opt-tiny"),
    Case("gpt_neox", "gpt-neox-tiny"),
    Case("mamba2", "mamba2-tiny"),
    Case("glm5_next", "glm5-next-tiny", balance_rate=1e-2, mtp_weight=0.3,
         reference_class="Glm5NextTextForCausalLM", reference_module="tools.hf_reference_b",
         conversion_type="glm5_next"),
)


@dataclass(frozen=True)
class Trip:
    """One family trained, exported and read back by both implementations: Dew's logits over the
    trained weights (`ours`) and the reference's over the export (`theirs`). The causal and the
    masked lifecycles (tools/masked_diffusion_export_reference.py) each add what their reference
    reports."""

    source: Pretrained
    trained: Variables
    export: Path
    ids: np.ndarray
    reloaded: Pretrained
    source_tensors: dict[str, np.ndarray] = field(repr=False)
    exported_tensors: dict[str, np.ndarray] = field(repr=False)

    @functools.cached_property
    def ours(self) -> np.ndarray:
        return logits(self.source, self.trained, self.ids)


@dataclass(frozen=True)
class RoundTrip(Trip):
    """Fixture logits for the report and residual orders. Drawn comparisons open their
    own reference once per precision, so they need no extra model loads for the report."""

    case: Case

    @functools.cached_property
    def theirs(self) -> np.ndarray:
        return reference_logits(self.case, self.export, self.ids)

    @functools.cached_property
    def truth(self) -> np.ndarray:
        return reference_logits(self.case, self.export, self.ids, wide=True)


def logits(source: Pretrained, variables: Variables, ids: np.ndarray) -> np.ndarray:
    """The source's logits over `ids` from `variables`, its forward compiled once as Dew's users run it
    (op by op, a decoder's forward compiles each of its thousands of primitives)."""
    return np.asarray(jax.jit(source.model.apply)(variables, jnp.asarray(ids, jnp.int32)), np.float32)


def train(case: Case, source: Pretrained, ids: np.ndarray):
    """One real `Trainer` step of plain SGD over the loaded checkpoint (`stepped`)."""
    balance = None if case.balance_rate is None else ExpertBalance(balance_rate=case.balance_rate)
    objective = LMObjective(source, seq_len=int(ids.shape[1]) - 1, ema_decay=None, balance=balance,
                            mtp_weight=case.mtp_weight)
    return stepped(objective, ids, case.rate)


def stepped(objective, ids: np.ndarray, rate: float):
    """One real `Trainer` step of plain SGD at `rate` of `objective`, started from the weights it
    holds. The rows are the fixture's own ids repeated to fill one batch per device, so the step
    runs on whatever devices the process has."""
    import grain.python as pygrain

    from dew.data.dataset import Loader
    from dew.training import Trainer

    count = math.lcm(int(ids.shape[0]), jax.device_count())
    rows = np.concatenate([ids] * (count // int(ids.shape[0])), axis=0)
    entries = [{"text": rows[row]} for row in range(count)]
    stream = (pygrain.MapDataset.source(entries).repeat().to_iter_dataset()
              .batch(count, drop_remainder=True))
    data = Loader(train=lambda partition: iter(stream), val=None, records=count, batch=count)
    return Trainer(objective, optax.sgd(rate), key=jax.random.key(SEED)).fit(data, steps=1, log_every=1)


def trained_export(directory: Path, export: Path, train: Callable[[Pretrained, np.ndarray], TrainState], *,
                   text_only: bool = False) -> tuple[Pretrained, np.ndarray, Variables, Pretrained]:
    """The checkpoint in `directory` loaded (a bundle's language model alone where `text_only`), trained
    one step on its own ids (`train`), its trained weights written back into the source's own tensor names
    at `export`, and the export loaded as the checkpoint was."""
    ids = np.load(directory / "input_ids.npy")
    source = Pretrained.load(str(directory), dtype="float32", text_only=text_only)
    trained = train(source, ids).variables
    source.save(export, variables=trained)
    return source, ids, trained, Pretrained.load(str(export), dtype="float32",
                                                 text_only=text_only)


def _text_half_prefixes(model) -> tuple[str, ...]:
    """Where a wrapper reference keeps the decoder a text-only claim covers.

    Kimi K2.5's reference is `Kimi_K25ForConditionalGeneration`, run on
    input_ids alone: its vision tower and projector see no input and hold
    no gradient. That is not missing participation, it is the half this
    qualifies nothing about, and the source retains those tensors byte for
    byte instead of binding them. A plain causal LM has no such half and
    names no prefix, so every parameter of it stays in scope.
    """
    inner = getattr(getattr(model, 'model', None), 'language_model', None)
    return () if inner is None else ('model.language_model.', 'lm_head.')


def _prediction_prefixes(config) -> tuple[str, ...]:
    """The declared prediction tensors omitted by the upstream trunk class."""
    if config.model_type in ('glm4_moe', 'glm_moe_dsa', 'glm5_next_text'):
        return tuple(f'model.layers.{config.num_hidden_layers + depth}.'
                     for depth in range(getattr(config, 'num_nextn_predict_layers', 0)))
    return ('mtp.',) if config.model_type == 'qwen3_next' else ()


class _StableTopK(TorchFunctionMode):
    """torch.topk with ties broken toward the lower index, like jax.lax.top_k.
    Given a `found` list, each call appends its scored rows and sorted picks."""

    def __init__(self, found: list[tuple[torch.Tensor, torch.Tensor]] | None = None):
        super().__init__()
        self.found = found

    def __torch_function__(self, func: Callable[..., object], types: Sequence[type],
                           args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None) -> object:
        keywords = {} if kwargs is None else kwargs
        if func not in (torch.topk, torch.Tensor.topk):
            return func(*args, **keywords)
        operand = args[0]
        count = args[1] if len(args) > 1 else keywords['k']
        axis = args[2] if len(args) > 2 else keywords.get('dim', -1)
        largest = args[3] if len(args) > 3 else keywords.get('largest', True)
        if not isinstance(operand, torch.Tensor) or type(count) is not int or type(axis) is not int:
            raise TypeError('top-k needs a tensor and integer k/dim')
        if largest is not True or keywords.get('out') is not None:
            raise ValueError('only descending top-k without an out buffer is supported here')
        indices = torch.argsort(operand, dim=axis, descending=True, stable=True).narrow(axis, 0, count)
        if self.found is not None:
            rows, picks = operand.detach().movedim(axis, -1), indices.movedim(axis, -1)
            self.found.append((rows.reshape(-1, rows.size(-1)), picks.reshape(-1, count).sort(-1).values))
        return torch.return_types.topk((torch.gather(operand, axis, indices), indices))


# The one module per family whose top-k reaches the logits: the sparse
# attention indexer. Everything else in the reference runs as shipped.
_INDEXERS = {
    'glm5_next_text': ('transformers.models.glm5_next.modeling_glm5_next', 'Glm5NextTextIndexer'),
    'deepseek_v4': ('transformers.models.deepseek_v4.modeling_deepseek_v4', 'DeepseekV4Indexer'),
    'glm_moe_dsa': ('transformers.models.glm_moe_dsa.modeling_glm_moe_dsa', 'GlmMoeDsaIndexer'),
    'deepseek_v32': ('transformers.models.deepseek_v32.modeling_deepseek_v32', 'DeepseekV32Indexer'),
}


@contextmanager
def lower_index_ties(model, block: torch.nn.Module | None = None,
                     classes: type[torch.nn.Module] | tuple[type[torch.nn.Module], ...] | None = None,
                     found: list[tuple[torch.Tensor, torch.Tensor]] | None = None) -> Iterator[None]:
    """Run `model` (or `block`, a bare layer of its family) with its sparse
    indexer breaking equal scores toward the lower token index, which is what
    jax.lax.top_k does and torch leaves unspecified. Families without an
    indexer run unchanged. `classes` names the modules to run so instead of
    the family's indexer, for a reference outside transformers, which has no
    config to look it up by (DeepSeek-V4-Flash-0731's inference/model.py
    `Indexer` and `Gate`); `found` collects every such top-k (`_StableTopK`)."""
    if classes is None:
        named = _INDEXERS.get(model.config.model_type)
        if named is None:
            yield
            return
        from importlib import import_module
        kinds = getattr(import_module(named[0]), named[1])
    else:
        kinds = classes
    target = model if block is None else block
    held = [(m, m.forward) for m in target.modules() if isinstance(m, kinds)]
    if not held:
        raise ValueError(f'the reference has no {kinds}')

    def stable(original):
        def forward(*args, **kwargs):
            with _StableTopK(found):
                return original(*args, **kwargs)
        return forward
    try:
        for module, original in held:
            module.forward = stable(original)
        yield
    finally:
        for module, original in held:
            module.forward = original


def reference_model(case: Case, directory: Path, dtype=None):
    """The reference implementation over the exported directory, with its
    loading report.

    A family whose released model_type transformers registers a config for
    loads through `AutoModelForCausalLM`. Kimi K2's does not exist upstream,
    so the case names the class its release's `auto_map` points at and this
    registers that class's own tensor conversion under the checkpoint's
    model_type. transformers keys the per-expert conversion by model_type,
    so without it a Kimi checkpoint's one tensor per expert would reach no
    converter and arrive unread while the fused parameters stayed random.
    The arithmetic is transformers' own either way.
    """
    import torch
    import transformers

    factory = transformers.AutoModelForCausalLM
    if case.reference_class is not None:
        from importlib import import_module

        from transformers.conversion_mapping import (
            get_checkpoint_conversion_mapping,
            register_checkpoint_conversion_mapping,
        )
        factory = getattr(import_module(case.reference_module), case.reference_class)
        model_type = json.loads((directory / "config.json").read_text())["model_type"]
        conversion = get_checkpoint_conversion_mapping(case.conversion_type or factory.config_class.model_type)
        if conversion is None:
            raise ValueError(f"no reference conversion for {model_type}")
        register_checkpoint_conversion_mapping(
            model_type, conversion, overwrite=True)
    loaded = factory.from_pretrained(
        str(directory), dtype=torch.float32 if dtype is None else dtype, local_files_only=True,
        output_loading_info=True, experts_implementation="eager")
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise TypeError("output_loading_info must return a model and its loading report")
    model, report = loaded
    for category in ("missing_keys", "mismatched_keys", "error_msgs"):
        if report.get(category):
            raise ValueError(f"reference load {category}: {report[category]}")
    unexpected = report.get("unexpected_keys", [])
    # Transformers has no GLM or Qwen prediction module: Glm4MoePreTrainedModel
    # reads the depths past num_hidden_layers as unexpected and
    # Qwen3NextPreTrainedModel ignores `^mtp.*` on load
    # (modeling_qwen3_next.py:877). Only those may remain unconsumed; an
    # unrelated tensor is an export bug. DeepSeek V4 ships a depth too and
    # reports nothing for it, so it declares no prefix here: its own class
    # filters every `mtp.` key out of the report
    # (`_keys_to_ignore_on_load_unexpected`, modeling_deepseek_v4.py:1212).
    prefixes = _prediction_prefixes(model.config)
    if any(not name.startswith(prefixes) for name in unexpected):
        raise ValueError(f"reference load unexpected tensors: {unexpected}")
    return model, report


def reference_forward(case: Case, directory: Path, *, wide: bool = False
                      ) -> Callable[[np.ndarray], np.ndarray]:
    """transformers over the exported directory on the eager path, loaded once (`reference_model`), as a
    function of ids: its logits in fp32, or `wide` in float64, the model built and run under
    `_dew_torch.precision.float64`, which widens its float32 pins too."""
    import contextlib

    import torch

    from _dew_torch.precision import float64

    precision = float64 if wide else contextlib.nullcontext
    with precision():
        model, _ = reference_model(case, directory, torch.float64 if wide else torch.float32)
    model.eval()
    model.set_attn_implementation("eager")

    def forward(ids: np.ndarray) -> np.ndarray:
        with precision(), torch.no_grad(), lower_index_ties(model):
            out = model(input_ids=torch.from_numpy(np.asarray(ids, np.int64)), use_cache=False)
        if out.logits.dtype != (torch.float64 if wide else torch.float32):
            raise TypeError(f"the reference returned {out.logits.dtype} logits")
        return out.logits.numpy()

    return forward


def reference_logits(case: Case, directory: Path, ids: np.ndarray, *, wide: bool = False) -> np.ndarray:
    """`reference_forward`'s logits over `ids`, the model loaded for them alone."""
    return reference_forward(case, directory, wide=wide)(ids)


def depth_forward(case: Case, directory: Path, *, wide: bool = False) -> Callable[[np.ndarray], np.ndarray]:
    """The released composition of the first prediction depth of the checkpoint at `directory` over the
    trunk transformers reads it with (`reference_model`), both loaded once, as a function of ids: at each
    position but the last, the depth's logits for the token after the next, read from the trunk's state there
    and the next token's embedding, as the fixtures' recorders score them (`mtp_logits.npy`); in fp32 or,
    `wide`, built and run in float64 (`_dew_torch.precision.float64`).

    GLM's depths (GLM 4.5, GLM DSA and GLM-5 Next, `hf_reference_b`'s compositions, `_glm_depth`) read the
    trunk's final normed states, as native NextN does (SGLang 97c6978: glm5_next.py:1068-1075 and
    eagle_worker_v2.py:1229-1235 pass them to the block of deepseek_nextn.py:177-187,247-298). DeepSeek V4's
    reads the trunk's raw residual streams (`_last_layer_output`) through the released MTPBlock
    (`deepseek_v4_reference.load_mtp_reference`). Every sparse indexer, the trunk's and a GLM depth's own,
    breaks equal scores toward the lower token index (`lower_index_ties`); V4's depth is one sliding layer and
    selects nothing."""
    import contextlib

    from _dew_torch.precision import float64
    # Imported before a float64 build, under which the transformers model modules they import lazily
    # (tools/hf_reference.py's GPTBigCode) failed to import.
    from tools import hf_reference_b
    from tools.deepseek_v4_reference import load_mtp_reference

    precision = float64 if wide else contextlib.nullcontext
    with precision():
        trunk, _ = reference_model(case, directory, torch.float64 if wide else torch.float32)
        trunk.eval()
        trunk.set_attn_implementation("eager")
        if trunk.config.model_type == "deepseek_v4":
            depth, states = load_mtp_reference(directory, trunk.config, trunk.dtype), _raw_streams
            ties = contextlib.nullcontext
        else:
            depth, states = _glm_depth(case, trunk, directory, hf_reference_b), _final_states
            ties = functools.partial(lower_index_ties, trunk, depth)

    def forward(ids: np.ndarray) -> np.ndarray:
        tokens = torch.from_numpy(np.asarray(ids, np.int64))
        with precision(), torch.no_grad(), lower_index_ties(trunk), ties():
            return depth(trunk, states(trunk, tokens)[:, :-1], tokens[:, 1:]).numpy()

    return forward


def _final_states(trunk, tokens: torch.Tensor) -> torch.Tensor:
    """The trunk's final normed states over `tokens`, which a GLM depth reads."""
    return trunk.model(input_ids=tokens, use_cache=False).last_hidden_state


def _raw_streams(trunk, tokens: torch.Tensor) -> torch.Tensor:
    """DeepSeek V4's raw residual streams over `tokens`, which its depth reads (`_last_layer_output`)."""
    with _last_layer_output(trunk) as streams:
        trunk.model(input_ids=tokens, use_cache=False)
    return streams[0]


@contextmanager
def _last_layer_output(model) -> Iterator[list[torch.Tensor]]:
    """The outputs of `model`'s last decoder layer, collected while the block runs: DeepSeek V4's raw
    residual streams `[B, S, H, D]`, before its collapse head and its final norm touch them, undetached, so a
    backward reaches the trunk through them."""
    captured: list[torch.Tensor] = []
    hook = model.model.layers[-1].register_forward_hook(lambda _module, _inputs, out: captured.append(out))
    try:
        yield captured
    finally:
        hook.remove()


_GLM_DEPTHS = {"glm4_moe": "glm4_moe_mtp", "glm_moe_dsa": "glm_moe_dsa_mtp",
               "glm5_next_text": "glm5_next_mtp"}
"""Each GLM trunk's depth composition in `hf_reference_b`, by the trunk's model_type."""


def _glm_depth(case: Case, trunk, directory: Path, compositions) -> torch.nn.Module:
    """The GLM composition (`_GLM_DEPTHS`, in the `compositions` module, `hf_reference_b`) of the first
    prediction depth of the checkpoint at `directory` over `trunk`, in its dtype and eval mode, holding the
    depth's released tensors (`model.layers.N.*`, N the trunk's layer count) strictly, converted as
    transformers converts the family's checkpoint (`_converted`), no tensor redrawn: GLM 4.5's and GLM DSA's
    block under `block.` beside its own norms and projection, which read the trunk's embedding and head off
    the trunk where the release copies them beside the depth; GLM-5 Next's at the depth's own top."""
    kind = trunk.config.model_type
    named = _shared_head_norm if kind == "glm5_next_text" else _glm_block_name
    depth = getattr(compositions, _GLM_DEPTHS[kind])(trunk.config).to(trunk.dtype).eval()
    held = _converted(load_shards(directory), f"model.layers.{trunk.config.num_hidden_layers}.", named,
                      case.conversion_type or kind, trunk.config)
    depth.load_state_dict(held, strict=True)
    return depth


def _shared_head_norm(name: str) -> str:
    """A depth's released tensor `name` as `hf_reference_b`'s compositions name its final norm."""
    return name.replace("shared_head.norm.", "shared_head_norm.")


def _glm_block_name(name: str) -> str | None:
    """A GLM 4.5 or GLM DSA depth's released tensor `name` as `hf_reference_b.GlmMTP` names it: its own
    norms and projection as they are, its decoder block's under `block.`, and None for the copies of the
    trunk's embedding and head, which the composition reads off the trunk."""
    if name in ("embed_tokens.weight", "shared_head.head.weight"):
        return None
    name = _shared_head_norm(name)
    own = name.split(".")[0] in ("enorm", "hnorm", "eh_proj", "shared_head_norm")
    return name if own else f"block.{name}"


def _converted(tensors: dict[str, np.ndarray], prefix: str, named: Callable[[str], str | None],
               conversion: str, config) -> dict[str, torch.Tensor]:
    """The `tensors` under `prefix`, named as the module reading them names each (`named`, None for one it
    does not read), converted as transformers converts the family's checkpoint (`conversion`'s rules: one
    tensor per expert stacked into the fused bank), for that module's `load_state_dict`."""
    from concurrent.futures import Future
    from copy import deepcopy

    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.core_model_loading import WeightConverter, dot_natural_key

    rules = get_checkpoint_conversion_mapping(conversion)
    if rules is None:
        raise ValueError(f"{conversion} has no reference checkpoint conversion")
    prepared: dict[str, torch.Tensor] = {}
    pending: dict[str, WeightConverter] = {}
    for source_name in sorted((name for name in tensors if name.startswith(prefix)), key=dot_natural_key):
        name = named(source_name.removeprefix(prefix))
        if name is None:
            continue
        value = torch.from_numpy(tensors[source_name])
        for rule in rules:
            target, matched = rule.rename_source_key(name)
            if matched is None:
                continue
            if isinstance(rule, WeightConverter):
                converter = pending.setdefault(target, deepcopy(rule))
                future: Future[torch.Tensor] = Future()
                future.set_result(value)
                converter.add_tensor(target, name, matched, future)
                break
            name = target
        else:
            prepared[name] = value
    for target, converter in pending.items():
        # Each target's one tensor, which transformers' conversion base types as a list of them.
        for key, value in converter.convert(target, config=config).items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{target}'s conversion gave {type(value).__name__} for {key}, not a tensor")
            prepared[key] = value
    return prepared


def round_trip(case: Case, workspace: Path) -> RoundTrip:
    """`case` loaded, trained for one step, exported and read back."""
    directory, export = FIXTURES / case.fixture, workspace / case.name
    source, ids, trained, reloaded = trained_export(directory, export, functools.partial(train, case),
                                                    text_only=case.text_only)
    return RoundTrip(source=source, trained=trained, export=export, ids=ids, reloaded=reloaded,
                     source_tensors=load_shards(directory), exported_tensors=load_shards(export), case=case)


def moved(trip: RoundTrip) -> dict[str, float]:
    """How far the trained export moved from the checkpoint, by tensor kind.

    Only the kinds this checkpoint names appear: a dense family holds no
    expert and no router, Mixtral routes every layer and holds no dense
    feed-forward, and DeepSeek V4's only unrouted feed-forward is its
    shared expert. Llama 4 spells its feed-forward `feed_forward` where
    most say `mlp`, V4 spells the block's halves `attn` and `ffn` and its
    embedding `embed`, OPT its feed-forward `fc1` and `fc2`, GPT-NeoX its
    attention `attention` and its embedding `embed_in`, Mamba 2 holds a
    state-space `mixer` where the others attend, and a wrapper repo nests
    the decoder's own names under its language model.

    Only bound tensors are measured. A retained one carries its source
    bytes out by construction, which
    `test_every_source_tensor_is_bound_or_retained_and_written_back` holds
    to account, and a training step cannot move it. A family that binds no
    layout (GPT-NeoX) writes every tensor through the decoder export's own
    encoder, so all of them are measured.
    """
    bound = ({layout.name for layout in trip.source.weight_layouts}
             or set(trip.source_tensors) - set(trip.source.retained_tensors))
    kinds = {"embedding": lambda name: name.endswith(("embed_tokens.weight", "embed.weight",
                                                      "embed_in.weight", "embeddings.weight")),
             "attention": lambda name: ".self_attn." in name or ".attn." in name or ".attention." in name,
             "mixer": lambda name: ".mixer." in name,
             "feedforward": lambda name: (
                 (".mlp." in name or ".feed_forward." in name or ".ffn." in name
                  or ".fc1." in name or ".fc2." in name)
                 and ".experts." not in name
                 and not name.endswith(("mlp.gate.weight", "router.weight",
                                        "ffn.gate.weight", "ffn.gate.bias", "ffn.gate.tid2eid"))),
             "expert": lambda name: ".experts." in name,
             "router": lambda name: name.endswith(("mlp.gate.weight", "router.weight",
                                                   "ffn.gate.weight",
                                                   "block_sparse_moe.gate.weight")),
             "balancing bias": lambda name: name.endswith(("e_score_correction_bias",
                                                           "ffn.gate.bias"))}
    distances = {}
    for kind, belongs in kinds.items():
        moves = [float(np.max(np.abs(trip.exported_tensors[name].astype(np.float32)
                                     - tensor.astype(np.float32))))
                 for name, tensor in trip.source_tensors.items()
                 if name in bound and belongs(name)]
        if moves:
            distances[kind] = max(moves)
    return distances


def _bare(name: str) -> str:
    """`name` without the nesting prefixes the two sides disagree on.

    The reversal keys a gradient the way the module tree is named, which
    is not always how the release spells the same tensor: DeepSeek V4
    holds its stack at `layers.N.*` with no `model.`, and Kimi K2.5's
    `model.language_model.X` is the source's `language_model.model.X`.
    Only those prefixes move, so both sides are indexed with them
    stripped and a collision is raised rather than guessed at.
    """
    parts = name.split('.')
    while parts[:1] in (['model'], ['language_model']):
        parts.pop(0)
    return '.'.join(parts)

def _indexed[V](named: Iterable[tuple[str, V]]) -> dict[str, tuple[str, V]]:
    """`named` by bare name, refusing two that share one."""
    held: dict[str, tuple[str, V]] = {}
    for name, value in named:
        key = _bare(name)
        if key in held:
            raise ValueError(f'{name!r} and {held[key][0]!r} share the bare name {key!r}')
        held[key] = (name, value)
    return held


def _reference_gradients(trip: RoundTrip, *, wide: bool = False):
    """The reference's gradients of the same loss, in fp32 or `wide` in
    float64 (`reference_logits`'s float64): `upstream` by module name,
    `converted` by the release's own tensor names through transformers'
    reversal (and the release spellings DeepSeek V4 and Kimi K2.5 use), and
    the prefixes an MTP depth owns, which are not compared. The reference is
    checked to hold a gradient for every parameter the trunk loss reaches
    and none for the ones it does not."""
    import contextlib

    import torch

    from _dew_torch.precision import float64

    with float64() if wide else contextlib.nullcontext():
        model, _ = reference_model(trip.case, FIXTURES / trip.case.fixture,
                                   torch.float64 if wide else torch.float32)
        model.train(False)
        model.set_attn_implementation("eager")
        labels = torch.from_numpy(np.asarray(trip.ids, np.int64))
        model(input_ids=labels, labels=labels, use_cache=False).loss.backward()
    from transformers.core_model_loading import revert_weight_conversion

    parameters = dict(model.named_parameters())
    prediction_prefixes = _prediction_prefixes(model.config)
    text_half = _text_half_prefixes(model)
    excluded = {name for name in parameters
                if '.indexer.' in name or name.startswith(prediction_prefixes)
                or (text_half and not name.startswith(text_half))}
    unexpected_missing = {name for name, parameter in parameters.items()
                          if parameter.requires_grad and parameter.grad is None and name not in excluded}
    unexpected_present = {name for name in excluded if parameters[name].grad is not None}
    if unexpected_missing or unexpected_present:
        raise ValueError(f'reference gradient participation differs: missing {sorted(unexpected_missing)}, '
                         f'excluded but present {sorted(unexpected_present)}')
    upstream = {name: parameter.grad for name, parameter in parameters.items()
                if parameter.grad is not None}
    # The inverse converter processes every supplied upstream name, including
    # unmatched pass-throughs (core_model_loading.py:1833-1860). Check its
    # scalar count as well, so a rename collision cannot silently drop data.
    converted = revert_weight_conversion(model, upstream)
    if sum(value.numel() for value in upstream.values()) != sum(value.numel() for value in converted.values()):
        raise ValueError('reference gradient conversion lost or duplicated scalar entries')

    # The reversal writes the checkpoint spelling of the model_type it was
    # handed, which is not always the release's own: DeepSeek V4 names the
    # block's halves `attn`/`ffn`, and Kimi K2.5's repo holds its text
    # stack at `layers.N` where the reversal writes `blocks.N`.
    if model.config.model_type == 'deepseek_v4':
        from tools.deepseek_v4_reference import deepseek_v4_source_name
        converted = {deepseek_v4_source_name(name): value for name, value in converted.items()}
    elif model.config.model_type == 'kimi_k25':
        converted = {name.replace('.blocks.', '.layers.'): value
                     for name, value in converted.items()}
    return upstream, converted, prediction_prefixes


def gradient_parity(trip: RoundTrip) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The two implementations' gradients of the mean next-token cross
    entropy over the source checkpoint, per source tensor, each one's
    deviation from the reference's gradient in float64, entry by entry
    relative to max(1, |truth|): (ours, theirs).

    Each bound layout writes dew's gradient tree back into the source's
    own tensor layout the way the export writes the weights, so the same
    slices, transposes and concatenations that carry a trained weight out
    carry its gradient to the reference's `.grad`. A per-expert tensor
    reads its slice of the reference's fused `experts.gate_up_proj` and
    `experts.down_proj`, the parameters transformers converts them into.
    Tensors the reference holds no gradient for (an MTP depth, the
    balancing bias buffer, the indexer it runs under no_grad) are not
    compared.

    Every gradient is keyed the way a checkpoint is written back, by the
    reversal transformers saves through
    (`core_model_loading.revert_weight_conversion`), so a release whose
    names are not its module names at all — DeepSeek V4 spells the block's
    halves `attn` and `ffn` and its experts `w1`/`w2`/`w3` — is named the
    way the source and every binding name it, per-expert tensors included.
    What the reversal keeps is the module tree's own nesting prefix, which
    a release need not carry: V4 holds its stack at `layers.N.*` and Kimi
    K2.5's `model.language_model.X` is the source's `language_model.model.X`.
    Only those prefixes move, so both sides are indexed with them stripped,
    a collision there is raised rather than guessed at, and the two indexes
    must be a bijection.
    """
    if trip.case.name == 'deepseek_v4' and trip.case.mtp_weight is not None:
        return v4_training_gradient_parity(trip)
    import torch

    source = trip.source
    ids = jnp.asarray(trip.ids, jnp.int32)

    def loss(variables):
        logits = jnp.asarray(source.model.apply({**source.variables, "params": variables}, ids),
                             jnp.float32)
        return -jnp.mean(jnp.take_along_axis(
            jax.nn.log_softmax(logits[:, :-1], axis=-1), ids[:, 1:, None], axis=-1))

    # Compiled once as a training step runs it, not op by op.
    grads = {"params": jax.jit(jax.grad(loss))(source.variables["params"])}
    upstream, converted, prediction_prefixes = _reference_gradients(trip)
    upstream_truth, truths, _ = _reference_gradients(trip, wide=True)
    # Prediction-owned serialized embedding/head copies alias trunk leaves;
    # exclude their declared source prefix as well as independent MTP paths.
    layouts = _indexed(
        (layout.name, layout) for layout in source.weight_layouts
        if layout.paths[0][0] == 'params' and 'indexer' not in layout.paths[0]
        and not layout.paths[0][1].startswith('mtp_')
        and not layout.name.startswith(prediction_prefixes))
    # The reversal keys a gradient by the checkpoint spelling of the
    # model_type it was handed, which is not always the release's: Kimi
    # K2.5's text stack is `layers.N` in its repo and `blocks.N` through
    # the reversal. A tensor the reversal only renamed is the parameter
    # itself, so where the module tree already names it the way a binding
    # does, that name stands; what the reversal built rather than passed
    # through, a fused expert kernel split apart, keeps the name it was
    # built under.
    named = {id(grad): name for name, grad in upstream.items() if _bare(name) in layouts}
    reference = _indexed((named.get(id(value), name), value)
                        for name, value in converted.items())
    if set(reference) != set(layouts):
        raise ValueError(f'gradient source/layout bijection differs: '
                         f'upstream only {sorted(reference[key][0] for key in set(reference) - set(layouts))}, '
                         f'Dew only {sorted(layouts[key][0] for key in set(layouts) - set(reference))}')
    for layout in source.weight_layouts:
        path = layout.paths[0]
        if path[0] == 'params' and ('indexer' in path or path[1].startswith('mtp_')):
            if np.any(layout.export(grads) != 0):
                raise ValueError(f'{layout.name} has an unexpected trunk-loss gradient')
    named_truth = {id(grad): name for name, grad in upstream_truth.items() if _bare(name) in layouts}
    truth = _indexed((named_truth.get(id(value), name), value) for name, value in truths.items())
    if set(truth) != set(reference):
        raise ValueError('the float64 reference names its gradients otherwise than the fp32 one')
    errors = {}
    for key, (_, upstream_grad) in reference.items():
        name, layout = layouts[key]
        ours = layout.export(grads)
        theirs = upstream_grad.to(torch.float32).numpy()
        if ours.shape != theirs.shape:
            raise ValueError(f'{name} gradient shapes differ: {ours.shape} versus {theirs.shape}')
        errors[name] = _from_truth(ours, theirs, truth[key][1].to(torch.float64).numpy())
    return errors


def _from_truth(ours, theirs, truth) -> tuple[np.ndarray, np.ndarray]:
    """`ours` and `theirs` each as `(gradient - truth) / max(1, |truth|)`, flat."""
    scale = np.maximum(1.0, np.abs(truth))
    return (np.ravel((np.asarray(ours, np.float64) - truth) / scale),
            np.ravel((np.asarray(theirs, np.float64) - truth) / scale))


def v4_training_gradient_parity(trip: RoundTrip) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Actual LMObjective gradients, including V4's raw-stream prediction loss,
    each one's distance from the reference's in float64 (`gradient_parity`).

    The CPU reference composes unchanged Transformers modules according to
    the released inference/model.py MTPBlock. Name coverage is the full
    loaded parameter tree, except selector parameters proven to have no
    gradient through top-k; missing reference gradients are errors.
    """
    import contextlib

    import torch
    from transformers.core_model_loading import revert_weight_conversion

    from _dew_torch.precision import float64
    from dew.objectives.base import Step
    from tools.deepseek_v4_reference import deepseek_v4_source_name, load_mtp_reference

    source, case = trip.source, trip.case
    weight = case.mtp_weight
    if weight is None:
        raise ValueError('V4 training gradient comparison requires mtp_weight')
    objective = LMObjective(source, seq_len=trip.ids.shape[1] - 1, ema_decay=None,
                            mtp_weight=case.mtp_weight)
    step = Step(step=jnp.asarray(0), key=jax.random.key(SEED), ema=None)
    batch = {'text': jnp.asarray(trip.ids, jnp.int32)}

    def loss(variables):
        return objective.scalar_loss({**source.variables, 'params': variables}, batch, step)[0]

    gradients = jax.jit(jax.grad(loss))(source.variables['params'])

    def reference(*, wide: bool):
        """The reference's gradients by source name, fp32 or `wide` in float64."""
        with float64() if wide else contextlib.nullcontext():
            model, _ = reference_model(case, FIXTURES / case.fixture, torch.float64 if wide else None)
            model.eval()
            model.set_attn_implementation('eager')
            depth = load_mtp_reference(FIXTURES / case.fixture, model.config, model.dtype)
            tokens = torch.from_numpy(trip.ids.astype(np.int64))
            with _last_layer_output(model) as streams:
                logits = model(input_ids=tokens[:, :-1], use_cache=False).logits
            predicted = depth(model, streams[0][:, :-1], tokens[:, 1:-1])
            denominator = tokens[:, 1:].numel()
            main_loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), reduction='sum')
            prediction_loss = torch.nn.functional.cross_entropy(
                predicted.reshape(-1, predicted.shape[-1]), tokens[:, 2:].reshape(-1), reduction='sum')
            reference_loss = (main_loss + weight * prediction_loss) / denominator
            reference_loss.backward()

        def converted(reference):
            grads = {name: parameter.grad for name, parameter in reference.named_parameters()
                     if parameter.grad is not None}
            return {deepseek_v4_source_name(name): value
                    for name, value in revert_weight_conversion(reference, grads).items()}

        expected = converted(model)
        for name, value in converted(depth.reference_model).items():
            if name.startswith('layers.0.'):
                expected['mtp.0.' + name.removeprefix('layers.0.')] = value
            elif name.startswith('hc_head_') or name == 'norm.weight':
                expected['mtp.0.' + name] = value
        for name in ('e_proj', 'h_proj', 'enorm', 'hnorm'):
            for leaf, parameter in getattr(depth, name).named_parameters():
                if parameter.grad is not None:
                    expected[f'mtp.0.{name}.{leaf}'] = parameter.grad
        return expected

    # A loss read otherwise than the reference's moves every gradient by far more than its rounding.
    expected, truth = reference(wide=False), reference(wide=True)
    layouts = {layout.name: layout for layout in source.weight_layouts
               if layout.paths[0][0] == 'params' and 'indexer' not in layout.paths[0]}
    if set(expected) != set(layouts) or set(truth) != set(layouts):
        raise ValueError(f"V4 gradient coverage mismatch: missing {sorted(set(layouts) - set(expected))}, "
                         f"unexpected {sorted(set(expected) - set(layouts))}")
    errors = {}
    for name, layout in layouts.items():
        errors[name] = _from_truth(layout.export({'params': gradients}),
                                   expected[name].detach().float().numpy(),
                                   truth[name].detach().to(torch.float64).numpy())
    for layout in source.weight_layouts:
        if layout.paths[0][0] == 'params' and 'indexer' in layout.paths[0]:
            if np.any(layout.export({'params': gradients}) != 0):
                raise ValueError(f'{layout.name} differentiates through discrete selection')
    return errors


def measure(trip: RoundTrip) -> dict[str, object]:
    """The row this tool prints for one family."""
    ours, theirs = trip.ours, trip.theirs
    indexed = [layout for layout in trip.source.weight_layouts if layout.expert_index is not None]
    return {"source tensors": len(trip.source_tensors),
            "bound": len(trip.source.weight_layouts),
            "indexed experts": len(indexed),
            "retained": len(trip.source.retained_tensors),
            "exported": len(trip.exported_tensors),
            "argmax equal": bool(np.array_equal(np.argmax(ours, -1), np.argmax(theirs, -1))),
            "max |logit difference|": float(np.max(np.abs(ours - theirs))),
            "rms ratio to the reference's fp32": float(
                np.sqrt(np.mean((ours - trip.truth) ** 2)) / np.sqrt(np.mean((theirs - trip.truth) ** 2)))}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="dew-decoder-export-") as workspace:
        for case in CASES:
            trip = round_trip(case, Path(workspace))
            row = " ".join(f"{key} {value}" for key, value in measure(trip).items())
            moves = ", ".join(f"{kind} {value:.3e}" for kind, value in moved(trip).items())
            print(f"{case.name:13s} {row} | moved: {moves}")


if __name__ == "__main__":
    with generation.chosen(attention="reference"):
        import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
