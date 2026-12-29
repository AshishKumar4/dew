"""The tiny decoder, the parameter-tree view and the weight draws several model tests share."""

import dataclasses
import functools
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
from lane_environment import outside_suite
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict

from dew.inference import RunProcessor, TextGeneration
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.looping import refined_point
from dew.nn.diffusion_gemma import DiffusionGemma
from dew.nn.mixers import AttentionMixer
from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
from dew.nn.mixers.mamba2 import Mamba2Mixer
from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer
from dew.nn.mla import MLAMixer
from dew.nn.pass_rules import bank_point
from dew.nn.protocols import REFINEMENT
from dew.sampling import Sampling

TINY_DECODER = {"emb_features": 32, "num_layers": 2, "num_heads": 4, "mlp_features": 64, "max_seq_len": 16}
"""A causal transformer 32 wide, two layers of four heads; each test file adds
its own vocabulary and any field its claim turns on."""


class Shifted(CausalTransformer):
    """A user's decoder that declares a field of its own, which no family's config states."""

    shift: float = 0.0


class Doubled(CausalTransformer):
    """A user's decoder that declares no field of its own and computes otherwise: its first layer reads its
    embeddings scaled twice."""

    def scaled_embeddings(self, x):
        return 2 * super().scaled_embeddings(x)


class ScaledBlock(DiffusionGemma):
    """A user's block decoder that declares a field of its own and computes otherwise: its canvas forward,
    which a block generation's every step calls, scaled by `factor`."""

    factor: float = 2.0

    def __call__(self, tokens, **fields):
        return self.factor * super().__call__(tokens, **fields)


def as_subclass[ModuleT: nn.Module](model: nn.Module, subclass: type[ModuleT], **fields) -> ModuleT:
    """`model`'s fields as an instance of `subclass`, beside its own `fields`."""
    held = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)
            if field.init and field.name not in ("parent", "name")}
    return subclass(**held, **fields)


class Decorator(Protocol):
    """A function's decorator that keeps its signature."""

    def __call__[**Given, Value](self, function: Callable[Given, Value], /) -> Callable[Given, Value]: ...


def under_kernels(**kernels: str) -> Decorator:
    """A decorator running its function, a test's, a fixture's or an arm's, with the kernel choices
    `kernels` names (`generation.chosen`): JAX keys its trace and compile caches on the choices, so a
    jitted function traces inside. A generator's body runs after the call returns, outside them: a yielding
    fixture names its choices around its steps."""
    from dew.nn.kernels import generation

    def chosen[**Given, Value](function: Callable[Given, Value]) -> Callable[Given, Value]:
        @functools.wraps(function)
        def run(*arguments: Given.args, **keywords: Given.kwargs) -> Value:
            with generation.chosen(**kernels):
                return function(*arguments, **keywords)
        return run
    return chosen


def stacked_as(scan: str) -> Decorator:
    """A function run with every decoder's stack compiled as `scan` names (`layer_scan`)."""
    return under_kernels(layer_scan=scan)


def unrolled[**Given, Value](function: Callable[Given, Value]) -> Callable[Given, Value]:
    """`function` with every decoder's stack a layer at a time, an arm against the scanned stack
    (`scanning`)."""
    return stacked_as("plain")(function)


def scanning[**Given, Value](function: Callable[Given, Value]) -> Callable[Given, Value]:
    """`function` with every decoder's stack scanned, an arm against the stack a layer at a time
    (`unrolled`)."""
    return stacked_as("scanned")(function)


def attending(kernel: str) -> Decorator:
    """A test, fixture or function run with every attention layer it traces on `kernel` (`attention`, as a
    run's `Diagnostics.kernels` names it; a model's own `attention_impl` before row 11938)."""
    return under_kernels(attention=kernel)


def stacked(scanned: bool):
    """The block within which every decoder's stack runs scanned or unrolled a layer at a time, its default
    (`generation.chosen(layer_scan=...)`): a test's arm of either."""
    from dew.nn.kernels import generation

    return generation.chosen(layer_scan="scanned" if scanned else "plain")


def ids_beside(variables, vocab_size: int, shape: tuple[int, ...] = (2, 8)):
    """A check-1 draw of a decoder's arms: seed `seed`'s `variables` and token ids of `shape` below
    `vocab_size`, drawn by the seed."""
    return lambda seed: (variables, jax.random.randint(jax.random.key(seed), shape, 0, vocab_size))


def recorded_site(path: Path, site: str, inputs_of, truth_fn):
    """A summarized recording's `site` at `path` (`tools/recorded_references.record_case`): its draw,
    recorded reference and truth over its declared seeds, Dew's float64 run `truth_fn` its truth, held to
    the recording's sketch (`indexed_recording`), and the seed count."""
    from reference_error import declared_seeds, indexed_recording, recording

    seeds = declared_seeds(path)[site]
    return (*indexed_recording(recording(path), site, seeds, inputs_of=inputs_of, truth_fn=truth_fn), seeds)


def model_draw(model, shape: tuple[int, ...], vocab: int):
    """Check 1's draw for `model` (tests/reference_error.py): a seed's variables and `shape` tokens below
    `vocab`, the variables initialized compiled."""
    init = jax.jit(lambda *args: nn.unbox(model.init(*args)))

    def draw(seed):
        ids = jax.random.randint(jax.random.fold_in(jax.random.key(1), seed), shape, 0, vocab)
        return init(jax.random.fold_in(jax.random.key(0), seed), ids), ids
    return draw


def draft_taps(model: nn.Module, variables, ids):
    """A block drafter's context over `ids`: the taps its target's forward records (`draft_context`)."""
    _, state = model.apply(variables, ids, mutable=["prediction_inputs"])
    return model.apply(variables, state["prediction_inputs"], method="draft_context")


def with_logit_cotangent(draw, vocab: int, salt: int):
    """`draw` (`model_draw`'s) with a cotangent on the logits drawn with each seed's variables and
    tokens, float32 normals, for a gradient site's `reference_error.with_gradients`; `salt` keeps one
    site's draws its own."""
    def drawn(seed):
        variables, ids = draw(seed)
        cotangent = np.random.default_rng([salt, seed]).normal(size=(*ids.shape, vocab))
        # A JAX array, as the arms' other inputs are: a NumPy leaf would have the gate trace every arm
        # once more to refuse a NumPy reference (`arm_forms._refuse_numpy_arms`), which these arms are not.
        return variables, ids, jnp.asarray(cotangent.astype(np.float32))
    return drawn


def compiled_apply(model: nn.Module, variables, *inputs, **options):
    """`model.apply(variables, *inputs, **options)` as one program: a scanned stack's eager call compiles
    its scan apart and runs the rest a primitive at a time, rounding as neither program does, so two
    forms a contract holds bit for bit compare as the programs a run compiles (row 12078)."""
    return jax.jit(functools.partial(model.apply, **options))(variables, *inputs)


def allocated_cache(model, variables, rows: int):
    """`model`'s zeroed decode cache for `rows` sequences under `variables` (`CausalTransformer.init_cache`,
    whose dummy token writes nothing)."""
    _, made = model.apply(variables, rows, method=CausalTransformer.init_cache, mutable=['cache'])
    return made['cache']


@functools.cache
def decode_steps(model, compiled=jax.jit):
    """`model`'s decode cache made for a count of rows, and its decode step from a cache, each one
    program `compiled` compiles (`jax.jit`, or the gate's `without_ynn` for a check between two Dew
    arms): `made(variables, rows)` the cache (`allocated_cache`), `step(variables, cache, ids, **given)` the
    logits and the cache after them, `given` the call's other inputs (its `attention_mask`, its groups)."""
    def made(variables, rows):
        return allocated_cache(model, variables, rows)

    def step(variables, cache, ids, **given):
        logits, mutated = model.apply({**variables, 'cache': cache}, ids, decode=True, mutable=['cache'],
                                      **given)
        return logits, mutated['cache']
    return compiled(made, static_argnums=1), compiled(step)


def decode_with(steps, params, prompt, rest, *, prefilled: bool = False):
    """Prefill `prompt`, then feed `rest` one token at a time through `steps` (`(made, step)` from
    `decode_steps`): [B, 1 + len(rest), V], or with `prefilled` every prefill position's logits too,
    [B, len(prompt) + len(rest), V]. Reads no `@functools.cache` global, so a check-1 arm calling it has a
    statement (`truths_ahead.arm_role`)."""
    made, step = steps
    logits, cache = step(params, made(params, prompt.shape[0]), prompt)
    outputs = [logits if prefilled else logits[:, -1:]]
    for position in range(rest.shape[1]):
        logits, cache = step(params, cache, rest[:, position:position + 1])
        outputs.append(logits[:, -1:])
    return jnp.concatenate(outputs, axis=1)


def decode_logits(model, params, prompt, rest, steps=None, *, prefilled: bool = False):
    """Prefill `prompt`, then feed `rest` one token at a time: [B, 1 + len(rest), V], or with `prefilled`
    every prefill position's logits too, [B, len(prompt) + len(rest), V]; by `steps`, the model's compiled
    cache and step where its caller holds them (`decode_steps`)."""
    return decode_with(steps or decode_steps(model), params, prompt, rest, prefilled=prefilled)


def two_documents(rng: np.random.Generator, rows: int, length: int):
    """The `Coordinates` of `rows` packed rows of `length` tokens: two documents a row, the second
    starting at a column `rng` draws for each row, and the last row's final three slots padding."""
    from dew.layout import coordinates

    segments = np.ones((rows, length), np.int32)
    positions = np.zeros((rows, length), np.int32)
    for row in range(rows):
        boundary = int(rng.integers(3, length - 3))
        segments[row, boundary:] = 2
        positions[row, :boundary] = np.arange(boundary)
        positions[row, boundary:] = np.arange(length - boundary)
    segments[-1, -3:] = 0
    return coordinates(segments=segments, positions=positions, max_segments=length, right_padded=True, xp=np)


def floating_gradient(call: Callable, variables, cotangent) -> dict:
    """The gradient of `<call(variables), cotangent>` in every floating parameter of `variables`, by
    path; integer parameters are held as they are."""
    flat = flatten_dict(variables["params"])
    floats = {path: leaf for path, leaf in flat.items() if jnp.issubdtype(leaf.dtype, jnp.inexact)}
    held = {path: leaf for path, leaf in flat.items() if path not in floats}

    def loss(trained):
        return jnp.sum(call({**variables, "params": unflatten_dict({**held, **trained})}) * cotangent)

    return jax.grad(loss)(floats)


def decode_through(module: nn.Module, variables, hidden, prefill: int):
    """`module` over `hidden` through its decode cache: the call that allocates the cache, then the
    first `prefill` tokens at once, then one token a step. Returns the outputs joined along the
    sequence, the cache as allocated and the cache after the last step."""
    from dew.nn.inputs import MixerCall

    step = MixerCall(decode=True)
    allocated = module.apply(variables, hidden[:, :1], step, mutable=["cache"])[1]
    out, cache = module.apply({**variables, **allocated}, hidden[:, :prefill], step, mutable=["cache"])
    outputs = [out]
    for position in range(prefill, hidden.shape[1]):
        out, cache = module.apply({**variables, **cache}, hidden[:, position:position + 1], step,
                                  mutable=["cache"])
        outputs.append(out)
    return jnp.concatenate(outputs, axis=1), allocated["cache"], cache["cache"]


def called_outputs(forward: Callable[[int], jax.Array], calls: Sequence[tuple[int, int]], *,
                   xp=jnp) -> jax.Array:
    """A sequence's outputs at the shapes a cached rollout's `calls` compute them, each `(lo, hi)` a call
    over positions `lo` to `hi`, `forward(n)` a forward over the sequence's first `n` positions: each
    call's positions from a forward of its own over the sequence up to the call's last, at the width
    the call reads (ledger 1543, the gate's ruling: a call's reference at the shapes the call computes,
    where one forward over the whole sequence would compute every call's products at one row count,
    which a GPU's kernel rounds apart by row count). Joined along the sequence, as one forward over it
    would be; a float64 truth, whose products round alike at every shape, reads that one forward. Joined
    by `xp`'s concatenation: NumPy's for a reference's float64 arrays, which JAX would narrow outside x64."""
    return xp.concatenate([forward(hi)[:, lo:hi] for lo, hi in calls], axis=1)


def stepped_outputs(forward: Callable[[int], jax.Array], length: int, prefill: int, *, xp=jnp) -> jax.Array:
    """A sequence's outputs `[B, length, ...]` at the shapes a cached decode computes them (`called_outputs`,
    joined by `xp`), `forward(n)` a forward over its first `n` positions: a prefill of its first `prefill`
    positions, then one position a step."""
    return called_outputs(forward, [(0, prefill), *((position, position + 1)
                                                     for position in range(prefill, length))], xp=xp)


def as_stepped(forward: Callable[[jax.Array], jax.Array], sequence: jax.Array, prefill: int) -> jax.Array:
    """`forward`'s outputs over `sequence` `[B, S, ...]` at the shapes a cached decode computes them
    (`stepped_outputs`)."""
    return stepped_outputs(lambda length: forward(sequence[:, :length]), sequence.shape[1], prefill)


def prefixes_forward(model: nn.Module, prefill: int):
    """`model`'s whole forward over each prefix of its tokens past `prefill`, at the shapes a cached decode
    computes them (`as_stepped`), a function of the variables and the tokens: a cached decode's reference."""
    forward = jax.jit(model.apply)
    return lambda variables, ids: as_stepped(lambda held: forward(variables, held), ids, prefill)


def serving_truth(served, canonical: nn.Module) -> tuple[nn.Module, dict]:
    """The unquantized model over its served weights. Multiply integer codes by their scales
    in float64 before the reference forward, independently of the serving kernels."""
    from dew.quantization import Annotated

    def value(node):
        if isinstance(node, Annotated):
            import qwix

            return np.asarray(qwix.dequantize(node.array.astype(jnp.float64)), np.float64)
        leaf = np.asarray(node)
        return leaf.astype(np.float64, copy=False) if np.issubdtype(leaf.dtype, np.floating) else leaf

    with jax.enable_x64(new_val=True):
        weights = jax.tree.map(value, dict(served.variables),
                               is_leaf=lambda node: isinstance(node, Annotated))
    return canonical.clone(dtype=jnp.float64), weights


def float64_twin(model: nn.Module) -> nn.Module:
    """`model` computing in float64, its own `dtype` and every module it
    holds: the truth a float32 run's rounding is measured from."""
    fields = [field.name for field in dataclasses.fields(model) if field.name not in ("parent", "name")]
    held = {name: float64_twin(getattr(model, name)) for name in fields
            if isinstance(getattr(model, name), nn.Module)}
    return model.clone(**held, **({"dtype": jnp.float64} if "dtype" in fields else {}))


def assert_forwards_alike(forward: Callable, reference: tuple[nn.Module, dict], draw: Callable, label: str, *,
                          seeds: int, read: Callable = lambda output: output) -> None:
    """`forward`, one of Dew's paths to `reference`'s function (a loop of one pass, an adapter at zero, a
    row of an adapter set naming none), on par with `reference`, a model and its variables, over each
    draw's inputs: check 1 from `reference`'s float64 twin over its widened variables. Two programs of one
    function share no promised bits (docs/design/testing.md: XLA's, and JAX 0.12.1's CPU fusions round
    two programs of one sum apart by an ulp), so they are held as two programs are, not bit for bit;
    `forward` takes the draw's inputs, and `read` takes what each arm compared of an output (a row)."""
    from reference_error import assert_as_exact, dew_path, widened

    model, variables = reference
    wide, held = float64_twin(model), widened(variables)
    assert_as_exact(jax.jit(lambda *inputs: read(forward(*inputs))),
                    dew_path(jax.jit(lambda *inputs: read(model.apply(variables, *inputs)))), draw, label,
                    seeds=seeds, truth_fn=jax.jit(lambda *inputs: read(wide.apply(held, *inputs))))


def largest_difference(left, right) -> float:
    """The largest absolute difference between two trees of the same structure, over every leaf; trees
    of another structure raise, as `jax.tree.map` pairs them."""
    return max(jax.tree.leaves(jax.tree.map(
        lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)))), left, right)))


def flat_tree(tree) -> dict:
    """`tree`'s leaves by their dictionary keys joined with dots, the way a
    checkpoint names them: 'params.layers_0.mlp.gate.kernel'."""
    return {".".join(str(entry.key) for entry in path): leaf
            for path, leaf in jax.tree_util.tree_flatten_with_path(nn.unbox(tree))[0]}


def decoder(kind: str = "attention") -> CausalTransformer:
    mixer = None
    if kind == "mla":
        mixer = MLAMixer(q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4,
                         qk_rope_head_dim=4, v_head_dim=8)
    elif kind == "recurrent":
        mixer = GatedDeltaNetMixer(linear_num_key_heads=2, linear_num_value_heads=2,
                                  linear_key_head_dim=8, linear_value_head_dim=8)
    elif kind == "parallel":
        # Falcon-H1's layer: Mamba-2 beside attention on one norm, each scaled in and out.
        mamba = Mamba2Mixer(num_heads=4, head_dim=8, state_size=8, n_groups=1, chunk_size=4)
        mixer = ParallelMixer(branches=(
            ParallelBranch("mamba", mamba, 1.3, 0.7),
            ParallelBranch("attention", AttentionMixer(), 0.8, 0.6)))
    return CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2,
                             head_dim=8, mlp_features=32, max_seq_len=12,
                             dtype="float32", mixer=mixer)


def assert_leaves_equal(read, want, where: str = "") -> None:
    """`read` holds `want`'s leaves at their paths, each equal to its own: a run's tree read back as a step,
    a resume or a saved run hands it."""
    got, wanted = (dict(jax.tree_util.tree_leaves_with_path(tree)) for tree in (read, want))
    assert got.keys() == wanted.keys(), (where, sorted(map(jax.tree_util.keystr, got.keys() ^ wanted.keys())))
    for path, leaf in wanted.items():
        np.testing.assert_array_equal(np.asarray(got[path]), np.asarray(leaf),
                                      err_msg=f"{where} {jax.tree_util.keystr(path)}")


def initialized(model: nn.Module, *args, key: int = 0, **fields) -> dict:
    """`model`'s parameters, unboxed, initialized from `key` over `args` and `fields` (two tokens where it
    is given none) by one compiled program: run op by op, an initializer compiles each primitive apart."""
    args = args or (jnp.ones((1, 2), jnp.int32),)
    return nn.unbox(jax.jit(model.init)(jax.random.key(key), *args, **fields))


def initialized_decoder(kind: str = "attention", length: int = 2) -> tuple[CausalTransformer, dict]:
    """`decoder(kind)` and its parameters, initialized from key 0 over `length` tokens."""
    module = decoder(kind)
    return module, initialized(module, jnp.ones((1, length), jnp.int32))


class Digits:
    def encode(self, text):
        return [int(character) for character in text]

    def decode(self, ids):
        return "".join(str(int(token)) for token in ids)


_DEFAULT_TASK_SAMPLING = Sampling(temperature=0, eos_token_ids=12)


def serving_task(sampling: Sampling = _DEFAULT_TASK_SAMPLING, capacity: int = 128) -> TextGeneration:
    model = decoder().clone(max_seq_len=capacity)
    return TextGeneration(model, initialized(model), RunProcessor(Digits()), sampling=sampling)


def greedy_walk(model: nn.Module, params: dict, prompt, steps: int,
                transform: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, **fields
                ) -> np.ndarray:
    """Greedy continuation, each token off a full forward of its own over `fields`, of one length and so one
    program: the zeros past a causal model's last token reach no logits before them."""
    rows, start = np.shape(prompt)
    sequence = np.concatenate([np.asarray(prompt), np.zeros((rows, steps), np.int32)], axis=1)
    forward = jax.jit(functools.partial(model.apply, **fields))
    for place in range(start, start + steps):
        logits = np.asarray(forward(params, jnp.asarray(sequence[:, :-1]))[:, place - 1])
        if transform is not None:
            logits = transform(sequence[:, :place], logits)
        sequence[:, place] = logits.argmax(-1)
    return sequence


def streamed_export(writer: str, argument: Path, directory: Path, shard_size: str) -> dict:
    """The streaming export's measurements (tools/benchmark_streaming_export.py, its last line) of the
    checkpoint the script `writer` writes from `argument` into `directory`/source, saved in `shard_size`
    shards into `directory`/out. The writer and the export each run in a process of their own on one
    CPU device, as a user's has (the suite's simulated mesh would place every leaf eight times over),
    so no heap the writer freed is there for the save to reuse."""
    root = Path(__file__).resolve().parents[1]
    env = {**outside_suite(os.environ), "PYTHONPATH": str(root / "src")}
    written = subprocess.run([sys.executable, "-c", writer, str(argument), str(directory / "source")],
                             capture_output=True, text=True, env=env)
    assert written.returncode == 0, written.stderr[-2000:]
    run = subprocess.run([sys.executable, str(root / "tools" / "benchmark_streaming_export.py"),
                          str(directory / "source"), shard_size, str(directory / "out")],
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout.splitlines()[-1])


def tokenized_qwen3(directory: Path) -> Path:
    """`directory`, made to hold the tiny Qwen3 checkpoint (fixtures/hf/qwen3-tiny) beside a
    tokenizer it ships (fixtures/hf/qwen38-dense-tiny's): a decoder source whose processor is a
    tokenizer, not bytes."""
    import shutil

    fixtures = Path(__file__).resolve().parent / "fixtures" / "hf"
    directory.mkdir()
    for name in ("config.json", "model.safetensors"):
        shutil.copyfile(fixtures / "qwen3-tiny" / name, directory / name)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(fixtures / "qwen38-dense-tiny" / name, directory / name)
    return directory


LLADA2_BLOCK = 4
"""The block of LLaDA2's block-causal mask that its recordings' forwards run under."""


def llada_draw(seed: int, vocabulary: int) -> dict[str, np.ndarray]:
    """A LLaDA-MoE recording's draw at `seed` (tools/llada_moe_reference.py), which its test draws
    again: two rows of 16 token ids, whole blocks of LLaDA2.2's 4-token routing block."""
    return {"ids": np.random.default_rng(seed).integers(0, vocabulary, (2, 16)).astype(np.int32)}


def llada_fields(name: str, rows: int, length: int) -> dict[str, jax.Array]:
    """The forward's fields of a LLaDA-MoE recording over `rows` of `length` tokens: for LLaDA2's
    releases, the explicit block-causal mask of `LLADA2_BLOCK`-token blocks its 2.0 forward requires
    and its 2.1 and 2.2 take; none for the others, whose forward is bidirectional."""
    if name not in ("llada2-tiny", "llada21-tiny", "llada22-tiny"):
        return {}
    blocks = np.arange(length) // LLADA2_BLOCK
    return {"attention_pairwise_mask": jnp.asarray(np.broadcast_to(
        blocks[None, :] <= blocks[:, None], (rows, length, length)))}


def cached_round_trips(round_trip, cases, workspace) -> Callable[[str], object]:
    """A function of a case's name to its round trip (`round_trip(cases[name], workspace)`, a family
    trained and exported once), run the first time a test asks for it and shared after."""
    cache = {}

    def trip(name: str):
        if name not in cache:
            cache[name] = round_trip(cases[name], workspace)
        return cache[name]

    return trip


def parameter_loss(objective, variables, batch, step) -> Callable:
    """`objective`'s reduced loss of `batch` at `step` as a function of the parameters alone, the rest
    of `variables` held: the function a reference's SGD step differentiates, the objective's own
    (`Objective.scalar_loss`)."""
    def loss(params):
        return objective.scalar_loss({**variables, "params": params}, batch, step)[0]

    return loss


def remote_code_site(source, site: str, *, wide: bool = False) -> Callable[[dict], dict[str, jax.Array]]:
    """Dew's forward of `source` (a loaded remote-code release, `Pretrained`) at a recorded `site`, as the
    site table declares it (tests/remote_code_draws.py's `SITE_FORMS`), in float64 with `wide`, the truth
    its recording is held to: a seed's inputs to its outputs by leaf, every module it holds widened, a
    wrapper's decoder beside its towers."""
    from reference_error import widened
    from remote_code_draws import SITE_FORMS

    model = float64_twin(source.model) if wide else source.model
    variables = widened(source.variables) if wide else source.variables
    return SITE_FORMS[site].dew(model, variables, source)


def prediction_logits(model, variables, tokens):
    """A causal transformer's multi-token prediction logits for `tokens` under `variables` (`predicted`)."""
    return model.apply(variables, tokens, method=predicted)


def predicted(model: CausalTransformer, tokens):
    """Within a bound causal transformer's own apply, its multi-token prediction logits for `tokens`: its
    prediction depth's first, read from the depth's own input (`CausalTransformer.hidden_and_mtp_inputs`:
    the final states, or DeepSeek V4's uncollapsed streams) by `CausalTransformer.mtp_logits`; the method a
    capture of the trunk's and the depth's selections runs (`interop_support.clearing_selections`)."""
    _, inputs = model.hidden_and_mtp_inputs(tokens)
    return model.mtp_logits(inputs, tokens)[0]


def stepped_decode(model, variables, ids):
    """`ids` decoded a token a call through the cache `variables` allocate (`allocated_cache`), the calls
    one program under a scan: the steps' logits `[B, S, V]` and the cache they leave."""
    return steps_from(model, variables, allocated_cache(model, variables, ids.shape[0]), ids)


def steps_from(model, variables, cache, ids, *, positions=None):
    """`ids` decoded a token a call from `cache`, the calls one program under a scan: the steps' logits
    `[B, S, V]` and the cache they leave."""
    def step(cache, column):
        token, position = column
        kwargs = {} if position is None else {"positions": position[:, None]}
        logits, state = model.apply({**variables, "cache": cache}, token[:, None], decode=True,
                                    mutable=["cache"], **kwargs)
        return state["cache"], logits[:, 0]

    columns = (jnp.moveaxis(jnp.asarray(ids), 1, 0), None if positions is None else jnp.asarray(positions).T)
    cache, steps = jax.lax.scan(step, cache, columns)
    return jnp.moveaxis(steps, 0, 1), cache


def moved_apart(tree, key: jax.Array, scale: float):
    """`tree` with each floating leaf moved by `scale` times its own normal draw from `key`, its dtype
    kept, so no zero-initialized layer answers every input alike or takes no gradient; other leaves as
    they are. Each leaf drawn and moved on its own, eagerly: a model's tree of thousands of leaves, which as
    one program compiled for a minute (Gemma 3n's, row 14080)."""
    leaves, structure = jax.tree.flatten(tree)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(structure, [
        (leaf + scale * jax.random.normal(each, leaf.shape)).astype(leaf.dtype)
        if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
        for leaf, each in zip(leaves, keys, strict=True)])


moved = jax.jit(moved_apart)
"""`moved_apart` as one program drawing and moving every leaf, compiled once a tree's structure and shapes."""


def encoded_form(quantization, tensors, names):
    """Dense `tensors` with each of `names` written in `quantization`'s stored form, as a checkpoint of
    that format holds them and a test builds one: each weight's stored tensors (`encode`) in its place,
    every other tensor as it is. A loaded source's export writes them back by `requantize`, which reads
    the stored tensors' specs from the source."""
    names = set(names)
    out = {name: tensor for name, tensor in tensors.items() if name not in names}
    for name in sorted(names):
        out.update(quantization.encode(name, np.asarray(tensors[name])))
    return out


def memory_limited_to(limit: int) -> int:
    """The memory of a GPU whose allocator is limited to `limit` bytes at Dew's share (`DEW_SHARE`, which
    `compile_only_gpus` and `stand_in_gpus` state where none is given, `dew._devices.allocator_limit`): what a
    test states of a compile-only or stand-in GPU's `memory` to plan against `limit`."""
    import math

    from dew._devices import DEW_SHARE, allocator_limit

    memory = math.ceil(limit / DEW_SHARE)
    assert allocator_limit(memory, DEW_SHARE) == limit, (limit, memory)
    return memory


def kept_by_slot(cache) -> dict[tuple[str, ...], np.ndarray]:
    """Each leaf of an attention's decode `cache` by its path, what a slot keeps as `[rows, capacity,
    ...]`: a pool's leaf (`[heads, pages, page_size, ...]`, `kv_cache.POOLED`) read through each row's pages
    (`kv_cache.TABLE`), a compact cache's scales and bounds (head-major, `kv_cache.scale_shape`) by slot
    first, and every other leaf as it is (the cursor, the indexer's keys, which a paged cache keeps
    compact too)."""
    from dew.nn.kv_cache import POOLED, SCALES, TABLE

    flat = {path: np.asarray(leaf) for path, leaf in flatten_dict(nn.unbox(cache)).items()}
    tables = {path[:-1]: leaf for path, leaf in flat.items() if path[-1] == TABLE}
    kept = {}
    for path, leaf in flat.items():
        table = tables.get(path[:-1])
        if path[-1] == TABLE:
            continue
        if table is not None and path[-1] in POOLED:
            rows, pages = table.shape
            leaf = np.moveaxis(leaf[:, table].reshape(leaf.shape[0], rows, pages * leaf.shape[2],
                                                      *leaf.shape[3:]), 0, 2)
        elif table is None and path[-1] in SCALES:
            leaf = np.swapaxes(leaf, 1, 2)
        kept[path] = leaf
    return kept


def live_buffers() -> dict[tuple, jax.Array]:
    """Each buffer the process's live arrays hold, by its device and its storage's address, with the shard's
    array holding it: an array's views and copies of one buffer counted once. A deleted array (donated to a
    program, or deleted by its owner) holds none, and one deleted while it is read (a step donating it on
    the main thread while a later phase's plan reads the allocator beside it, `ahead`'s "dew-later-phases")
    holds none either: its address is read only while it holds its buffer."""
    held = {}
    for array in jax.live_arrays():
        try:
            read = {(shard.device, shard.data.unsafe_buffer_pointer()): shard.data
                    for shard in array.addressable_shards}
        except RuntimeError:
            # Deleted since it was listed (its shards and storage refused alike, JAX's runtime errors among
            # them): it holds no buffer. Any other array's failure is its own.
            if not array.is_deleted():
                raise
            continue
        held.update(read)
    return held


def device_buffers(device) -> dict[int, int]:
    """Each buffer the live arrays hold in `device`'s own memory (`live_buffers`), by its storage's address,
    with its bytes: host-pinned shards none."""
    return {address: data.nbytes for (held, address), data in live_buffers().items()
            if held == device and data.sharding.memory_kind in (None, "device")}


def allocating(monkeypatch, limit: int, pool: int, in_use: int = 0) -> None:
    """Every device an attached GPU's allocator (`Device.memory_stats`) of `limit` bytes holding `in_use`
    and every buffer placed on it from here on (a run's copies and window as it builds them, each counted
    by its storage, gone once deleted), its pool of `pool` bytes free in one block, the rest growth: the
    allocator a step's buffers take their block from, as a BFC pool's reading states it."""
    import gc

    import jax

    gc.collect()
    # The arrays holding the buffers already placed, kept alive while the allocator reads (held by its
    # reading), so no buffer placed after reuses one's address and is taken for it.
    baseline = jax.live_arrays()
    before = {device: set(device_buffers(device)) for device in jax.devices()}

    def read(device, baseline=baseline) -> dict[str, int]:
        held = in_use + sum(size for address, size in device_buffers(device).items()
                            if address not in before[device])
        grown = max(pool, held)
        return {"bytes_limit": limit, "bytes_in_use": held, "pool_bytes": grown,
                "largest_free_block_bytes": grown - held}
    monkeypatch.setattr(jax.Device, "memory_stats", read)


def saved_past_arguments(fn: Callable, *arguments) -> list:
    """The values `fn`'s derivative over `arguments` saves past the arguments themselves, as
    `jax.ad_checkpoint.print_saved_residuals` lists them, read off the traced program, never off a
    diagnostic's wording: each residual leaf `jax.vjp` holds, once each by its own identity, but an input
    of the trace, which a precision rounding (`reduce_precision`, `precision.rounded_to`) is traced back
    through as JAX's listing traces it (an argument saved as it is held, rounded or not). A value saved
    beside its own rounding is two values saved."""
    def residuals(*arguments):
        return jax.tree.leaves(jax.vjp(fn, *arguments)[1])

    program = jax.make_jaxpr(residuals)(*arguments).jaxpr
    rounded = {id(eqn.outvars[0]): eqn.invars[0] for eqn in program.eqns
               if eqn.primitive is jax.lax.reduce_precision_p}

    def source(value):
        while id(value) in rounded:
            value = rounded[id(value)]
        return value

    inputs = {id(value) for value in program.invars}
    saved = {id(value): value.aval for value in program.outvars if id(source(value)) not in inputs}
    return list(saved.values())


def refined_estimate(model, tau: float):
    """`model`'s forward's refined estimate at `tau` (`loop_refining`) of a call's variables and token ids,
    as its walk sows it (`REFINEMENT`'s `estimate`)."""
    def run(variables, ids):
        walk = model.apply(variables, ids, train=False, loop_refining=tau, mutable=[REFINEMENT])[1]
        return walk[REFINEMENT]["estimate"][0]
    return run


def refined_query(model, tau: float):
    """`model`'s separate refined query at `tau` (`refined`) from the point between its walk's ends
    (`refined_point`) of a call's variables and token ids, reading the publications its walk sowed where it
    sowed any (`REFINEMENT`'s `store`): what a refinement term regresses."""
    def run(variables, ids):
        ends = model.apply(variables, ids, train=False, mutable=[REFINEMENT])[1][REFINEMENT]
        point = jax.tree.map(lambda first, last: refined_point(first, last, jnp.full(ids.shape, tau)),
                             ends["first"][0], ends["last"][0])
        store = ends["store"][0] if "store" in ends else None
        return bank_point(model.apply(variables, ends["anchor"][0], point, tau, ids, method="refined",
                                      store=store))
    return run
