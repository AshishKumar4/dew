"""Every model that climbs a remat ladder steps at its rungs as it steps without them.

A model that recomputes (`dew.nn.protocols.Recomputing`) climbs a ladder of rungs (`recompute_more`), each
keeping fewer of its forward's residuals for the backward than the rung below it, and a rung's record restores
it (`recompute_record`, `restore_recompute`). These tests hold every rung to the model: each keeps fewer
residual bytes, its record restores it from any rung below and moves none above, and its top rung's forward,
and for one member of each architecture class its gradients, hold check 1 against the model's from the model's
float64 twin, a rung's checkpoints making it another program, which a GPU rounds apart. The models are the
registry-wide checkpoints' witness paths (tests/checkpoint_cases.py's `WITNESSED`), every architecture
test_architectures.py trains that climbs a ladder, and a decoder with a continuum level scanned at its top
rung."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from architecture_cases import CASES as ARCHITECTURES, LM, SEQ_LEN, TEXT_FEATURES, TEXT_TOKENS, VOCAB, Case
from arm_arithmetic import float64_held
from checkpoint_cases import LENGTH, PATHS, ROWS, WITNESSED, loaded, tokens
from flax import linen as nn
from model_support import attending, float64_twin, floating_gradient, stacked, stepped_outputs
from reference_error import assert_as_exact, dew_path
from tool_support import load

from dew.nn.attention_residuals import AttentionResiduals
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.dit import TextContext
from dew.nn.hyper_connections import HyperConnection
from dew.nn.protocols import Recomputing
from dew.registry import models


def _call(model, variables, inputs, **apply) -> jax.Array:
    """A forward without dropout, whose float64 twin would draw other masks:
    a token model's logits, a denoiser's output."""
    return model.apply(variables, *inputs, **apply)


def _kept(forward, params) -> int:
    """The device bytes `forward` keeps of `params` for its backward: the residuals its linearization
    holds (`jax.linearize`) in device memory, traced abstractly."""
    kept = jax.eval_shape(lambda params: jax.linearize(forward, params)[1], params)
    return sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(kept)
               if jax.typeof(leaf).memory_space == jax.memory.Space.Device)


def _saved(model, variables, inputs, **apply) -> int:
    """The device bytes `model`'s forward keeps for its backward (`_kept`). A remat rung recomputes what
    it does not keep and an offloading one holds it on the host, so a stronger rung keeps fewer."""
    return _kept(lambda params: _call(model, {**variables, "params": params}, inputs, **apply),
                 variables["params"])


def _stepped(model, variables, inputs, **apply) -> dict:
    """A step's gradient in every floating parameter, along a cotangent drawn at its output's shape."""
    output = jax.eval_shape(lambda: _call(model, variables, inputs, **apply))
    # One draw every arm reads as its value, a constant of each program: a float64 truth widens it exactly.
    with jax.ensure_compile_time_eval():
        drawn = jax.random.normal(jax.random.key(1), output.shape, jnp.float32)
    cotangent = drawn.astype(output.dtype)
    return floating_gradient(lambda held: _call(model, held, inputs, **apply), variables, cotangent)


def _rungs(model) -> list:
    """The model, then every rung `recompute_more` climbs to."""
    rungs = [model]
    while (stronger := rungs[-1].recompute_more()) is not None:
        rungs.append(stronger)
        assert len(rungs) <= 16, "the ladder does not end"
    return rungs


RUNG_SEEDS = 8
"""Check 1's declared seeds for a rung's forward against the model's, sized paired by `seeds_for` on
an A100, where a rung's checkpoint barriers change the forward program."""
ZEROS_DRAWN = load("layout_parity").zeros_drawn
"""A parameter tree with each all-zero leaf drawn (tools/layout_parity.py)."""
GRADIENT_COVERING: dict[str, tuple[str, int]] = {
    "dense attention": ("causal_transformer", 8),
    "GQA and latent attention": ("causal_transformer+mla", 8),
    "MoE router": ("causal_transformer+moe", 8),
    # The skip gradient's paired sizing needs 256 draws on CPU.
    "linear and recurrent mixers": ("mamba2-tiny", 256),
    "hybrid stacks": ("qwen35-tiny", 8),
    "vision towers": ("gemma4-unified-native-tiny", 8),
    "hyper-connections": ("deepseek-v4-tiny", 8),
    "attention residuals": ("causal_transformer+attention_residuals", 32),
    "looped (Dory)": ("dory-tiny", 64),
    "diffusion language models": ("dream-tiny", 8),
    "per-layer inputs and AltUp (Gemma 3n)": ("causal_transformer+gemma3n", 32),
    "image and video diffusion transformers": ("simple_dit", 8),
}
"""The architecture classes whose top remat rung's gradient holds check 1 against the model's, each by one
member, the gate's covering (ledger 1385), with the seeds `seeds_for` sized it at, paired, on
armada (DeepSeek V4's at 8 where it declared 32, DEW_CHECK1_QUALIFY at f96c2935a6). Each member stands for the
others of its class:

- dense attention: gpt-neo, gptj, falcon, phi, phi3, starcoder2, gpt-bigcode, olmo3-yarn, gemma3-native,
  k2-horizon, modernbert;
- GQA and latent attention: deepseek-v3, deepseek-v32, deepseek-v41, kimi-k25, mimo-v2-flash,
  causal_transformer+deepseek_v2;
- MoE router: mixtral, granitemoe, qwen38-moe, qwen35-moe-native, gemma4-moe, minimax-m2-fp8, llama4,
  nemotron-h-moe-latent, causal_transformer+gemma4_moe, +glm4_moe, +gpt_oss and +llama4;
- linear and recurrent mixers: nemotron-h, kimi-linear;
- hybrid stacks: qwen35-native, qwen35-blocks, causal_transformer+qwen35, glm5-next;
- vision towers: gemma4-tiny-mm, gemma3n-vision, llama4-native;
- hyper-connections: deepseek-v41;
- attention residuals (depth attention over earlier layers' outputs): kimi-k3, whose KDA leaves need
  2048 paired seeds (A_log and dt_bias, a recomputed scan's rounding apart from the saved one's);
- looped (Dory): none other;
- diffusion language models: llada2, diffusion-gemma-sft, diffusion-gemma-workflow;
- per-layer inputs and AltUp: gemma3n-vision;
- image and video diffusion transformers: hybrid_dit, simple_mmdit, simple_udit, video_dit,
  hierarchical_mmdit.

Every other model's top rung holds its forward to check 1 alone."""
GRADIENT_SEEDS = dict(GRADIENT_COVERING.values())
"""Each covering member's declared seeds for its gradient."""
GRADIENT_ROWS = {"gemma4-unified-native-tiny": (8, 16)}
"""The token rows a covering member's gradient is drawn over where they are not its checkpoint's own
(`tokens`, ROWS by LENGTH): Gemma 4's head norms' scales sum their gradient over each head's tokens,
which at 2 by 9 left its recomputed scales' paired ratio unresolved within 512 seeds on 0.12.2.post9
(the weighed check sized 32 there, 121 s); 8 by 16 resolves at the 8 it declares (15 s)."""
RESOLVED_SINKHORN = {"hc_sinkhorn_iters": 3, "hc_eps": 1e-2}
"""The Sinkhorn configuration the hyper-connection member's gradient is judged at (`judged`): the same
code, five alternating normalisations through its loop, at a fixed point its float64 truth resolves. At
the release's (hc_eps 1e-6, 20 iterations) the comb logits' gradient on a layer whose streams are copies
is hc_eps times the derivative of the Sinkhorn residual S - 1, below float64's own resolution of the
column sums: JAX's and torch's float64 put it 2x apart (1.2677e-23 and 6.3385e-24) and every float32
arm, torch's included, leaves it as noise (ledger 1856). Over 64 drawn 2x2 comb logits (scales 0.02 to
3) under a stream-constant cotangent, JAX's and torch's float64 gradients agree here within 2.7e-12 of
the row's size and float32's error is 2.2e-5 of it at the median and 6.5e-4 at most, where at the
release's setting they sit up to 9.8e5 apart (armada IG1856cfg; 2 iterations at 1e-3 agree within
2.0e-11 but keep one alternation fewer, 5 iterations at 1e-2 already part by 1.9e-8). The release's
setting holds check 1 against a truth that forms each comb past float64 (`_exact_comb`, ledger 1864)."""


def judged(model):
    """`model` as its gradient is judged: a hyper-connection model at `RESOLVED_SINKHORN`, every stack
    of streams it holds alike; any other as it is."""
    held = {name: dataclasses.replace(getattr(model, name), **RESOLVED_SINKHORN)
            for name in ("hyper_connections", "mtp_hyper_connections")
            if getattr(model, name, None) is not None}
    return model.clone(**held) if held else model


def _redrawn(inputs, seed: int):
    """`inputs` drawn afresh at `seed` with their shapes and kinds: integer ids below the largest given
    (a token model's ids stay in its vocabulary), floats from a normal, the rest as given; JAX arrays,
    whose arms the gate compiles before it runs them (a NumPy draw had it run each model arm once op by
    op, a minute of a rung's check on armada)."""
    rng = np.random.default_rng([0x2A, seed])

    def leaf(value):
        value = np.asarray(value)
        if np.issubdtype(value.dtype, np.integer):
            return jnp.asarray(rng.integers(0, int(value.max()) + 1, value.shape).astype(value.dtype))
        if np.issubdtype(value.dtype, np.floating):
            return jnp.asarray(rng.standard_normal(value.shape).astype(value.dtype))
        return value
    return jax.tree.map(leaf, inputs)


def _climbs_and_restores(model, variables, inputs, **apply) -> None:
    """Each rung holds less than the one below it, and its record restores it. Each rung keeps fewer
    residual bytes for its backward than the rung below it (`_saved`), over the variables with every
    all-zero leaf drawn (`_zeros_drawn`), so no rung is a remat that recomputes nothing. A rung's record
    restores it from any rung below it and moves no rung above it, and the top rung runs over the model's
    variables, every collection where it was.

    Of testing.md's memory settings, no remat and a rung of the planner's, a
    model meets each once here: its top rung, which recomputes every name its
    layers mark, so every checkpoint site the architecture has runs under
    remat. Each named policy below it steps on its own in
    test_decoder_remat.py (`test_named_policies_train_the_same_model_as_full`),
    which no architecture here repeats."""
    rungs = _rungs(model)
    records = [rung.recompute_record() for rung in rungs]
    assert len(rungs) > 1
    assert all(records[index] not in records[:index] for index in range(len(records)))
    for low, rung in enumerate(rungs):
        for high in range(len(rungs)):
            restored = rung.restore_recompute(records[high]).recompute_record()
            assert restored == records[max(low, high)], (records[low], records[high], restored)
    assert all(rung.restore_recompute("no rung").recompute_record() == record
               for rung, record in zip(rungs, records, strict=True))
    variables = _zeros_drawn(variables)
    saved = [_saved(rung, variables, inputs, **apply) for rung in rungs]
    assert all(above < below for below, above in itertools.pairwise(saved)), list(zip(records, saved,
                                                                                         strict=True))
    # The collections each call writes, traced abstractly: op by op the two calls took most of the
    # test (ledger 3905).
    def written(rung):
        return jax.eval_shape(lambda variables: rung.apply(variables, *inputs, mutable=True, **apply)[1],
                              variables).keys()

    assert written(rungs[-1]) == written(model)


def _zeros_drawn(variables):
    """`variables` with every all-zero leaf drawn (tools/layout_parity.py's `zeros_drawn`): a zero output
    projection or an identity modulation, as a fresh DiT holds them, would leave its trunk's gradient zero
    and a wrong recomputed backward unseen."""
    return {**variables, "params": ZEROS_DRAWN(variables["params"], jax.random.key(7))}


def _against_its_twin(model, variables):
    """`variables` with every all-zero leaf drawn (`_zeros_drawn`), the model's top rung, its record, and
    its float64 twin over those variables widened: the arms and the truth check 1 holds the top rung's step
    to, over the drawn variables both arms read. Device arrays, made under x64 so they stay float64: a layer
    that indexes a weight by its ids (DeepSeek V4's hash routing, Gemma 4's per-expert scales) indexes a
    device array in a program (row 3655)."""
    variables = _zeros_drawn(variables)
    top = _rungs(model)[-1]
    with jax.enable_x64(new_val=True):
        wide = float64_held(variables)
        return variables, top, top.recompute_record(), float64_twin(model), wide


def _steps_its_forward(model, variables, inputs, **apply) -> None:
    """The top rung's checkpoint makes its forward another program, which check 1 holds against the model's
    from the model's float64 twin over drawn inputs (`_against_its_twin`)."""
    variables, top, record, twin, wide = _against_its_twin(model, variables)
    assert_as_exact(lambda *drawn: _call(top, variables, drawn, **apply),
                    dew_path(lambda *drawn: _call(model, variables, drawn, **apply)),
                    lambda seed: _redrawn(inputs, seed), f"forward at {record}", seeds=RUNG_SEEDS,
                    truth_fn=lambda *drawn: _call(twin, wide, drawn, **apply))


def _steps_its_gradient(name: str, model, variables, inputs, **apply) -> None:
    """The top rung's backward recomputes, which can round apart (gemma2-tiny's gradients by up to 1.2e-4,
    kimi-k3-tiny's 8.3e-3 of 10.8; test_decoder_remat.py found the same), so a covering class's member
    (`GRADIENT_COVERING`) holds its gradients to check 1 against the model's from its float64 twin, each
    parameter its own leaf (`_against_its_twin`), at the setting its truth resolves (`judged`)."""
    variables, top, record, twin, wide = _against_its_twin(model, variables)
    assert_as_exact(lambda *drawn: _stepped(judged(top), variables, drawn, **apply),
                    dew_path(lambda *drawn: _stepped(judged(model), variables, drawn, **apply)),
                    lambda seed: _redrawn(inputs, seed), f"gradient at {record}", seeds=GRADIENT_SEEDS[name],
                    truth_fn=lambda *drawn: _stepped(judged(twin), wide, drawn, **apply))


def test_a_diffusion_stack_at_its_ladders_foot_states_no_remat():
    """A DiT at its class's default remat (False, its ladder's foot) records none, so a run's own remat trains
    it rather than being refused beside a model stating one (`memory.remat_stated`, `Trainer`'s refusal of
    two); one stating a rung records it, and a run stating its own beside it is refused (row 15537)."""
    from dew.diffusion import presets
    from dew.inputs import Field, InputSpec
    from dew.nn.backbones.dit import SimpleDiT
    from dew.objectives.diffusion import DiffusionObjective
    from dew.training.memory import remat_stated
    from dew.training.policy import FitPolicy
    from dew.training.trainer import _refuse_two_remats

    def objective(**fields):
        model = SimpleDiT(patch_size=4, emb_features=32, num_layers=1, num_heads=2, mlp_ratio=1, **fields)
        return DiffusionObjective(model, presets.Flow(), InputSpec(Field("image", (8, 8, 3)), {}),
                                  guidance=None, steps=2)

    default, stated = objective(), objective(remat="dots")
    assert (remat_stated(default), remat_stated(stated)) == (False, True)
    _refuse_two_remats(default, FitPolicy(remat="full"))
    with pytest.raises(ValueError):
        _refuse_two_remats(stated, FitPolicy(remat="full"))


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", WITNESSED)
def test_a_checkpoints_remat_rungs_climb_and_restore(name):
    """A loaded checkpoint's stack a layer at a time (`stacked`) climbs the ladder and restores its rungs."""
    source = loaded(name)
    with stacked(scanned=False):
        _climbs_and_restores(source.model, source.variables, (tokens(name),), method="logits")


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", WITNESSED)
def test_a_checkpoints_top_rung_steps_its_forward_as_it_does(name):
    source = loaded(name)
    _steps_its_forward(source.model, source.variables, (tokens(name),), method="logits")


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", [name for name in PATHS if name in GRADIENT_SEEDS])
def test_a_covering_checkpoints_top_rung_steps_its_gradient_as_it_does(name):
    source = loaded(name)
    rows = tokens(name)
    if name in GRADIENT_ROWS:
        rows = jnp.asarray(np.random.RandomState(0).randint(0, source.model.vocab_size, GRADIENT_ROWS[name]),
                           jnp.int32)
    _steps_its_gradient(name, source.model, source.variables, (rows,), method="logits")


COMB_DIGITS = 60
"""The decimal digits `_exact_comb` holds a comb and its pullback in: past the release's `hc_eps` times the
Sinkhorn residual's derivative (1e-23 of a gradient's row, ledger 1856) by thirty orders, so its one rounding
to float64 is the truth's error."""
RELEASE_SEEDS = 8
"""Check 1's declared seeds for the hyper-connections' member's top rung at its release's Sinkhorn
(`test_a_covering_checkpoints_top_rung_steps_its_release_setting_as_it_does`), sized paired by `seeds_for` on
armada's CPU."""


def _exact_combs(next_fun, args, kwargs, context):
    """Each hyper-connection site's comb (`HyperConnection.comb`) formed past float64 (`_exact_comb`), at its
    own setting, every other call of a module's as it is (`flax.linen.intercept_methods`)."""
    if isinstance(context.module, HyperConnection) and context.method_name == "comb":
        spec = context.module.spec
        return _exact_comb(*args, spec.hc_sinkhorn_iters, spec.hc_eps)
    return next_fun(*args, **kwargs)


def _exact_comb(logits, iters: int, eps: float):
    """`HyperConnection.comb` of float64 `logits` `[..., H, H]` as real numbers: each row's
    softmax plus `eps` and the `iters` alternating normalisations taken in mpmath at COMB_DIGITS on the host,
    its value and its pullback (the unrolled iterations' exact reverse derivative) each rounded to float64
    once (ledger 1864: at the release's setting a layer of copied streams takes its comb logits' gradient
    from `hc_eps` times the derivative of the Sinkhorn residual, which float64's softmax pullback and
    column sums leave below their resolution, JAX's and torch's float64 2x apart)."""
    shape = jax.ShapeDtypeStruct(logits.shape, logits.dtype)

    @jax.custom_vjp
    def comb(logits):
        return jax.pure_callback(functools.partial(_comb_value, iters=iters, eps=eps), shape, logits,
                                 vmap_method="broadcast_all")

    def forward(logits):
        return comb(logits), logits

    def backward(logits, cotangent):
        return (jax.pure_callback(functools.partial(_comb_pullback, iters=iters, eps=eps), shape, logits,
                                  cotangent, vmap_method="broadcast_all"),)

    comb.defvjp(forward, backward)
    return comb(logits)


def _comb_steps(logits, iters: int, eps):
    """One `[H, H]` comb's steps in mpmath (`_exact_comb`): its softmax's rows, and at each normalisation,
    the columns first, whether it divides columns, the matrix it divides and the sums it divides by, `eps`
    in each; and the comb they leave."""
    import mpmath

    exponentials = [[mpmath.exp(mpmath.mpf(float(value))) for value in row] for row in logits]
    softmax = [[value / mpmath.fsum(row) for value in row] for row in exponentials]
    matrix = [[value + eps for value in row] for row in softmax]
    size = len(matrix)
    steps = []
    for columns in [True] + [False, True] * (iters - 1):
        if columns:
            sums = [mpmath.fsum(matrix[i][j] for i in range(size)) + eps for j in range(size)]
        else:
            sums = [mpmath.fsum(matrix[i]) + eps for i in range(size)]
        steps.append((columns, matrix, sums))
        matrix = [[matrix[i][j] / sums[j if columns else i] for j in range(size)] for i in range(size)]
    return softmax, steps, matrix


def _comb_value(logits, *, iters: int, eps: float) -> np.ndarray:
    """Each comb of `logits` (`_comb_steps`), rounded to float64 once."""
    import mpmath

    logits = np.asarray(logits, np.float64)
    out = np.empty(logits.shape, np.float64)
    with mpmath.workdps(COMB_DIGITS):
        for at in np.ndindex(logits.shape[:-2]):
            _, _, matrix = _comb_steps(logits[at], iters, mpmath.mpf(eps))
            out[at] = [[float(value) for value in row] for row in matrix]
    return out


def _comb_pullback(logits, cotangent, *, iters: int, eps: float) -> np.ndarray:
    """Each comb's pullback of `cotangent` to its logits through its steps in reverse (`_comb_steps`), rounded
    to float64 once: through `m / s`, `s` the sums along an axis, `g / s` less `sum(g m) / s^2` over the
    entries each sum divides; through the softmax, `p (g - sum p g)` along each row (`eps` a constant)."""
    import mpmath

    logits, cotangent = np.asarray(logits, np.float64), np.asarray(cotangent, np.float64)
    out = np.empty(logits.shape, np.float64)
    with mpmath.workdps(COMB_DIGITS):
        for at in np.ndindex(logits.shape[:-2]):
            softmax, steps, _ = _comb_steps(logits[at], iters, mpmath.mpf(eps))
            size = len(softmax)
            pulled = [[mpmath.mpf(float(value)) for value in row] for row in cotangent[at]]
            for columns, matrix, sums in reversed(steps):
                if columns:
                    taken = [mpmath.fsum(pulled[i][j] * matrix[i][j] for i in range(size)) / sums[j] ** 2
                             for j in range(size)]
                else:
                    taken = [mpmath.fsum(pulled[i][j] * matrix[i][j] for j in range(size)) / sums[i] ** 2
                             for i in range(size)]
                pulled = [[pulled[i][j] / sums[j if columns else i] - taken[j if columns else i]
                           for j in range(size)] for i in range(size)]
            for i, (row, pulls) in enumerate(zip(softmax, pulled, strict=True)):
                mean = mpmath.fsum(p * g for p, g in zip(row, pulls, strict=True))
                out[at][i] = [float(p * (g - mean)) for p, g in zip(row, pulls, strict=True)]
    return out


@attending("reference")
def test_a_covering_checkpoints_top_rung_steps_its_release_setting_as_it_does():
    """The hyper-connections' member's top rung at its release's Sinkhorn (hc_eps 1e-6, 20 iterations), whose
    comb logits' gradient on a layer of copied streams lies below float64's resolution (`RESOLVED_SINKHORN`),
    steps as the model does: check 1 of its gradient, each parameter its own leaf, against the model's own
    step, the truth the float64 twin's with each comb formed from its logits past float64 (`_exact_comb`)
    (ledger 1864)."""
    name = GRADIENT_COVERING["hyper-connections"][0]
    source = loaded(name)
    variables, top, record, twin, wide = _against_its_twin(source.model, source.variables)

    def truth(*drawn):
        with nn.intercept_methods(_exact_combs):
            return _stepped(twin, wide, drawn, method="logits")

    assert_as_exact(lambda *drawn: _stepped(top, variables, drawn, method="logits"),
                    dew_path(lambda *drawn: _stepped(source.model, variables, drawn, method="logits")),
                    lambda seed: _redrawn((tokens(name),), seed),
                    f"gradient at the release's Sinkhorn at {record}", seeds=RELEASE_SEEDS, truth_fn=truth)


CONTINUUM_SEEDS = {"scanned": 256, "decode": 8}
"""Check 1's declared seeds for a continuum decoder scanned at its top remat rung, and decoding, against
its plain forward (`seeds_for`): the scanned site's sized paired at 0.12.2.post9, where its recomputed
q_norm scale's gradient rounds apart from the plain forward's (it sized 8 when the two rounded alike)."""


@attending("xla")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_continuum_level_composes_with_the_scan_the_ladder_and_the_cache():
    """A decoder with a continuum level (`dew.nn.continuum`) scanned at its top remat rung computes the
    logits and gradients the same decoder does unscanned and unrematerialized, and its cached decode
    the logits its own full forward gives each prefix, both on par (check 1) from its float64 twin over
    drawn variables and tokens: the level stands after the stack, so a scan, a rung's checkpoints and a
    cache leave it as the head reads it."""
    from dew.nn.continuum import ContinuumLevel

    plain = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=3, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=32, continuum=ContinuumLevel(hidden=4))
    scanned = _rungs(plain)[-1]
    tokens = jnp.zeros((ROWS, LENGTH), jnp.int32)
    shapes = jax.eval_shape(lambda: nn.unbox(plain.init(jax.random.key(0), tokens)))

    def draw(seed):
        rng = np.random.default_rng(seed)
        variables = jax.tree.map(lambda leaf: (0.3 * rng.standard_normal(leaf.shape)).astype(np.float32),
                                 shapes)
        drawn = rng.integers(0, VOCAB, (ROWS, LENGTH)).astype(np.int32)
        return variables, drawn, rng.standard_normal((ROWS, LENGTH, VOCAB)).astype(np.float32)

    def stepped(model):
        def run(variables, drawn, cotangent):
            output, pull = jax.vjp(lambda params: model.apply({"params": params}, drawn), variables["params"])
            return output, pull(cotangent)[0]
        return run

    # The plain arm and its truth a layer at a time (`stacked`), the scanned arm as the test runs.
    def unscanned(function):
        def run(*arguments):
            with stacked(scanned=False):
                return function(*arguments)
        return run

    assert_as_exact(jax.jit(stepped(scanned)), dew_path(unscanned(jax.jit(stepped(plain)))), draw,
                    "a scanned, rematerialized continuum decoder", seeds=CONTINUUM_SEEDS["scanned"],
                    truth_fn=unscanned(stepped(float64_twin(plain))))

    def decoded(model):
        def run(variables, drawn, _):
            cache = model.apply(variables, ROWS, method="init_cache", mutable=["cache"])[1]["cache"]
            steps = []
            for position in range(LENGTH):
                logits, held = model.apply({**variables, "cache": cache}, drawn[:, position:position + 1],
                                           decode=True, mutable=["cache"])
                cache = held["cache"]
                steps.append(logits[:, 0])
            return jnp.stack(steps, axis=1)
        return run

    def whole(model):
        return lambda variables, drawn, _: model.apply(variables, drawn)

    forward = jax.jit(plain.apply)

    # The full passes at the shapes the decode's steps compute, one token each from an empty cache: the same
    # model, one of Dew's own paths (`dew_path`), an invariance claim.
    @dew_path
    def passes(variables, drawn, _):
        return stepped_outputs(lambda length: forward(variables, drawn[:, :length]), LENGTH, 1)

    assert_as_exact(jax.jit(decoded(plain)), passes, draw,
                    "a continuum decoder's cached decode", seeds=CONTINUUM_SEEDS["decode"],
                    truth_fn=whole(float64_twin(plain)))


ATTENTION_RESIDUALS = Case("causal_transformer", {**LM, "num_layers": 4,
                                                  "attention_residuals": AttentionResiduals(block_size=2)},
                           seq_len=SEQ_LEN, label="attention_residuals")
"""Kimi K3's attention residuals (the one `AttentionResiduals` module kimi-k3-tiny runs) over plain
attention at the language cases' size, two blocks of two layers: the attention-residual class's member of
`GRADIENT_COVERING`, standing for kimi-k3-tiny, whose KDA recurrence's gradient needs 2048 paired
seeds."""
RECOMPUTED = [*(case for case in ARCHITECTURES if not case.is_jepa
                and isinstance(models.build(case.architecture, **case.config), Recomputing)),
              ATTENTION_RESIDUALS]


def _inputs(case) -> tuple:
    """A batch of what the case's model takes, at test_architectures.py's sizes."""
    if case.is_lm:
        return (jnp.asarray(np.random.RandomState(0).randint(0, VOCAB, (ROWS, case.seq_len)), jnp.int32),)
    sample = jax.random.normal(jax.random.key(0), (ROWS, *case.sample_shape))
    text = jax.random.normal(jax.random.key(3), (ROWS, TEXT_TOKENS, TEXT_FEATURES))
    return sample, jnp.asarray([0.3, 0.7]), TextContext(text, jnp.ones((ROWS, TEXT_TOKENS), bool))


def _built(case) -> tuple:
    """The case's model, its variables and its inputs (`_inputs`): built once a process for every test of
    the case (`_built_named`), which reads them and changes none, the case's tests one CI group
    (`shared_setup("architectures")`)."""
    return _built_named(case.name)


@functools.cache
def _built_named(name: str) -> tuple:
    (case,) = [case for case in RECOMPUTED if case.name == name]
    model = models.build(case.architecture, **case.config)
    inputs = _inputs(case)
    # One program, where an initialization run op by op compiled each of its primitives apart.
    return model, nn.unbox(jax.jit(model.init)(jax.random.key(0), *inputs)), inputs


COVERED = [case for case in RECOMPUTED if case.name in GRADIENT_SEEDS]
"""The architectures that stand for a class of the gradient's covering (`GRADIENT_COVERING`)."""


@pytest.mark.shared_setup("architectures", by=r"[a-z0-9_+]+")
@pytest.mark.parametrize("case", RECOMPUTED, ids=[case.name for case in RECOMPUTED])
def test_an_architectures_remat_rungs_climb_and_restore(case):
    """Every architecture test_architectures.py trains that climbs a remat
    ladder, decoders and DiT stacks, at its size there."""
    _climbs_and_restores(*_built(case))


@pytest.mark.shared_setup("architectures", by=r"[a-z0-9_+]+")
def test_a_packed_feed_forwards_gate_held_apart_from_its_up_lies_where_its_rung_places_it():
    """A feed-forward whose gate and up projections are one product (gpt-oss's interleaved experts') under a
    rung offloading the gate's and saving the up's (`minimal_with_context_offload_gate`) keeps its gate's half
    on the host: fewer device bytes for its backward than the rung saving both (`minimal_with_context`), more
    than the one offloading both (`..._offload_mlpwi`), as a feed-forward of two products keeps them (row
    21047: the one product under both names stayed whole on the device)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    (case,) = [case for case in RECOMPUTED if case.name == "causal_transformer+gpt_oss"]
    model, variables, inputs = _built(case)
    variables = _zeros_drawn(variables)
    kept = [_saved(model.clone(remat=REMAT_POLICIES[name]), variables, inputs) for name in (
        "minimal_with_context", "minimal_with_context_offload_gate", "minimal_with_context_offload_mlpwi")]
    assert kept[0] > kept[1] > kept[2], kept


@pytest.mark.shared_setup("architectures", by=r"[a-z0-9_+]+")
@pytest.mark.parametrize("case", RECOMPUTED, ids=[case.name for case in RECOMPUTED])
def test_an_architectures_top_rung_steps_its_forward_as_it_does(case):
    _steps_its_forward(*_built(case))


@pytest.mark.shared_setup("architectures", by=r"[a-z0-9_+]+")
@pytest.mark.parametrize("case", [case for case in COVERED if case.name == "causal_transformer+mla"],
                         ids=["causal_transformer+mla"])
def test_a_covering_architectures_top_rung_steps_its_gradient_as_it_does(case):
    _steps_its_gradient(case.name, *_built(case))




def test_a_local_save_list_restores_as_itself_and_keeps_its_field_through_a_fits_walk():
    """A save list whose spans' reverses recompute each sub-block outside it (`RematPolicy.spanned_local`),
    off the ladder: its record names the field beside its lists, which a config reads back to the same
    policy (`remat_policy`); restored onto a decoder below its list's rung, it moves the decoder nowhere,
    where a record read as its lists alone climbed it to them (`decoder_recompute.restored`); a fit's walk
    extends no list of it (`keeping.saved`), and names a plan extends its list by keep the field
    (`keeping.saving`)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, remat_policy
    from dew.training.keeping import saved, saving

    local = dataclasses.replace(REMAT_POLICIES["minimal"], spanned_local=True)
    model = CausalTransformer(vocab_size=16, emb_features=8, num_heads=2, mlp_features=16, max_seq_len=8,
                              num_layers=2)
    record = model.clone(remat=local).recompute_record()
    assert remat_policy(record) == local, record
    assert model.restore_recompute(record).remat is None, model.restore_recompute(record).remat
    assert saved([model.clone(remat=local)]) is None
    (kept,) = saving([model.clone(remat=local)], ("normed",))
    assert kept.remat == dataclasses.replace(local, save=(*local.save, "normed")), kept.remat


def test_an_auto_loops_ladder_keeps_its_passes_whole_then_spans_then_recomputes_them_before_its_rungs():
    """A looped decoder whose loop leaves its passes' recomputation to its run's search (`Loop(remat="auto")`)
    climbs from its passes kept whole, its start, to each pass recomputed with its sub-blocks spanned where
    its layers recompute by a save list (their policy's `spanned_local`, derived from the loop's place alone,
    `decoder_recompute.layer_policy`), to each pass recomputed whole, its layers' rung as it stood, then up
    its rungs (`decoder_recompute.more`); each place records apart, a resume moving a decoder below a recorded
    place up to it from any place (`restore_recompute`), an offloading rung still told apart where its passes
    moved (`memory._uses_host_offload`); a pin of the passes' remat clears the place the search resolved
    (`with_passes`); a loop that states its remat, or none, climbs its rungs alone, recording them as every
    record before (row 17771)."""
    from dew.nn.backbones import decoder_recompute
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.backbones.decoder_stack import Loop
    from dew.objectives.lm import LMObjective
    from dew.registry import from_record, to_record
    from dew.training.keeping import same_rungs
    from dew.training.memory import _uses_host_offload

    minimal = REMAT_POLICIES["minimal"]
    plain = CausalTransformer(vocab_size=16, emb_features=8, num_heads=2, mlp_features=16, max_seq_len=8,
                              num_layers=2, remat=minimal)
    auto = plain.clone(loop=Loop(steps=2, remat="auto"))
    assert from_record(CausalTransformer, to_record(auto, CausalTransformer)) == auto
    # The planner's field takes no place among a loop's positional fields: a call's seventh is `reinject`.
    positional = (2, True, None, False, None, False, True)
    assert Loop(*positional).reinject

    def climbed(model, count):
        places = [model]
        for _ in range(count):
            places.append(places[-1].recompute_more())
        return places

    start, spanned, whole, rung = climbed(auto, 3)
    assert (start.loop.checkpoints, spanned.loop.checkpoints, whole.loop.checkpoints) == (False, True, True)
    assert spanned.remat == whole.remat == minimal, (spanned.remat, whole.remat)
    assert decoder_recompute.layer_policy(spanned) == dataclasses.replace(minimal, spanned_local=True)
    assert decoder_recompute.layer_policy(whole) == minimal
    assert rung.loop.planned_remat == "whole" and rung.remat == plain.recompute_more().remat
    records = [place.recompute_record() for place in (start, spanned, whole, rung)]
    assert len({repr(record) for record in records}) == 4 and records[0] == plain.recompute_record(), records
    places = (start, spanned, whole, rung)
    for earlier, place in itertools.combinations(range(4), 2):
        assert places[earlier].restore_recompute(records[place]) == places[place], (earlier, place)
    offloading = auto.clone(remat=REMAT_POLICIES["minimal_offloaded"]).recompute_more()
    assert offloading.loop.planned_remat is not None
    assert _uses_host_offload(LMObjective(offloading, seq_len=8))
    for pinned in (False, True):
        assert rung.with_passes(remat=pinned) == rung.clone(loop=Loop(steps=2, remat=pinned)), pinned
    # A run stating its rung moves its passes alone, its layers' rung theirs.
    assert same_rungs([spanned], [start]) and same_rungs([whole], [start]) and not same_rungs([rung], [start])
    for stated in (plain, plain.clone(loop=Loop(steps=2, remat=True))):
        assert stated.recompute_more() == stated.clone(remat=plain.recompute_more().remat)
        assert stated.recompute_record() == plain.recompute_record()
    unlisted = auto.clone(remat=None)
    whole_passes = Loop(steps=2, remat="auto", planned_remat="whole")
    assert unlisted.recompute_more() == unlisted.clone(loop=whole_passes)


def test_an_auto_loop_unsearched_keeps_its_passes_whole_and_recomputed_replays_its_block():
    """A looped decoder's training step (two passes of two layers, a save-list rung): under
    `Loop(remat="auto")` unsearched it keeps each pass whole, its compiled step issuing as many dots as with
    the loop's remat off, and fewer than where its search recomputes each pass (`planned_remat="whole"`),
    which replays each pass's layers before their own rung replays them again (row 17771)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.backbones.decoder_stack import Loop

    model = CausalTransformer(vocab_size=16, emb_features=8, num_heads=2, mlp_features=16, max_seq_len=8,
                              num_layers=2, remat=REMAT_POLICIES["minimal"])
    tokens = jnp.zeros((1, 8), jnp.int32)

    def dots(loop):
        looped = model.clone(loop=loop)
        variables = nn.unbox(jax.eval_shape(lambda: looped.init(jax.random.key(0), tokens)))

        def step(variables):
            return jax.grad(lambda v: jnp.sum(_call(looped, v, (tokens,)).astype(jnp.float32)))(variables)

        text = jax.jit(step).lower(variables).compile().as_text()
        return text.count(" dot(") + text.count("custom-call(")

    off, auto, whole = (dots(Loop(steps=2, remat=remat, planned_remat=planned))
                        for remat, planned in ((False, None), ("auto", None), ("auto", "whole")))
    assert auto == off < whole, (off, auto, whole)


@attending("reference")
def test_delta_out_proj_split_and_no_conv_policy_cut_saved_bytes_and_preserve_gradients():
    """Splitting `Residual.DELTA_IN_PROJ` / `Residual.DELTA_OUT_PROJ` preserves legacy `delta_proj`
    aggregate semantics in `RematPolicy` records (`save`/`offload`), reduces saved device residual bytes on
    a real hybrid GDN+attention model (`qwen35-tiny`), keeps offloading/recurrent registries aligned, and
    preserves gradients against float64 truth (check 1)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, RematPolicy, remat_policy
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.nn.residuals import Residual
    from dew.training.keeping import RECURRENT

    assert {Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ} <= RECURRENT
    assert {Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ} <= set(GatedDeltaNetMixer.residuals)
    offload_all = REMAT_POLICIES["minimal_with_context_mixer_normed_delta_proj_scan_conv_memory_offload"]
    assert {Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ} <= set(offload_all.offload)
    assert not ({Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ} & set(offload_all.save))
    # Legacy explicit `delta_proj` save/offload records normalize to both input and output GDN projections.
    legacy_save = remat_policy({"save": ["delta_proj"]})
    legacy_offload = remat_policy({"offload": ["delta_proj"]})
    assert legacy_save == RematPolicy(save=(Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ))
    assert legacy_offload == RematPolicy(offload=(Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ))

    source = loaded("qwen35-tiny")
    rows = tokens("qwen35-tiny")
    variables = _zeros_drawn(source.variables)

    p_ctx = REMAT_POLICIES["save_dot_with_context_except_mlpwi"]
    p_no_conv = REMAT_POLICIES["save_dot_with_context_delta_in_proj_scan_except_mlpwi"]
    p_plus_out = remat_policy({"save": [*p_ctx.save, "delta_proj", "scan"]})
    p_with_conv = REMAT_POLICIES["save_dot_with_context_delta_proj_scan_conv_except_mlpwi"]
    p_min = REMAT_POLICIES["minimal"]
    p_min_scan = REMAT_POLICIES["minimal_with_scan"]
    p_min_scan_conv = REMAT_POLICIES["minimal_with_scan_and_conv"]

    with stacked(scanned=False):
        b_ctx, b_no_conv, b_plus_out, b_with_conv, b_min, b_min_scan, b_min_scan_conv = (
            _saved(source.model.clone(remat=p), variables, (rows,), method="logits")
            for p in (p_ctx, p_no_conv, p_plus_out, p_with_conv, p_min, p_min_scan, p_min_scan_conv)
        )
    assert b_ctx < b_no_conv < b_plus_out < b_with_conv, (b_ctx, b_no_conv, b_plus_out, b_with_conv)
    assert b_min < b_min_scan < b_min_scan_conv, (b_min, b_min_scan, b_min_scan_conv)

    target = source.model.clone(remat=p_no_conv)
    with jax.enable_x64(new_val=True):
        wide = float64_held(variables)
        twin = float64_twin(source.model)
    assert_as_exact(
        lambda *drawn: _stepped(judged(target), variables, drawn, method="logits"),
        dew_path(lambda *drawn: _stepped(judged(source.model), variables, drawn, method="logits")),
        lambda seed: _redrawn((rows,), seed),
        "qwen35-tiny save_dot_with_context_delta_in_proj_scan_except_mlpwi gradient",
        seeds=GRADIENT_SEEDS["qwen35-tiny"],
        truth_fn=lambda *drawn: _stepped(judged(twin), wide, drawn, method="logits"),
    )
