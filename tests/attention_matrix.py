"""Attention's check-1 matrix (tests/kernel_matrix.py): the route's training step on par with the reference.

Each cell runs the template's route (`attention_route.attend`) as a user's training step does, the forward and
its backward in one program, so XLA builds what it builds around the launches there: row 3180's dK and dV held
one buffer only under a dynamic-slice fusion the route's own program made, while the backward alone in its own
program was right. The output and every gradient are held to the reference path's (check 1) with their float64
terms (`attention_oracle.attention_terms`), so a causal query keeping few keys is held to its terms' rounding,
not its own cancelled size. The backward's launch form is pinned where the Mosaic mainloop serves it: the one
launch, or the one over shared keys, at the config the derivation takes, which must be of that form; two
launches at the derivation's where it takes two, else (a call whose derivation takes one, two launches its
deterministic mode's) at the dK/dV launch on the layout whose consumers feed their rings (`FED`).
"""

import concurrent.futures
import contextlib
import functools
import multiprocessing

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import kept, traced_attention_terms
from gpu_flow import cell
from kernel_matrix import AXES
from reference_error import assert_as_exact
from test_attention_mosaic import FED, WGMMA, _residuals

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import attention as template, attention_mosaic, attention_route, report
from dew.nn.kernels.templates.hooks import Hook, Side

MAINLOOP = "attention_mainloop"
"""The choice of the mainloop the route's passes run on (`attention_route.MAINLOOP`)."""
CHOICES = frozenset({MAINLOOP})
"""The `generation.CHOICES` entries the cells run (tests/test_kernel_matrix.py's union, row 184); the public
op's kernels, the template's among them, are tests/attention_kernels_matrix.py's."""
KERNELS = {MAINLOOP: frozenset({"mosaic", "triton"})}
"""The mainloops the cells run under test (row 4513): each cell asserts its passes take them, the Mosaic one
where it pins the backward's launch form; which takes an unpinned pass is the route's to derive."""
LENGTH = 1024
DOCUMENTS = 4
CAP = 2.0
"""A softcap's cap: the scaled logits of unit Gaussians are of its size, so its slope varies across them."""
SEEDS = 8
HEADS = {"mha": (8, 8), "gqa-8-2": (8, 2), "gqa-8-4": (8, 4)}
"""Query heads over key heads, by the `heads` axis's value."""
BIAS = {"key-bias": template.Kind.KEY, "tile-bias": template.Kind.TILE}
"""The kind of the two parameters a bias hook adds, `s + a + 2 b`."""


@functools.cache
def _masked(mask: str):
    """A call's spans under `mask`, and the keys each query keeps."""
    segments = (np.repeat(np.arange(DOCUMENTS, dtype=np.int32), LENGTH // DOCUMENTS)[None]
                if mask == "documents" else None)
    causal = mask != "full"
    # Formed on the host: a GPU tier part's prepare builds its cells where its device computes nothing.
    with jax.default_device(jax.devices("cpu")[0]):
        spans = template.spans(LENGTH, LENGTH, 1, causal=causal,
                               segment_ids=None if segments is None else jnp.asarray(segments))
    return spans, kept(LENGTH, LENGTH, causal=causal, segment_ids=segments)


def _case(case: dict[str, str]):
    """`case`'s call: its operands' shapes and dtype, its spans and the keys they keep."""
    heads, kv_heads = HEADS[case["heads"]]
    return heads, kv_heads, int(case["width"]), jnp.dtype(case["dtype"]), *_masked(case["mask"])


def _softcapped(s, q_pos, k_pos):
    """The softcap hook's logits."""
    return CAP * jnp.tanh(s / CAP)


def _biased(s, q_pos, k_pos, a, b):
    """A bias hook's logits, its two parameters added."""
    return s + a.astype(s.dtype) + 2.0 * b.astype(s.dtype)


def _hooks(case: dict[str, str], params: tuple) -> template.Hooks | None:
    """`case`'s hook over its drawn `params`: one function a hook, so every case's call of it is the one the
    template's analyses of a hook (its legality, traced at each tile shape) are kept for."""
    if case["hook"] == "softcap":
        return template.Hooks(score=Hook(_softcapped))
    if case["hook"] in BIAS:
        return template.Hooks(score=Hook(_biased, tuple(Side(param, BIAS[case["hook"]]) for param in params)))
    return None


def _param_shape(kind: template.Kind, heads: int) -> tuple:
    """A parameter of `kind`'s shape: a key's `[B, H, K]`, a tile's `[B, H, Q, K]`."""
    return (1, heads, LENGTH) if kind is template.Kind.KEY else (1, heads, LENGTH, LENGTH)


def terms_of(keep, heads: int, *, kind: template.Kind | None = None, softcap: float | None = None):
    """The output's and the gradients' float64 terms (`traced_attention_terms`, a program a GPU tier's
    prepare compiles ahead) of a step `s + a + 2 b` under two parameters of `kind` (a bias of the logits, its
    terms an entry's, summed over the queries a key's shares, twice them for `b`), or under a `softcap`, or
    neither."""
    def terms(query, key, value, dout, *params):
        with jax.enable_x64(new_val=True):
            bias = None
            if kind is not None:
                def tile(param):
                    param = jnp.asarray(param, jnp.float64)
                    return param[:, :, None, :] if kind is template.Kind.KEY else param

                bias = jnp.broadcast_to(tile(params[0]) + 2.0 * tile(params[1]), (1, heads, LENGTH, LENGTH))
            out, dq, dk, dv, *entries = traced_attention_terms(query, key, value, dout, keep, softcap=softcap,
                                                               bias=bias)
            if kind is None:
                return out, dq, dk, dv
            shared = (jnp.sqrt(jnp.sum(jnp.square(entries[0]), axis=2)) if kind is template.Kind.KEY
                      else entries[0])
            return out, dq, dk, dv, shared, 2.0 * shared

    return terms


def _form(case: dict[str, str]) -> tuple[bool | None, bool]:
    """`case`'s form, `(natural, accurate)`: the accurate form's natural logits and accurate sums
    (docs/design/testing.md), or the fast form's default fold (None) and fast sums."""
    return (True, True) if case["form"] == "accurate" else (None, False)


def _backward_op(case: dict[str, str]):
    """`case`'s Mosaic backward op, its bound arguments and the device it is read for, under the case's
    generation (`attention_mosaic._backward_call`): abstract operand specs, no materialized buffers."""
    heads, kv_heads, width, dtype, spans, _ = _case(case)
    query = jax.ShapeDtypeStruct((1, LENGTH, heads, width), dtype)
    key = jax.ShapeDtypeStruct((1, LENGTH, kv_heads, width), dtype)
    params = (tuple(jax.ShapeDtypeStruct(_param_shape(BIAS[case["hook"]], heads), jnp.float32)
                    for _ in range(2)) if case["hook"] in BIAS else ())
    residuals = jax.eval_shape(lambda: _residuals(query.shape))
    natural, accurate = _form(case)
    natural = attention_mosaic.NATURAL if natural is None else natural
    op, args = attention_mosaic._backward_call(query, key, key, spans, _hooks(case, params), query, residuals,
                                               scale=None, natural=natural, accurate=accurate)
    return op, op.bind(*args, interpret=False), generation.gpu_target()


def _two_launch_pin(op, ba, target, width: str, *, certified: bool = False):
    """Two-launch fallback pin (`FED`) when legal on `target` (and certified when requested), else None."""
    candidate = attention_mosaic.BackwardTiles(
        64, 64, 2, 1, columns=2 if width == "256" else 1, family=WGMMA, **FED)
    if op.legal(ba, candidate, target) and (not certified or report.certified(op, ba, candidate) == ()):
        return candidate
    return None


def _routed(call: tuple[tuple[str, str], ...], certified: bool, need_two: bool):
    """What the Mosaic backward does with a call (`case` but its launch), under the call's generation:
    whether it declines it, and else its config and (only when `need_two` and `config.fused`) the two
    launches' pin (`FED`) where legal and certified. Its derivation's offer, or where `certified` the one a
    run takes (`KernelOp.taken`: its derived config, or the next where that one spills as the GPU assembles
    it alone, on a compile-only GPU of the generation; declined where none holds, as its route then takes
    another mainloop before the call, `Template.holds`)."""
    case = dict(call)
    certifying = (report.certifying(generation.compile_only_gpus(case["generation"])[0]) if certified
                  else contextlib.nullcontext())
    with generation.assumed(case["generation"]), certifying:
        op, ba, target = _backward_op(case)
        if op.declined(ba, target) is not None:
            return True, None, None
        config = op.taken(ba) if certified else op.derived(ba, target)
        if config is None and certified:
            return True, None, None
        two = (_two_launch_pin(op, ba, target, case["width"], certified=certified)
               if need_two and config is not None and config.fused else None)
        return False, config, two


@functools.cache
def _route(call: tuple[tuple[str, str], ...], need_two: bool):
    """The derivation's offer for a call (`_routed`)."""
    return _routed(call, certified=False, need_two=need_two)


_CERTIFYING: dict[str, concurrent.futures.ProcessPoolExecutor] = {}
"""A process of each GPU generation's, which certifies its calls' backwards (`_certified_route`): Mosaic GPU
compiles a module once a process, for one architecture."""


@functools.cache
def _certified_route(call: tuple[tuple[str, str], ...], need_two: bool):
    """A call's route as a run takes it (`_routed`), certified in its generation's own process."""
    name = dict(call)["generation"]
    if name not in _CERTIFYING:
        _CERTIFYING[name] = concurrent.futures.ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    return _CERTIFYING[name].submit(
        functools.partial(_routed, certified=True, need_two=need_two), call).result()


def pin_of(case: dict[str, str], *, certified: bool = False) -> attention_mosaic.BackwardTiles | None:
    """The backward config `case` pins (its launch form on the Mosaic mainloop, the module's docstring), or
    None where another mainloop runs its backward; raises where the route serves no such form. Its route's
    derivation's offer (`_route`), or as a run takes it where `certified` (`_certified_route`)."""
    call = tuple((axis, value) for axis, value in case.items() if axis != "launch")
    need_two = case["launch"] == "two"
    declined, derived, two = (_certified_route if certified else _route)(call, need_two)
    if declined:
        if not need_two:
            raise ValueError(f"the Mosaic backward declines {case}: no form but another mainloop's")
        return None
    if derived is None:
        raise ValueError(f"the Mosaic backward derives no config for {case}")
    if need_two:
        config = derived if not derived.fused else two
    elif derived.fused and derived.shared_keys == (case["launch"] == "shared-keys"):
        config = derived
    else:
        config = None
    if config is None:
        raise ValueError(f"the route serves no {case['launch']} launch for {case}")
    return config


def _launch_form(config: attention_mosaic.BackwardTiles) -> str:
    """The matrix `launch` axis value for a Mosaic backward config."""
    return "shared-keys" if config.shared_keys else "one" if config.fused else "two"


@functools.cache
def _supported_launches(call: tuple[tuple[str, str], ...]) -> frozenset[str]:
    """The matrix `launch` axis values the Mosaic backward derivation offers for `call`: derived once per
    call through `MosaicBackward.derived_category` without retaining bound operand arrays across calls."""
    case = dict(call)
    with generation.assumed(case["generation"]):
        op, ba, target = _backward_op(case)
        winner = op.derived_category(ba, target, _launch_form)
        if winner is None or winner == "two":
            return frozenset({"two"})
        if _two_launch_pin(op, ba, target, case["width"]) is not None:
            return frozenset({winner, "two"})
        return frozenset({winner})


CENSUS_CLASSES = {"heads": "mha"}
"""Axis values the backward's derivation takes alike, each class read once by the census (`supported`) at its
one value: its query and key heads, every one of the census's 1,296 calls deriving the same config under
each (ATTN-OPUS-CENSUS, 52e635687)."""


def supported(case: dict[str, str]) -> bool:
    """Whether the route's derivation offers `case` (tests/kernel_matrix.py's census): its backward on the
    Mosaic mainloop in the case's launch form (the one launch only where the derivation takes one,
    `pin_of`), or on another mainloop in two. The derivation's offer, not what a run takes: certification
    steps a proposal that spills to the next, which may be another form (`served`); its call read at its
    class's value of each axis the derivation takes alike (`CENSUS_CLASSES`)."""
    call = tuple((axis, CENSUS_CLASSES.get(axis, value)) for axis, value in case.items() if axis != "launch")
    return case["launch"] in _supported_launches(call)


def served(case: dict[str, str]) -> bool:
    """Whether the route serves `case` as a run takes it (a declared cell's check, tests/kernel_matrix.py):
    `supported` with the backward's config certified (`pin_of(certified=True)`), each call compiled for its
    generation's GPU in a process of that generation (an sm90 shared-keys cell whose derived proposal spills
    is served by its certified one, two consumers fed)."""
    try:
        pin_of(case, certified=True)
    except ValueError:
        return False
    return True


def _step(case: dict[str, str], spans, *, reference: bool):
    """`case`'s training step: the output, and the gradients of `sum(out * dout)` of its query, key, value
    and hook parameters, through the route (its launch form pinned) or the reference path."""
    natural, accurate = _form(case)

    def step(query, key, value, dout, *params):
        def attended(query, key, value, *params):
            hooks = _hooks(case, params)
            if reference:
                out = template.reference(query, key, value, spans, hooks)
            else:
                out = attention_route.attend(query, key, value, spans, hooks, natural=natural,
                                             accurate=accurate)
            return jnp.asarray(out)

        out, pull = jax.vjp(attended, query, key, value, *params)
        return (out, *pull(dout.astype(out.dtype)))

    return step


def operands(width: int, heads: int, kv_heads: int, dtype, kind: template.Kind | None = None):
    """A draw of an attention training step's operands by seed: unit Gaussians in `dtype` (and, under a hook
    of `kind`, its two parameters, fp32, of half that size), for the matrix's cells and the in-place
    regressions (attention_inplace_operands) alike."""
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 6)
        query, dout = (jax.random.normal(stream, (1, LENGTH, heads, width), dtype) for stream in streams[:2])
        key, value = (jax.random.normal(stream, (1, LENGTH, kv_heads, width), dtype)
                      for stream in streams[2:4])
        params = (() if kind is None else
                  tuple(0.5 * jax.random.normal(stream, _param_shape(kind, heads), jnp.float32)
                        for stream in streams[4:]))
        return query, key, value, dout, *params

    return draw


def _drawn(case: dict[str, str]):
    """A draw of `case`'s operands by seed (`operands`)."""
    heads, kv_heads, width, dtype, _, _ = _case(case)
    return operands(width, heads, kv_heads, dtype, BIAS.get(case["hook"]))


CASES = (
    ('sm90', '256', 'gqa-8-4', 'causal', 'plain', 'two', 'float32', 'fast'),
    ('sm80', '64', 'mha', 'full', 'key-bias', 'two', 'bfloat16', 'accurate'),
    ('sm90', '128', 'mha', 'documents', 'softcap', 'shared-keys', 'float16', 'fast'),
    ('sm80', '128', 'gqa-8-2', 'causal', 'tile-bias', 'two', 'float16', 'accurate'),
    ('sm90', '64', 'gqa-8-2', 'full', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '64', 'gqa-8-4', 'documents', 'softcap', 'two', 'float32', 'accurate'),
    ('sm90', '256', 'mha', 'full', 'tile-bias', 'two', 'float32', 'accurate'),
    ('sm90', '256', 'gqa-8-2', 'causal', 'softcap', 'shared-keys', 'bfloat16', 'fast'),
    ('sm90', '128', 'gqa-8-4', 'full', 'plain', 'shared-keys', 'float16', 'fast'),
    ('sm80', '256', 'gqa-8-2', 'documents', 'key-bias', 'two', 'float16', 'fast'),
    ('sm90', '64', 'mha', 'causal', 'plain', 'one', 'float16', 'fast'),
    ('sm90', '64', 'gqa-8-4', 'documents', 'tile-bias', 'two', 'bfloat16', 'fast'),
    ('sm90', '128', 'gqa-8-2', 'causal', 'key-bias', 'two', 'float32', 'fast'),
    ('sm90', '128', 'gqa-8-4', 'documents', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm90', '64', 'mha', 'full', 'softcap', 'one', 'bfloat16', 'fast'),
    ('sm80', '64', 'mha', 'causal', 'plain', 'two', 'bfloat16', 'accurate'),
    ('sm90', '64', 'gqa-8-4', 'causal', 'key-bias', 'two', 'bfloat16', 'fast'),
    ('sm80', '64', 'gqa-8-2', 'documents', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '256', 'gqa-8-4', 'causal', 'plain', 'shared-keys', 'bfloat16', 'fast'),
    ('sm80', '256', 'mha', 'documents', 'plain', 'shared-keys', 'bfloat16', 'fast'),
    ('sm80', '64', 'mha', 'causal', 'plain', 'one', 'bfloat16', 'fast'),
    ('sm80', '128', 'gqa-8-4', 'causal', 'plain', 'shared-keys', 'float16', 'fast'),
    ('sm80', '256', 'mha', 'causal', 'plain', 'one', 'float16', 'fast'),
)
"""The cells' cases, each its axis values in `AXES`' order: the cases ledger rows name and every pair of axis
values the route serves (`kernel_matrix.covering("attention")`, regenerated where the axes or the route's
support change; a pair the route newly serves its covering's cell for it added, the others kept: an A100's
one-launch backward, which the register rule's calibration found within its registers, 65610c7ed30; its
causal width-256 one priced past its two launches since, row 12752, that cell two and the covering's
width-256 one-launch cell added; an A100's calls of documents, spans priced as their full calls since,
take the two launches, those cells two)."""


@cell("attention", covers=lambda case: dict(zip(AXES["attention"], case, strict=True)))
@pytest.mark.parametrize("case", [pytest.param(case, marks=generation_support.pinned(case[0]))
    for case in CASES], ids="-".join)
def a_routes_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The route's training step of `case` on its GPU on par with the reference path's (check 1), its launch
    form pinned as a run takes it (`pin_of(certified=True)`, the form its cell is declared served in): its
    passes on the Mosaic mainloop where it pins one, and on none but the GPU's mainloops (`KERNELS`)."""
    named = dict(zip(AXES["attention"], case, strict=True))
    heads, _, _, _, spans, keep = _case(named)
    config = pin_of(named, certified=True)

    def ours(*operands):
        if config is None:
            return _step(named, spans, reference=False)(*operands)
        with tuning.pinned({attention_mosaic.MosaicBackward: config}):
            return _step(named, spans, reference=False)(*operands)

    terms = terms_of(keep, heads, kind=BIAS.get(named["hook"]),
                     softcap=CAP if named["hook"] == "softcap" else None)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(ours), jax.jit(_step(named, spans, reference=True)), _drawn(named),
                        "-".join(case), seeds=SEEDS, terms=terms)
    recorded = {found.kernel for found in routes if found.choice == MAINLOOP}
    assert recorded <= KERNELS[MAINLOOP] and (config is None or "mosaic" in recorded), sorted(recorded)


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (tests/test_per_shard.py): the template's public call
    (`attention_kernels_matrix.heads_shard`, an H100's full attention over eight heads) with its mainloop
    `kernel` named (the runner names `choice`), over its heads a two-device tensor axis splits."""
    from attention_kernels_matrix import heads_shard

    del choice
    case = {"generation": "sm90", "kernel": "template", "width": "64", "heads": "mha", "mask": "full",
            "dtype": "bfloat16"}
    return {"tensor": heads_shard(case, "template")}
