#!/usr/bin/env python3
"""The recurrences' scoreboard: each real recurrent shape's chunked forward and forward plus
backward, timed in one GPU session for every arm that computes it, and one markdown row a shape.

Arms, each on the same operands:

- `dew`: `recurrence_chunk.chunk`, its route as the GPU's selectors pick it (Rime's launches where its
  planner takes the call; the short conv's is `hand`'s, `linear.causal_conv1d`; log-linear attention's
  `log_linear.log_linear_attention`);
- `hand`: the layer's route pinned to its port of fla (`fla_gdn` or `fla_kda`), or the short conv's kernel
  (`linear.causal_conv1d`);
- `xla`: the portable math in XLA (`chunk` with `generation.chosen`'s 'xla', `short_conv.xla_conv1d`);
- `native`: the short conv by XLA's own grouped conv (`_grouped_conv`), no kernel of Dew's;
- `fla`: fla's own torch/Triton kernels (`chunk_gated_delta_rule` on the queries and keys repeated
  over the value heads, as the layers hand them to it, `chunk_kda`, `causal_conv1d`,
  `chunk_log_linear_attn`, `chunk_lightning_attn`);
- `mamba_ssm`: mamba_ssm's `mamba_chunk_scan_combined`;
- `flashqla`: FlashQLA's TileLang kernels (`flash_qla.chunk_gated_delta_rule`, Hopper and Blackwell only),
  the gated delta rule's queries and keys a key head each, as its API takes them.

An arm that runs out of memory records the error in its row. Each arm records its peak device memory, the
spec's bar beside its time (docs/design/kernel-templates.md): its forward's and its forward plus backward's,
operands included, each arm a shape in a process of its own, so no other arm's or shape's buffers count
(JAX's peak is a process's, and never falls).

The JAX arms run in Dew's environment (`jax` mode, a process an arm and shape, which `jax` mode spawns) and
the torch arms in their own (`torch` mode, which imports neither JAX nor Dew), one after another on the same
GPU; `row` mode reads their JSON lines and prints the markdown rows. Each time is the mean of
`--repeats` calls after `--warmup`, in milliseconds, each call's kernels' device time summed on
either side (JAX's by CUPTI, `dew.telemetry.benchmark.device_time`; torch's by its profiler's CUDA events), so
no host dispatch enters either: a JAX arm timed by the host's clock around one call carried its dispatch,
which put the short conv's kernel behind fla's forward where its kernels ran ahead of fla's. Forward
plus backward is one call returning the outputs and their VJP
under the cotangents `do` and `dfinal`, as torch's backward runs after its forward.

MFU is the shape's model FLOPs (`flops`: `dew.nn.flops`' recurrent function, the same count for every
arm, chunk work excluded) over the time and the GPU's dense bf16 peak (`dew.nn.kernels.generation`'s
table); forward plus backward is counted as three times the forward.

    PYTHONPATH=src python tools/benchmark_recurrence.py jax --shape all --out runs.jsonl
    $FLA_ENV/bin/python tools/benchmark_recurrence.py torch --shape all --arm fla --out runs.jsonl
    $MAMBA_ENV/bin/python tools/benchmark_recurrence.py torch --shape all --arm mamba_ssm --out runs.jsonl
    python tools/benchmark_recurrence.py row runs.jsonl --sha <sha>
"""

import argparse
import contextlib
import dataclasses
import datetime
import importlib
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peak_memory


@dataclasses.dataclass(frozen=True)
class Shape:
    """A model's recurrent layer at one row of `length` tokens: `kind` 'gdn' (a decay a head),
    'kda' (a decay a key dimension), 'ssd' (Mamba2's, `key_heads` its groups, `key_width` its state,
    `value_width` its head width), 'loglinear' (log-linear attention on Mamba2's backbone, its fields the
    SSD's), 'lightning' (MiniMax's lightning attention: a decay a head, no delta rule, no write gate),
    'mamba3' (Mamba-3's SISO recurrence, its fields the SSD's: its state's key pairs turned a token) or
    'conv' (the short conv over the gated delta net's projection)."""
    kind: str
    key_heads: int
    value_heads: int
    key_width: int
    value_width: int
    chunk: int = 64
    taps: int = 4
    batch: int = 1
    length: int = 4096


SHAPES = {
    # tests/fixtures/hf/bonsai-27b-mlx-1bit/config.json (qwen3_5_text): 16 key heads, 48 value heads.
    'qwen3.5-27b-gdn': Shape('gdn', 16, 48, 128, 128),
    # tests/fixtures/hf/qwen3-coder-next-fp8/config.json (qwen3_next): 16 key heads, 32 value heads.
    'qwen3-next-gdn': Shape('gdn', 16, 32, 128, 128),
    # tests/fixtures/hf/kimi-linear-source/config.json: 32 KDA heads of 128.
    'kimi-linear-kda': Shape('kda', 32, 32, 128, 128),
    # tests/fixtures/hf/nemotron-h-4b/config.json: 96 heads of 80, 8 groups, state 128, chunk 256.
    'nemotron-h-4b-ssd': Shape('ssd', 8, 96, 128, 80, chunk=256),
    # tests/fixtures/hf/nemotron-h-30b-a3b/config.json: 64 heads of 64, 8 groups, state 128, chunk 128.
    'nemotron-h-30b-ssd': Shape('ssd', 8, 64, 128, 64, chunk=128),
    # The Qwen3.5-27B gated delta net's conv over its queries, keys and values.
    'qwen3.5-27b-conv': Shape('conv', 16, 48, 128, 128),
    # The Qwen3.5-9B gated delta net's conv over a training row of its 12,288 tokens (row 15422's B300).
    'qwen3.5-9b-conv': Shape('conv', 16, 32, 128, 128, length=12288),
    # fla's LogLinearMamba2Config (Mamba2Config's defaults): hidden 2048, expand 2, heads of 64, state 128,
    # one group: 64 heads (row 1446).
    'log-linear-mamba2': Shape('loglinear', 1, 64, 128, 64),
    # mamba_ssm's Mamba3 module defaults (modules/mamba3.py: d_state 128, expand 2, headdim 64, ngroups 1,
    # rope_fraction 0.5, chunk_size 64, SISO) at Mamba2Config's hidden 2048: 64 heads (row 7940).
    'mamba3-siso': Shape('mamba3', 1, 64, 128, 64),
    # tests/fixtures/hf/minimax-text-01/config.json: its lightning layers' 64 heads of 128 (M1's alike).
    'minimax-text-01-lightning': Shape('lightning', 64, 64, 128, 128),
    # Mamba-1 2.8B (mamba_ssm's mamba-2.8b: d_model 2560, expand 2, d_state 16): its selective scan over
    # 5120 channels of state 16, 8 rows of 2048 tokens (row 1300's H100 and A100 cells).
    'mamba-2.8b-selective': Shape('selective', 1, 1, 16, 5120, batch=8, length=2048),
}
"""The real shapes. Dory 1.0 4B has none: its layers are attention and MLP (its config.json)."""

ARMS = {'gdn': ('dew', 'hand', 'xla', 'fla', 'flashqla'),
        'kda': ('dew', 'hand', 'xla', 'fla'),
        'ssd': ('dew', 'xla', 'mamba_ssm'), 'conv': ('hand', 'xla', 'native', 'fla'),
        'loglinear': ('dew', 'xla', 'fla'), 'lightning': ('dew', 'xla', 'fla'),
        'mamba3': ('dew', 'xla'),
        'selective': ('dew', 'xla', 'mamba_ssm')}

JAX_ARMS = ('dew', 'hand', 'xla', 'native')
"""The arms `jax` mode runs (`jax_arms`), each on the shapes whose `ARMS` list it."""

TORCH_ARMS = ('fla', 'flashqla', 'mamba_ssm')
"""The arms `torch` mode runs (`torch_arm`), one a process, each on the shapes whose `ARMS` list it."""

MODE_ARMS = {'jax': JAX_ARMS, 'torch': TORCH_ARMS}


class Unselected(ValueError):
    """A command whose shape and arm name no run (`selected`)."""


def selected(mode: str, shape: str, arm: str | None) -> list[tuple[str, tuple[str, ...]]]:
    """The shapes `mode` runs for `--shape shape` and `--arm arm`, each beside the arms it runs there: its
    `ARMS` that are the mode's (`MODE_ARMS`), `arm` alone where one is named. Every shape for 'all', each
    listing none of them left out; a command that runs none refused (`Unselected`), naming the valid
    choices, before anything is imported or allocated: an unknown shape, torch mode without an arm, which
    names one, an arm of the other mode (`jax --arm fla`, `torch --arm xla`), and a shape listing none of the
    mode's arms or not the one named (`jax --shape mamba3-siso --arm hand`). Each ran nothing and exited 0."""
    if shape != 'all' and shape not in SHAPES:
        raise Unselected(f"no shape {shape!r}: one of {sorted(SHAPES)} or 'all'")
    if mode == 'torch' and arm is None:
        raise Unselected(f"torch mode names its arm: one of {list(TORCH_ARMS)}")
    if arm is not None and arm not in MODE_ARMS[mode]:
        raise Unselected(f"{mode} mode runs no arm {arm!r}: its arms are {list(MODE_ARMS[mode])}")
    runs = []
    for name in sorted(SHAPES) if shape == 'all' else [shape]:
        valid = tuple(each for each in ARMS[SHAPES[name].kind] if each in MODE_ARMS[mode])
        if arms := tuple(each for each in valid if arm in (None, each)):
            runs.append((name, arms))
        elif shape != 'all':
            raise Unselected(f"{mode} mode runs no arm {arm!r} on {name}: its arms there are {list(valid)}")
    if not runs:
        raise Unselected(f"{mode} mode runs no arm {arm!r} on any shape")
    return runs


def flops(shape: Shape) -> float:
    """The forward's model FLOPs, the recurrent function's (`dew.nn.flops`): the delta rule's
    `6 H K V` a token, the SSD's and lightning attention's `4 H N P` (the memory's write and read), the
    depthwise conv's `2 C K_taps` over its channels."""
    from dew.nn import flops as model

    lengths = np.full(shape.batch, shape.length)
    if shape.kind == 'conv':
        channels = 2 * shape.key_heads * shape.key_width + shape.value_heads * shape.value_width
        return model.conv_flops(lengths, channels, channels, shape.taps, groups=channels)
    if shape.kind in ('ssd', 'lightning', 'mamba3'):
        return model.ssd_flops(lengths, shape.value_heads, shape.key_width, shape.value_width)
    if shape.kind == 'selective':
        # Each channel a head of one value column: its state's write and read, `4 D N` a token.
        return model.ssd_flops(lengths, shape.value_width, shape.key_width, 1)
    if shape.kind == 'loglinear':
        return model.log_linear_flops(lengths, shape.value_heads, shape.key_width, shape.value_width,
                                      _levels(shape.length))
    return model.delta_flops(lengths, shape.value_heads, shape.key_width, shape.value_width)


def operands(shape: Shape, seed: int = 0) -> dict[str, np.ndarray]:
    """The arms' shared operands as fp32 host arrays, which each arm casts to bf16 as it takes them:
    l2-normalised queries and keys, values, a log decay in (-inf, 0) a head or a key dimension, a
    write gate in (0, 1), and the cotangents; for the SSD `x`, a step through softplus, `A`, `B`,
    `C` and `D`; for the conv a projection and its taps."""
    rng = np.random.default_rng(seed)
    batch, length = shape.batch, shape.length

    def normal(*dims):
        return rng.standard_normal(dims).astype(np.float32)

    if shape.kind == 'conv':
        channels = 2 * shape.key_heads * shape.key_width + shape.value_heads * shape.value_width
        return {'x': normal(batch, length, channels), 'taps': 0.5 * normal(channels, shape.taps),
                'dy': normal(batch, length, channels)}
    if shape.kind == 'selective':
        channels, state = shape.value_width, shape.key_width
        return {'x': normal(batch, length, channels),
                'dt': np.log1p(np.exp(normal(batch, length, channels) - 2.0)),
                'A': -np.exp(rng.uniform(0.0, np.log(16.0), (channels, state))).astype(np.float32),
                'B': normal(batch, length, state), 'C': normal(batch, length, state), 'D': normal(channels),
                'dy': normal(batch, length, channels)}
    if shape.kind == 'mamba3':
        # A rank a token (SISO): `x` `[B, S, 1, H, P]`, `B` and `C` `[B, S, 1, G, N]`, the trapezoid's
        # `lambda` in (0, 1) and the angles' rates in (-pi, pi) over half the state's pairs (`theta`).
        heads, groups, state = shape.value_heads, shape.key_heads, shape.key_width
        return {'x': normal(batch, length, 1, heads, shape.value_width),
                'dt': np.log1p(np.exp(normal(batch, length, heads) - 2.0)),
                'A': -np.exp(rng.uniform(0.0, np.log(16.0), heads)).astype(np.float32),
                'B': normal(batch, length, 1, groups, state), 'C': normal(batch, length, 1, groups, state),
                'lam': 1 / (1 + np.exp(-normal(batch, length, heads))),
                'theta': np.pi * np.tanh(normal(batch, length, groups, state // 4)),
                'dy': normal(batch, length, 1, heads, shape.value_width),
                'dfinal': normal(batch, heads, shape.value_width, state)}
    if shape.kind == 'ssd':
        heads, groups = shape.value_heads, shape.key_heads
        return {'x': normal(batch, length, heads, shape.value_width),
                'dt': np.log1p(np.exp(normal(batch, length, heads) - 2.0)),
                'A': -np.exp(rng.uniform(0.0, np.log(16.0), heads)).astype(np.float32),
                'B': normal(batch, length, groups, shape.key_width),
                'C': normal(batch, length, groups, shape.key_width), 'D': normal(heads),
                'dy': normal(batch, length, heads, shape.value_width),
                'dfinal': normal(batch, heads, shape.value_width, shape.key_width)}
    q, k = (normal(batch, length, shape.key_heads, shape.key_width) for _ in range(2))
    q, k = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (q, k))
    decay = (batch, length, shape.value_heads) + ((shape.key_width,) if shape.kind == 'kda' else ())
    given = {'q': q, 'k': k, 'v': normal(batch, length, shape.value_heads, shape.value_width),
             'g': -np.log1p(np.exp(normal(*decay) + 2.0)).astype(np.float32) / 8,
             'beta': 1 / (1 + np.exp(-normal(batch, length, shape.value_heads))),
             'do': normal(batch, length, shape.value_heads, shape.value_width),
             'dfinal': normal(batch, shape.value_heads, shape.key_width, shape.value_width)}
    if shape.kind == 'lightning':
        # MiniMax layer zero: the release's ALiBi slopes times its layer factor 1 + 1e-5.
        # A benchmark arm holds this vector constant; do not substitute random per-token gates
        # for one implementation, nor FLA's different default head schedule for the other.
        heads = shape.value_heads
        base = 1 << (heads.bit_length() - 1)
        # ALiBi's even schedule followed by odd-indexed heads of the next power of two. The
        # live Torch reference process intentionally has no Dew/JAX dependency.
        exponents = np.concatenate((np.arange(1, base + 1) / base,
                                    np.arange(1, 2 * (heads - base), 2) / (2 * base)))
        given['slope'] = -np.exp2(-8 * exponents).astype(np.float32) * np.float32(1. + 1e-5)
        given['g'] = np.broadcast_to(given['slope'], (batch, length, shape.value_heads))
    if shape.kind == 'loglinear':
        # Each query's level weights, softplus as fla's layer forms them.
        given['scales'] = np.log1p(np.exp(normal(batch, length, shape.value_heads, _levels(length))))
    return given


def _levels(length: int) -> int:
    """The level weights a token of a `length`-token sequence takes, fla's `ceil(log2 T) + 1`
    (`log_linear.levels`, which `torch` mode, importing no Dew, cannot call)."""
    return int(np.ceil(np.log2(length))) + 1


def _grouped_conv(x, taps):
    """The short conv with SiLU by XLA's own depthwise conv (`jax.lax.conv_general_dilated`, a group a
    channel, `K - 1` zeros before the tokens), in fp32, rounded once to `x`'s dtype (row 15445). It is no
    kernel of Dew's: a reference whose general depthwise conv Dew's conv's forward and gradient outrun on
    Qwen3.5-27B's and 9B's convs."""
    import jax

    from dew.nn.activations import silu

    channels, _, width = taps.shape
    convolved = jax.lax.conv_general_dilated(
        x.astype(np.float32), taps.astype(np.float32), window_strides=(1,),
        padding=((width - 1, 0),), dimension_numbers=('NWC', 'OIW', 'NWC'), feature_group_count=channels,
        preferred_element_type=np.float32)
    return silu(convolved).astype(x.dtype)


def jax_parts(shape: Shape, host: bool = False) -> tuple[dict, dict, tuple, object]:
    """`shape`'s JAX arms by name (functions of its inputs), each arm's refusal where it does not take the
    shape, its inputs and its cotangents: `jax_arms` times them; a window of every family's cells
    (`forward_backward`) takes them as cases. `host` keeps the operands host arrays, so building them
    launches nothing on a device."""
    import jax.numpy as jnp

    from dew.nn import linear
    from dew.nn.kernels import short_conv

    given = {key: (np.asarray if host else jnp.asarray)(value) for key, value in operands(shape).items()}
    bf16 = jnp.bfloat16
    refusals = {}
    if shape.kind == 'conv':
        x, taps = given['x'].astype(bf16), given['taps'][:, None].astype(bf16)
        arms = {'hand': lambda x, taps: linear.causal_conv1d(x, taps),
                'xla': lambda x, taps: short_conv.xla_conv1d(x, taps, activation=True),
                'native': _grouped_conv}
        inputs, cotangents = (x, taps), given['dy'].astype(bf16)
    else:
        builder = {'ssd': _ssd_parts, 'loglinear': _loglinear_parts, 'lightning': _lightning_parts,
                   'mamba3': _mamba3_parts, 'selective': _selective_parts}.get(shape.kind, _gated_parts)
        inputs, routed, hands, refusals, cotangents = builder(shape, given)

        xla = _pinned(routed, gated_delta_rule='xla', ssd='xla', selective_scan='xla')
        arms = {'dew': routed, **hands, 'xla': xla}
    return arms, refusals, inputs, cotangents


def _pinned(routed, **kernels):
    """Keep the layer's hooks, placement and arithmetic when selecting one of its kernels."""
    from dew.nn.kernels import generation

    def run(*args):
        with generation.chosen(**kernels):
            return routed(*args)
    return run


def _ssd_parts(shape: Shape, given: dict) -> tuple:
    """An SSD shape's inputs, routed call, hand kernels (none: Rime's linear rule is its kernel), refusals and
    cotangents (`jax_parts`)."""
    import jax.numpy as jnp

    from dew.nn.kernels.recurrence_chunk import Chunk, chunk
    from dew.nn.mixers.mamba2 import SSD

    x, B, C = (given[key].astype(jnp.bfloat16) for key in ('x', 'B', 'C'))
    inputs = (x, given['dt'], given['A'], B, C, given['D'])

    def routed(x, dt, A, B, C, D):
        # The output in x's dtype, as the Mamba-2 layer (`mamba2._ssd`) and mamba_ssm's kernels return it.
        out, final = chunk(SSD, Chunk(C, B, x, beta=dt, rate=A, skip=D), chunk_size=shape.chunk,
                           dtype=x.dtype)
        return out, jnp.swapaxes(final, -1, -2)

    return inputs, routed, {}, {}, (given['dy'].astype(jnp.bfloat16), given['dfinal'])


def _selective_parts(shape: Shape, given: dict) -> tuple:
    """A Mamba-1 shape's (`_ssd_parts`'s): its selective scan as its layer calls it (`Mamba._scan`: the
    kernel its selector gives each product, `recurrence_selective.selective_scan`, the portable scan its
    fallback; its step already through softplus), `x`, the step, `B` and `C` in bf16 as mamba_ssm's bf16
    training takes them, `A` and `D` fp32. Its output alone timed and differentiated: mamba_ssm's
    `selective_scan_fn` takes no final state's cotangent (`SelectiveScanFn.backward(ctx, dout, *args)`)."""
    import functools

    import jax.numpy as jnp

    from dew.nn.kernels import recurrence_selective
    from dew.nn.mixers import mamba

    bf16 = jnp.bfloat16
    inputs = (given['x'].astype(bf16), given['dt'].astype(bf16), given['A'], given['B'].astype(bf16),
              given['C'].astype(bf16), given['D'])
    portable = functools.partial(mamba.selective_scan, chunk_size=shape.chunk)

    def routed(x, dt, A, B, C, D):
        out, _ = recurrence_selective.selective_scan(x, dt, A, B, C, D, None, None, portable=portable)
        return (out,)

    return inputs, routed, {}, {}, (given['dy'].astype(bf16),)


def _loglinear_parts(shape: Shape, given: dict) -> tuple:
    """A log-linear shape's (`_ssd_parts`'s): no kernel of its own beside its route's."""
    import jax.numpy as jnp

    from dew.nn.kernels import log_linear

    # The level weights in bf16 as fla's arm takes them, the two arms' inputs one draw's.
    inputs = (*(given[key].astype(jnp.bfloat16) for key in ('q', 'k', 'v')), given['g'],
              given['scales'].astype(jnp.bfloat16))

    def routed(q, k, v, g, scales):
        # Scaled by one, as fla's kernel is unscaled.
        return (log_linear.log_linear_attention(q, k, v, g, scales, scale=1.0),)

    return inputs, routed, {}, {}, (given['do'].astype(jnp.bfloat16),)


def _mamba3_parts(shape: Shape, given: dict) -> tuple:
    """A Mamba-3 shape's (`_ssd_parts`'s): its recurrence as its layer calls it (`mamba3.chunk_mamba3`, its
    state's key pairs turned a token, `Hooks.turns`), `x`, `B` and `C` in bf16 and the rest fp32, its output
    (fp32, as the call returns it) and final state differentiated. No kernel of its own beside its route's,
    the delta rule's selector's (`recurrence_chunk.GATED_DELTA`: Rime's launches on a GPU, the TPU's Pallas
    scan on a TPU, `recurrence_chunk.TPU_PORT`, row 7940)."""
    import jax.numpy as jnp

    from dew.nn.mixers.mamba3 import chunk_mamba3

    bf16 = jnp.bfloat16
    inputs = (given['x'].astype(bf16), given['dt'], given['A'], given['B'].astype(bf16),
              given['C'].astype(bf16), given['lam'], given['theta'])

    def routed(x, dt, A, B, C, lam, theta):
        out, carried = chunk_mamba3(x, dt, A, B, C, lam, theta, chunk_size=shape.chunk)
        return out, carried.state

    return inputs, routed, {}, {}, (given['dy'], given['dfinal'])


def _lightning_parts(shape: Shape, given: dict) -> tuple:
    """A lightning shape's (`_ssd_parts`'s): no kernel of its own beside its route's, fla's port taking no
    form without the delta rule. Its decay a constant of the call, as the layer's slopes are
    (`dew.nn.mixers.lightning`) and fla's `g_gamma`: no gradient reaches it (differentiated, the routed arm
    formed a decay gradient fla's never does)."""
    import jax.numpy as jnp

    from dew.nn.kernels.recurrence_chunk import Chunk, chunk
    from dew.nn.mixers.lightning import LIGHTNING

    inputs = tuple(given[key].astype(jnp.bfloat16) for key in ('q', 'k', 'v'))
    decay = given['slope']

    def routed(q, k, v):
        return chunk(LIGHTNING, Chunk(q, k, v, log_decay=decay), chunk_size=shape.chunk)

    return inputs, routed, {}, {}, (given['do'].astype(jnp.bfloat16), given['dfinal'])


def gated_hooks(shape: Shape):
    """A gated delta rule's or KDA's shape's hooks as its layer declares them: a gated delta net's nothing
    beyond its shape, Kimi's its least log decay a token (`KimiDeltaAttention.declared`), so an arm times the
    program its layer runs.
    Built here, the gated delta nets' arms timed unit queries their layers never declare and Kimi's no
    decay bound, its clamped prefix (row 12263)."""
    from dew.nn import kda
    from dew.nn.kernels import recurrence

    scale = shape.key_width ** -0.5
    if shape.kind != 'kda':
        return recurrence.Hooks(decay='scalar', scale=scale)
    layer = kda.KimiDeltaAttention(emb_features=shape.value_heads * shape.value_width,
                                   num_heads=shape.value_heads, head_dim=shape.key_width)
    return recurrence.Hooks(decay='vector', scale=scale, **layer.declared)


def _gated_parts(shape: Shape, given: dict) -> tuple:
    """A gated delta rule's or KDA's shape's (`_ssd_parts`'s), under its layer's hooks (`gated_hooks`)."""
    import jax.numpy as jnp

    from dew.nn.kernels.recurrence_chunk import Chunk, chunk

    hooks = gated_hooks(shape)
    inputs = (*(given[key].astype(jnp.bfloat16) for key in ('q', 'k', 'v')), given['g'],
              given['beta'].astype(jnp.bfloat16))

    def routed(q, k, v, g, beta):
        return chunk(hooks, Chunk(q, k, v, log_decay=g, beta=beta), chunk_size=shape.chunk)

    hand = _pinned(routed, gated_delta_rule='fla')

    return inputs, routed, {'hand': hand}, {}, (given['do'].astype(jnp.bfloat16), given['dfinal'])


def forward_backward(fn):
    """`fn`'s forward and backward of `cotangents`, which are an argument: `program` keeps each function it
    compiled, and a closure over them would keep every shape's until the sweep ended. The builders give the
    output's cotangent in the output's bf16 as the torch arms take theirs, outside the timed call: given in
    fp32, its cast was a launch of every timed call (100 of Kimi delta attention's training's 1723 MB of XLA
    traffic on an A100, row 5260), which no torch arm paid."""
    import jax

    def run(cotangents, *args):
        outputs, pull = jax.vjp(fn, *args)
        return outputs, pull(jax.tree.map(lambda c, o: c.astype(o.dtype), cotangents, outputs))
    return run


def jax_arms(name: str, shape: Shape, warmup: int, repeats: int, only: str) -> list[dict]:
    """The JAX arm `only`'s times and peak memory on `shape`, forward and forward plus backward, its peak
    the process's after each (`_jax_peak`), which `main` gives the arm alone."""
    from dew.nn.kernels.options import program
    from dew.telemetry.benchmark import device_time

    arms, refusals, inputs, cotangents = jax_parts(shape)
    rows = []
    for arm, fn in arms.items():
        if arm != only:
            continue
        row = {'shape': name, 'arm': arm}
        rows.append(row)
        if refusals.get(arm):
            row.update(fwd_ms=None, fwd_bwd_ms=None, refused=refusals[arm])
            continue
        parts = (('fwd_ms', program(fn), inputs),
                 ('fwd_bwd_ms', program(forward_backward(fn)), (cotangents, *inputs)))
        for part, compiled, given_args in parts:
            try:
                with device_time() as device:
                    measured = [device.kernels(compiled, *given_args) for _ in range(warmup + repeats)]
                kept = [_named(call) for call in measured[warmup:]]
                row[part] = statistics.fmean(sum(call.values()) for call in kept)
                row[part.replace('_ms', '_kernels')] = _by_kernel(kept)
            except Exception as error:
                # Whatever a timed stage raised (an out-of-memory, a TPU's call of no kernel the device time
                # reads, `NoKernels`), the arm's row keeps the stages it measured before and names the one
                # that failed, which fails the run once every row is written (`main`), its traceback on the
                # process's stderr: raised past the row, a measured forward went unwritten.
                traceback.print_exc()
                row.update({part: None, 'failed_stage': part, 'error': _failure(error)})
                row.update(_jax_peak(part.removesuffix('_ms')))
                break
            row.update(_jax_peak(part.removesuffix('_ms')))
    return rows


def _jax_peak(part: str) -> dict[str, float | None]:
    """The process's peak device memory so far and that peak's parts (`peak_memory.Peaks.row`), of the
    largest of its devices, as `part`'s fields in MB; None each that a device does not state."""
    row = peak_memory.local().row()
    return {f'{part}_{field}_mb': None if held is None else held / 2 ** 20
            for field, held in (('peak', row['peak_device_bytes']), ('peak_in_use', row['peak_in_use_bytes']),
                                ('peak_reserved', row['peak_reserved_bytes']))}


def _failure(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"


def torch_arm(name: str, shape: Shape, arm: str, warmup: int, repeats: int) -> dict:
    """fla's, FlashQLA's or mamba_ssm's kernels on `shape`, timed by CUDA events. fla's arm runs fla's own
    Triton kernels: fla dispatches its gated delta rule to FlashQLA where that is installed and the GPU
    takes it (`fla.ops.gated_delta_rule.backends.flash_qla`), which `FLA_DISABLE_BACKEND_DISPATCH` turns
    off before fla is imported. An arm whose kernels refuse this GPU records the refusal."""
    import os

    if arm == 'fla':
        os.environ['FLA_DISABLE_BACKEND_DISPATCH'] = '1'
    import torch

    given = {key: torch.tensor(value, device='cuda') for key, value in operands(shape).items()}
    bf16 = torch.bfloat16
    case = _torch_case(shape, arm, given, bf16, torch)
    if isinstance(case, str):
        return {'shape': name, 'arm': arm, 'length': shape.length, 'device': torch.cuda.get_device_name(),
                'fwd_ms': None, 'fwd_bwd_ms': None, 'refused': case}
    leaves, run, cotangents = case
    leaves = [leaf.requires_grad_() for leaf in leaves]

    def forward():
        with torch.no_grad():
            return run(*leaves)

    def backward():
        outputs = run(*leaves)
        torch.autograd.backward(list(outputs),
                                [c.to(o.dtype) for o, c in zip(outputs, cotangents, strict=True)])
        for leaf in leaves:
            leaf.grad = None

    row: dict[str, object] = {'shape': name, 'arm': arm, 'device': torch.cuda.get_device_name()}
    for part, fn in (('fwd_ms', forward), ('fwd_bwd_ms', backward)):
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            row[part], row[part.replace('_ms', '_kernels')] = _kernel_milliseconds(torch, fn, repeats)
        except torch.OutOfMemoryError as error:
            row[part], row['error'] = None, _failure(error)
            torch.cuda.empty_cache()
        row[part.replace('_ms', '_peak_mb')] = torch.cuda.max_memory_allocated() / 2 ** 20
    return row


def _torch_case(shape: Shape, arm: str, given: dict, bf16, torch) -> tuple | str:
    """`torch_arm`'s leaves, call and cotangents for `arm` on `shape`, or its kernels' refusal of this GPU;
    each arm's package imported by name, an optional one no environment but its own holds."""
    if arm == 'mamba_ssm':
        return (_mamba_selective_case if shape.kind == 'selective' else _mamba_ssm_case)(shape, given, bf16)
    if arm == 'flashqla':
        return _flashqla_case(shape, given, bf16, torch)
    cases = {'loglinear': _fla_loglinear_case, 'lightning': _fla_lightning_case, 'conv': _fla_conv_case}
    return cases.get(shape.kind, _fla_gated_case)(shape, given, bf16)


def _mamba_ssm_case(shape: Shape, given: dict, bf16) -> tuple:
    combined = importlib.import_module('mamba_ssm.ops.triton.ssd_combined').mamba_chunk_scan_combined
    leaves = [given['x'].to(bf16), given['dt'], given['A'], given['B'].to(bf16), given['C'].to(bf16),
              given['D']]

    def run(x, dt, A, B, C, D):
        return combined(x, dt, A, B, C, shape.chunk, D=D, return_final_states=True)

    return leaves, run, (given['dy'].to(bf16), given['dfinal'])


def _mamba_selective_case(shape: Shape, given: dict, bf16) -> tuple:
    """mamba_ssm's `selective_scan_fn` (its CUDA kernels) on a Mamba-1 shape, laid as it takes them before the
    timed call (`u` and `delta` `[B, D, S]`, `B` and `C` `[B, N, S]`), its step already through softplus: its
    output alone, whose gradient its backward takes (no final state's cotangent, `_selective_parts`)."""
    scan = importlib.import_module('mamba_ssm.ops.selective_scan_interface').selective_scan_fn

    def laid(name, dtype=None):
        value = given[name].transpose(1, 2).contiguous()
        return value if dtype is None else value.to(dtype)

    leaves = [laid('x', bf16), laid('dt', bf16), given['A'], laid('B', bf16), laid('C', bf16), given['D']]

    def run(x, dt, A, B, C, D):
        return (scan(x, dt, A, B, C, D),)

    return leaves, run, (laid('dy', bf16),)


def _flashqla_case(shape: Shape, given: dict, bf16, torch) -> tuple | str:
    major, minor = torch.cuda.get_device_capability()
    try:
        rule = importlib.import_module('flash_qla').chunk_gated_delta_rule
    except ValueError as error:  # FlashQLA refuses an architecture it has no kernels for at import
        return f"sm{major}{minor}: {error}"
    leaves = [given['q'].to(bf16), given['k'].to(bf16), given['v'].to(bf16), given['g'],
              given['beta'].to(bf16)]

    def run(q, k, v, g, beta):
        return rule(q=q, k=k, v=v, g=g, beta=beta, scale=shape.key_width ** -0.5, output_final_state=True)

    return leaves, run, (given['do'].to(bf16), given['dfinal'])


def _fla_loglinear_case(shape: Shape, given: dict, bf16) -> tuple:
    del shape
    attention = importlib.import_module('fla.ops.log_linear_attn').chunk_log_linear_attn
    # The level weights in the operands' dtype, as a bf16 model's layer hands them (its `L` parameter's,
    # log_linear_mamba2.py:105): fla-core 0.5.2's forward scales its scores by them after rounding to the
    # queries' dtype and dots them with the values (chunk.py:194-199), which an fp32 weight makes an fp32
    # operand beside bf16 values, refused by Triton.
    leaves = [given['q'].to(bf16), given['k'].to(bf16), given['v'].to(bf16), given['g'],
              given['scales'].to(bf16)]

    def run(q, k, v, g, scales):
        # fla-core 0.5.2's kernel takes one key group (its forward refuses any other, chunk.py:1117) and
        # no scale (unscaled), the queries and keys as its layer hands them (log_linear_mamba2.py:107).
        return (attention(q, k, v, g, scales)[0],)

    return leaves, run, (given['do'].to(bf16),)


def _fla_lightning_case(shape: Shape, given: dict, bf16) -> tuple:
    del shape
    attention = importlib.import_module('fla.ops.simple_gla').chunk_simple_gla
    leaves = [given['q'].to(bf16), given['k'].to(bf16), given['v'].to(bf16)]

    def run(q, k, v):
        return attention(q, k, v, g_gamma=given['slope'], scale=1.0, output_final_state=True)

    return leaves, run, (given['do'].to(bf16), given['dfinal'])


def _fla_conv_case(shape: Shape, given: dict, bf16) -> tuple:
    del shape
    convolution = importlib.import_module('fla.modules.convolution').causal_conv1d
    leaves = [given['x'].to(bf16), given['taps'].to(bf16)]

    def run(x, taps):
        return (convolution(x, taps, activation='silu')[0],)

    return leaves, run, (given['dy'].to(bf16),)


def _fla_gated_case(shape: Shape, given: dict, bf16) -> tuple:
    module, name = (('fla.ops.kda', 'chunk_kda') if shape.kind == 'kda'
                    else ('fla.ops.gated_delta_rule', 'chunk_gated_delta_rule'))
    rule = getattr(importlib.import_module(module), name)
    group = shape.value_heads // shape.key_heads
    leaves = [given['q'].to(bf16), given['k'].to(bf16), given['v'].to(bf16), given['g'],
              given['beta'].to(bf16)]

    def run(q, k, v, g, beta):
        # The layers' repeat, inside the timed call so its transpose sums each key head's gradients.
        q, k = (x.repeat_interleave(group, dim=2) for x in (q, k))
        return rule(q, k, v, g, beta, scale=shape.key_width ** -0.5, output_final_state=True)

    return leaves, run, (given['do'].to(bf16), given['dfinal'])


def _kernel_milliseconds(torch, fn, repeats: int) -> tuple[float, dict[str, float]]:
    """A call of `fn`'s mean device milliseconds over `repeats` synchronized calls under one capture, their
    CUDA kernels summed as torch's profiler reads them (CUPTI's, as the JAX arms' are), no host dispatch
    among them: a capture a call lost events; and each kernel's share of it (`_by_kernel`)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as profiled:
        for _ in range(repeats):
            fn()
            torch.cuda.synchronize()
    events = profiled.events()
    if events is None:
        raise RuntimeError("the profiler's capture held no events")
    totals: dict[str, float] = {}
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA:
            totals[event.name] = totals.get(event.name, 0.0) + event.device_time / 1e3
    return sum(totals.values()) / repeats, _by_kernel([totals], repeats)


def _named(call) -> dict[str, float]:
    """A JAX call's kernels (`DeviceTime.kernels`) by name, a name it launches more than once summed."""
    named: dict[str, float] = {}
    for kernel in call:
        named[kernel.name] = named.get(kernel.name, 0.0) + kernel.milliseconds
    return named


def _by_kernel(calls: list[dict[str, float]], count: int | None = None) -> dict[str, float]:
    """Each kernel's mean milliseconds a call, the slowest first: `calls` each a capture's kernels by name
    (a name a call launches more than once summed), over `count` calls (each capture one where None), so a
    launch's gap to its reference's reads off the row."""
    totals: dict[str, float] = {}
    for call in calls:
        for name, milliseconds in call.items():
            totals[name] = totals.get(name, 0.0) + milliseconds
    count = len(calls) if count is None else count
    return {name: total / count for name, total in sorted(totals.items(), key=lambda item: -item[1])}


def _forms(row: dict) -> str | None:
    """The forms a row's arm computed under: a JAX arm's (`--forms`; a receipt from before the flag, the fast
    ones), none for a Torch arm, whose kernels compute their own numbers whatever the run's forms."""
    return None if row['arm'] in TORCH_ARMS else row.get('forms', 'fast')


def markdown(rows: list[dict], sha: str) -> list[str]:
    """One row a shape and the forms its JAX arms computed under: each arm's forward and forward plus
    backward in ms and their MFU, the Torch arms' measured beside every forms' JAX arms, marked as theirs."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from dew.nn.kernels.generation import gpu_target

    lines = []
    measured = [row for row in rows if row['shape'] in SHAPES]
    runs = []
    for geometry in sorted({(row['shape'], row['length'], row['device']) for row in measured}):
        here = [row for row in measured if (row['shape'], row['length'], row['device']) == geometry]
        # A board each forms its JAX arms ran under; one of the Torch arms alone where none did.
        boards: list[str | None] = [*sorted({named for row in here if (named := _forms(row)) is not None})]
        runs += [(*geometry, forms, here) for forms in boards or [None]]
    for name, length, device, forms, here in runs:
        # The last measurement of each arm at this shape, length, device and forms, a Torch arm's at any.
        found = {row['arm']: row for row in here if _forms(row) in (forms, None)}
        shape = dataclasses.replace(SHAPES[name], length=length)
        peak = gpu_target(device).bf16_peak
        work = flops(shape)
        cells = []
        for arm in ARMS[shape.kind]:
            row = found.get(arm)
            if row is None or row.get('fwd_ms') is None:
                said = ('not run' if row is None else f"refuses: {row['refused']}" if 'refused' in row
                        else row.get('error', 'failed'))
                cells.append(f"{arm} {said}")
                continue
            parts, peaks = [], []
            for key, factor in (('fwd_ms', 1), ('fwd_bwd_ms', 3)):
                ms = row.get(key)
                mfu = '' if ms is None or not peak else f" ({100 * factor * work / (ms * 1e-3) / peak:.1f}%)"
                parts.append('n/a' if ms is None else f"{ms:.3f}{mfu}")
                mb = row.get(key.replace('_ms', '_peak_mb'))
                peaks.append('n/a' if mb is None else f"{mb:.0f}")
            torch = ' (Torch, its own numbers)' if arm in TORCH_ARMS else ''
            cells.append(f"{arm}{torch} {parts[0]} / {parts[1]} ({peaks[0]} / {peaks[1]} MB)")
        board = f"{forms} forms" if forms is not None else "Torch arms alone"
        lines.append(f"- **Recurrence scoreboard, {name}, {board}** ({shape.kind}, B={shape.batch} "
                     f"T={shape.length} Hk={shape.key_heads} Hv={shape.value_heads} K={shape.key_width} "
                     f"V={shape.value_width} C={shape.chunk}, bf16) · {device} · "
                     f"{datetime.date.today().isoformat()} · `{sha}` · "
                     f"fwd / fwd+bwd ms (MFU of {flops(shape) / 1e9:.1f} GFLOP fwd at the bf16 peak; peak "
                     f"memory MB): "
                     + '; '.join(cells))
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('jax', 'torch', 'row'))
    parser.add_argument('runs', nargs='?', help="row mode: the JSON lines the other modes wrote")
    parser.add_argument('--shape', default='all', help=f"one of {sorted(SHAPES)} or 'all'")
    parser.add_argument('--arm', choices=(*TORCH_ARMS, *JAX_ARMS),
                        help="torch mode's kernels; jax mode's one arm (else each in its own process)")
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--out', help='append JSON lines here as well as printing them')
    parser.add_argument('--sha', default='unknown')
    parser.add_argument('--length', type=int, help="every shape's tokens, for a smoke run of the tool")
    parser.add_argument('--forms', choices=('fast', 'accurate'), default='fast',
                        help="jax mode: the run's forms its arms compute under (`Numerics.forms`)")
    args = parser.parse_args(argv)
    if args.forms != 'fast' and args.mode != 'jax':
        parser.error("--forms sets the JAX arms' forms; the torch arms run their own kernels' numbers")
    if args.mode == 'row':
        rows = [json.loads(line) for line in Path(args.runs).read_text().splitlines() if line.strip()]
        print('\n'.join(markdown(rows, args.sha)))
        return
    try:
        runs = selected(args.mode, args.shape, args.arm)
    except Unselected as refused:
        parser.error(str(refused))
    failed = []
    pairs = [(name, arm) for name, arms in runs for arm in arms]
    if len(pairs) > 1:
        # Each (shape, arm) in its own process however another ended, an arm named or not: a process's peak
        # memory never falls (JAX's is a process's), so a pair after another would read the earlier one's
        # high water as its own. One ending without its row fails the run.
        for name, arm in pairs:
            command = [sys.executable, __file__, args.mode, '--shape', name, '--arm', arm, '--warmup',
                       str(args.warmup), '--repeats', str(args.repeats), '--sha', args.sha,
                       *(['--out', args.out] if args.out else []),
                       *(['--length', str(args.length)] if args.length is not None else []),
                       *(['--forms', args.forms] if args.mode == 'jax' else [])]
            ended = subprocess.run(command, check=False)
            if ended.returncode:
                failed.append(f"{name} {arm} (exit {ended.returncode})")
    else:
        (name, arm), = pairs
        shape = SHAPES[name] if args.length is None else dataclasses.replace(SHAPES[name], length=args.length)
        if args.mode == 'jax':
            import jax

            from dew.nn.kernels import generation
            from dew.nn.numerics import Numerics

            # The accurate forms declared around its arms' compiles and calls; the fast ones the default.
            with (generation.run_precision(Numerics(forms='accurate')) if args.forms == 'accurate'
                  else contextlib.nullcontext()):
                found = jax_arms(name, shape, args.warmup, args.repeats, arm)
            for row in found:
                row.update(device=jax.devices()[0].device_kind, forms=args.forms)
        else:
            found = [torch_arm(name, shape, arm, args.warmup, args.repeats)]
        for row in found:
            row.update(time=time.time(), length=shape.length)
            line = json.dumps(row)
            print(line, flush=True)
            if args.out:
                with open(args.out, 'a') as handle:
                    handle.write(line + '\n')
        # Every row written, an arm that failed (an `error`, not a refusal) fails the run: a receipt never
        # reads as a scoreboard of an arm that did not run.
        failed += [f"{name} {row['arm']}: {row['error'][:200]}" for row in found if 'error' in row]
    if failed:
        sys.exit("benchmark_recurrence: arms failed:\n" + "\n".join(failed))


if __name__ == '__main__':
    main()
