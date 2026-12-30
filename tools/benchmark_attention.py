#!/usr/bin/env python3
"""Time Rime against one supported attention reference on the same inputs.

The vendor arm asks the production selector about the available FlashAttention
and cuDNN kernels. The output identifies which one ran. Explicit implementations
remain available for diagnostics. Use --reference-error for an fp32 accuracy check.

Usage:
    python tools/benchmark_attention.py --sequence-lengths 4096 --head-dims 128
    python tools/benchmark_attention.py --implementations rime flash --kv-groups 4
"""

import contextlib
import dataclasses
import itertools
import json
import os
import statistics
import sys
from dataclasses import dataclass
from typing import Optional, get_args

import jax
import jax.numpy as jnp
import numpy as np
import tokamax
import tyro

from dew.nn.attention import AttentionImpl, attention_case
from dew.nn.attention_kernels import ATTENTION, TRITON_NARROWEST
from dew.nn.flops import attention_flops
from dew.nn.kernels import generation
from dew.nn.kernels.options import program
from dew.nn.kernels.selection import KernelRefused, Unlowerable
from dew.nn.kernels.targets import capability
from dew.nn.visibility import window_sides
from dew.telemetry.benchmark import _program_of, largest_difference, samples

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peak_memory

UPSTREAM = ("jax_cudnn", "tokamax_triton")
IMPLEMENTATIONS = (*(k.name for k in ATTENTION.kernels if k.name in get_args(AttentionImpl)),
                   "vendor", *UPSTREAM)
TOKEN_HEAD_BUDGET = 2 ** 19


@dataclass(frozen=True)
class BenchmarkConfig:
    """Which shapes to time, and how."""

    sequence_lengths: tuple[int, ...] = (256, 1024, 4096)
    head_dims: tuple[int, ...] = (64, 128)
    implementations: tuple[str, ...] = ("rime", "vendor")
    causal: tuple[bool, ...] = (False, True)
    kv_groups: int = 1
    """Query heads per key/value head; 1 is multi-head attention."""
    batch_size: Optional[int] = None
    """Rows per call; by default each sequence length's own, which keeps tokens*heads fixed."""
    heads: Optional[int] = None
    """Query heads; by default what the tokens*heads budget leaves at the batch and length."""
    sliding_window: Optional[int] = None
    """A causal window runs `local_attention`, as a model's sliding layers do."""
    sinks: bool = False
    """One learned logit a query head in each row's denominator (gpt-oss, MiMo-V2), drawn at random."""
    value_dim: Optional[int] = None
    """The value heads' width where it is narrower than the query's (MiMo-V2's 128 under 192)."""
    softcap: Optional[float] = None
    """Gemma 2's tanh logit cap. The reference, xla and tpu paths and tokamax_triton take it."""
    blocks: int | None = None
    """Blocks of this many tokens, every other run of that length one, whose tokens a causal call's queries
    read whole (`block_groups`: a prompt's blocks, a unified model's media). The template reads them as its
    spans, cuDNN as the dense bias their mask is, and xla and the reference path as that mask."""
    options: int | None = None
    """A parallel decision row of this many options (`dew.decision.model.key_runs`): a prefix of a quarter of
    the sequence, the options sharing half of it, the suffix the rest, each option's token reading the
    prefix, its own option and the suffix, a shared token every fragment, as key runs. The template reads
    them as its spans, and xla and the reference path as the mask they mean; a window counts places that
    restart at each option."""
    forward_only: bool = False
    """Skip the gradient timings; the fwd row is the cheaper question."""
    reference_error: bool = False
    """Also run the reference path in fp32 on the same inputs and record each
    kernel's largest output and gradient difference from it. The fp32 logits
    are materialized, so this fits only where the reference row does."""
    triton_device_kind: Optional[str] = None
    """A device kind from JAX's Pallas-Triton table to compile the triton
    rows for, when the local card is missing from that table. JAX 0.11.1
    lists the RTX 4090 but not the RTX 4080; both are compute capability
    8.9. Applied through jax.sharding.use_abstract_mesh."""
    warmup: int = 3
    steps: int = 20
    json_out: Optional[str] = None
    peak_run: Optional[int] = None
    """Run row N of the sweep alone, for its measured peak (tools/peak_memory.py), writing nothing."""


def decision_runs(batch: int, seq: int, options: int):
    """A parallel decision row's key runs `[batch, seq, options + 2, 2]` and places `[batch, seq]`
    (`BenchmarkConfig.options`): its slots laid out as `dew.decision.layout` lays them, one document."""
    from dew.decision.layout import _parallel
    from dew.decision.model import key_runs

    prefix, width = seq // 4, seq // 2 // options
    spans = [(prefix + k * width, prefix + (k + 1) * width) for k in range(options)]
    places, slots = _parallel(spans, seq)
    slots = jnp.broadcast_to(jnp.asarray(slots, jnp.int32), (batch, seq))
    runs = key_runs(slots, jnp.ones((batch, seq), jnp.int32), options)
    return runs, jnp.broadcast_to(jnp.asarray(places, jnp.int32), (batch, seq))


def attention_fn(implementation: str, config: BenchmarkConfig, causal: bool, sinks=None, dtype=None,
                 block_groups=None, runs=None):
    from dew.nn.attention import attention_implementation, one_head_width, scaled_dot_product_attention
    from dew.nn.local_attention import local_attention
    window, softcap = config.sliding_window, config.softcap
    local = None if window is None else window_sides(causal, window)
    if implementation in UPSTREAM:
        for feature, operand in (("sinks", sinks), ("block groups", block_groups), ("key runs", runs)):
            if operand is not None:
                raise NotImplementedError(f"{implementation} takes no {feature}")
        if implementation == "jax_cudnn":
            if softcap is not None:
                raise NotImplementedError("jax_cudnn takes no softcap")
            if local is not None and local[1]:
                raise NotImplementedError("jax_cudnn takes only a left window")

        def upstream(q, k, v):
            # Dew's one head width at the query's own scale, as its cuDNN call runs (`one_head_width`).
            q, k, padded, scale = one_head_width(q, k, v)
            if implementation == "jax_cudnn":
                y = jax.nn.dot_product_attention(q, k, padded, scale=scale, is_causal=causal,
                                                 local_window_size=local, implementation="cudnn")
            else:
                y = tokamax.dot_product_attention(q, k, padded, scale=scale, is_causal=causal,
                                                  local_window_size=local, logits_soft_cap=softcap,
                                                  implementation="triton")
            return y[..., :v.shape[-1]]

        return upstream
    if causal and window is not None and block_groups is None and runs is None:
        return lambda q, k, v: local_attention(
            q, k, v, window=window, implementation=attention_implementation(implementation),
            sinks=sinks, softcap=softcap, dtype=dtype)
    key_runs, places = (None, None) if runs is None else runs
    return lambda q, k, v: scaled_dot_product_attention(
        q, k, v, implementation=attention_implementation(implementation),
        causal=causal, sliding_window=window, sinks=sinks, softcap=softcap, dtype=dtype,
        block_groups=block_groups, key_runs=key_runs, places=places)


def lowering_target(implementation: str, config: BenchmarkConfig, head_dim: int, value_dim: int):
    """Select a trace device for one supported row before allocating its inputs: Dew's arms take the
    production selector's route for any query and value widths, an upstream one runs at their one head width
    (`one_head_width`)."""
    if implementation == "tokamax_triton" and max(head_dim, value_dim) < TRITON_NARROWEST:
        raise NotImplementedError(f"tokamax_triton requires at least {TRITON_NARROWEST} query columns")
    if implementation not in ("triton", "tokamax_triton"):
        return contextlib.nullcontext()
    if not generation.cuda_at_least(8, 0):
        raise NotImplementedError(f"{implementation} needs CUDA compute capability 8.0 or later")
    if config.triton_device_kind is None:
        return contextlib.nullcontext()
    target = generation.gpu_target().replace(device_kind=config.triton_device_kind)
    return jax.sharding.use_abstract_mesh(generation.gpu_mesh(jax.sharding.get_abstract_mesh(), target))


def _vendor_order(facts, config):
    device = capability(generation.device_generation())
    # The RTX PRO 6000 prefill grid favors FlashAttention-2 at d64 and d256 and cuDNN at d128.
    # Training has its own FlashAttention-2 comparison.
    g4 = ("g4" in generation.gpu_target().aliases and (facts.rows, facts.queries) in ((1, 4096), (2, 8192))
          and (facts.heads, facts.kv_heads) == (32, 8) and facts.head_dim == facts.value_dim
          and facts.head_dim in (64, 128, 256) and config.sliding_window is None
          and not (config.forward_only and facts.head_dim == 128))
    flash_first = g4 or (device is not None and device[0] in (8, 9))
    return ("flash", "cudnn") if flash_first else ("cudnn", "flash")


def _vendor(query, key, value, config, causal, sinks, groups, runs):
    """Filter the measured order by the installed kernels' actual support."""
    facts = attention_case(query, key, value=value, causal=causal, sliding_window=config.sliding_window,
                           sinks=sinks, softcap=config.softcap, block_groups=groups, planned=False,
                           key_runs=None if runs is None else runs[0], named="vendor")
    reasons = []
    for name in _vendor_order(facts, config):
        refusal = ATTENTION.kernel(name).refused(facts, forced=True)
        if refusal is None:
            return name, reasons
        reasons.append(f"{name}: {refusal}")
    raise NotImplementedError("; ".join(reasons))


def _selected(implementation, kernel, *operands):
    """Bind the executable while observing the route, then run and time that very invocation."""
    with generation.routes() as routes:
        _, call = _program_of(program(kernel), operands)
    for route in routes:
        if (route.choice in (generation.Choice.ATTENTION, generation.Choice.DECODE)
                and route.kernel != implementation):
            raise NotImplementedError(f"{implementation} handed off to {route.kernel}: {route.refusal}")
    return call, jax.block_until_ready(call())


def _prepare(case: dict, config: BenchmarkConfig) -> tuple[dict, dict]:
    """Compile one implementation and retain its calls for interleaved timing."""
    seq, head_dim = case['sequence_length'], case['head_dim']
    heads = config.heads or max(1, TOKEN_HEAD_BUDGET // (seq * case['batch_size']))
    if heads % config.kv_groups:
        raise ValueError(f"{heads} query heads at S={seq} do not split into "
                         f"kv_groups={config.kv_groups}")
    batch = case['batch_size']
    causal, implementation = case["causal"], case["implementation"]
    value_dim = head_dim if config.value_dim is None else config.value_dim
    row = {**case, "heads": heads, "kv_heads": heads // config.kv_groups,
           "device": jax.devices()[0].device_kind, "generation": generation.device_generation(),
           "value_dim": value_dim, "dtype": str(jnp.dtype(jnp.bfloat16)),
           "peak_flops_per_second": generation.gpu_target().bf16_peak}
    if config.blocks is None and config.options is None:
        row["model_flops"] = attention_flops(np.full(batch, seq), heads, head_dim, value_dim,
                                            causal=causal, window=config.sliding_window)
    try:
        target = lowering_target(implementation, config, head_dim, value_dim)
    except NotImplementedError as error:
        return {**row, "served": False, "reason": str(error)}, {}
    keys = jax.random.split(jax.random.PRNGKey(0), 5)
    q = jax.random.normal(keys[0], (batch, seq, heads, head_dim), jnp.bfloat16)
    k = jax.random.normal(keys[1], (batch, seq, heads // config.kv_groups, head_dim), jnp.bfloat16)
    v = jax.random.normal(keys[2], (batch, seq, heads // config.kv_groups, value_dim), jnp.bfloat16)
    cotangent = jax.random.normal(keys[3], (*q.shape[:-1], value_dim), jnp.float32)
    sinks = jax.random.normal(keys[4], (heads,), jnp.float32) if config.sinks else None
    block_groups = None
    if config.blocks is not None:
        run = jnp.arange(seq) // config.blocks
        block_groups = jnp.broadcast_to(jnp.where(run % 2 == 1, run, -1).astype(jnp.int32), (batch, seq))
    runs = None if config.options is None else decision_runs(batch, seq, config.options)
    calls = {}
    errors = (ImportError, NotImplementedError, KernelRefused, Unlowerable)
    with target:
        try:
            if implementation == "vendor":
                row["implementation"], row["unavailable"] = _vendor(
                    q, k, v, config, causal, sinks, block_groups, runs)
            kernel = attention_fn(row["implementation"], config, causal, sinks, block_groups=block_groups,
                                  runs=runs)
            if row["implementation"] == "jax_cudnn":
                facts = attention_case(q, k, value=v, causal=causal, sliding_window=config.sliding_window,
                                       planned=False, named="cudnn")
                reason = ATTENTION.kernel("cudnn").refused(facts, forced=True)
                if reason is not None:
                    raise NotImplementedError(str(reason))
            forward, out = _selected(row["implementation"], kernel, q, k, v)
        except errors as error:
            return {**row, "served": False, "reason": f"{type(error).__name__}: {error}"}, calls
        row["served"] = True
        calls["forward"] = forward

        def loss(q, k, v, cotangent):
            return jnp.sum(kernel(q, k, v).astype(jnp.float32) * cotangent)

        grads = None
        if not config.forward_only:
            try:
                train, grads = _selected(row["implementation"], jax.grad(loss, argnums=(0, 1, 2)),
                                         q, k, v, cotangent)
            except errors as error:
                row["backward_reason"] = f"{type(error).__name__}: {error}"
            else:
                calls["forward_backward"] = train

    if config.reference_error:
        # The reference einsum in fp32 on the same bf16 values, the number
        # every kernel row is measured against.
        reference = attention_fn('reference', config, causal, sinks, dtype=jnp.float32,
                                 block_groups=block_groups, runs=runs)
        expected = jax.jit(reference)(q, k, v)
        row['forward_error'] = largest_difference(out, expected)
        if grads is not None:
            expected_grads = jax.jit(jax.grad(
                lambda q, k, v: jnp.sum(reference(q, k, v) * cotangent), argnums=(0, 1, 2)))(q, k, v)
            row['gradient_error'] = largest_difference(grads, expected_grads)
            row['gradient_scale'] = float(max(jnp.max(jnp.abs(g)) for g in expected_grads))
    return row, calls


def measure(group: list[dict], config: BenchmarkConfig) -> list[dict]:
    """Interleave warmed calls, retaining each sample and the paired Rime/reference ratio."""
    prepared = [_prepare(case, config) for case in group]
    rng = np.random.default_rng()
    for phase, multiple in (("forward", 1), ("forward_backward", 3)):
        live = [(row, calls[phase]) for row, calls in prepared if phase in calls]
        key = f"{phase}_samples_ms"
        for row, call in live:
            samples(call, warmup=config.warmup, repeats=0)
            row[key] = []
        for _ in range(config.steps):
            for index in rng.permutation(len(live)):
                row, call = live[index]
                seconds, = samples(call, warmup=0, repeats=1)
                row[key].append(seconds * 1e3)
        for row, _ in live:
            ms = statistics.median(row[key])
            row[f"{phase}_ms"] = ms
            if "model_flops" in row:
                rate = multiple * row["model_flops"] / (ms * 1e-3)
                row[f"{phase}_tflops"] = rate / 1e12
                if row["peak_flops_per_second"]:
                    row[f"{phase}_peak_fraction"] = rate / row["peak_flops_per_second"]
        vendors = [row for row, _ in live if row["implementation"] in ("flash", "cudnn", "jax_cudnn")]
        if len(vendors) == 1:
            reference, = vendors
            for row, _ in live:
                if row["implementation"] == "rime":
                    ratios = [a / b for a, b in zip(row[key], reference[key], strict=True)]
                    row[f"{phase}_ratio"] = statistics.median(ratios)
                    row[f"{phase}_reference"] = reference["implementation"]
    return [row for row, _ in prepared]


def cases(config: BenchmarkConfig) -> list[dict]:
    unknown = sorted(set(config.implementations) - set(IMPLEMENTATIONS))
    if unknown:
        raise ValueError(f"Unknown implementations {unknown}; "
                         f"valid: {list(IMPLEMENTATIONS)}")
    # B=2 at 4096 doubles the budget of the S=256 row; smaller batch at longer
    # sequence is what keeps activation memory flat across the sweep.
    batch_for = {256: 16, 1024: 4, 4096: 2}
    rows = []
    for seq in config.sequence_lengths:
        for head_dim in config.head_dims:
            for causal in config.causal:
                for implementation in config.implementations:
                    rows.append({
                        'implementation': implementation,
                        'sequence_length': seq,
                        'head_dim': head_dim,
                        'causal': causal,
                        'batch_size': config.batch_size or batch_for.get(seq, 2),
                    })
    return rows


def format_table(rows: list[dict]) -> str:
    """One block per (sequence, head_dim, causal): implementations as rows."""
    keys = sorted({(r['sequence_length'], r['head_dim'], r['causal']) for r in rows})
    lines = [f"{'implementation':<11}{'fwd ms':>9}{'fwd+bwd ms':>11}{'fwd err':>10}{'grad err':>10}   notes"]
    for seq, head_dim, causal in keys:
        block = [r for r in rows
                 if (r['sequence_length'], r['head_dim'], r['causal']) == (seq, head_dim, causal)]
        lines.append("")
        lines.append(f"S={seq} D={head_dim} causal={causal}, B={block[0]['batch_size']} "
                     f"H={block[0]['heads']}/{block[0]['kv_heads']}")
        for row in sorted(block, key=lambda r: IMPLEMENTATIONS.index(r['implementation'])):
            if not row.get('served'):
                lines.append(f"{row['implementation']:<11}{'-':>9}{'-':>11}{'-':>10}{'-':>10}   "
                             f"unsupported: {row['reason'][:60]}")
                continue
            bwd = row.get('forward_backward_ms')
            cells = (f"{row['forward_ms']:.3f}",
                     f"{bwd:.3f}" if bwd is not None else "-",
                     f"{row['forward_error']:.4f}" if 'forward_error' in row else "-",
                     f"{row['gradient_error']:.4f}" if 'gradient_error' in row else "-")
            note = f"   backward: {row['backward_reason'][:60]}" if 'backward_reason' in row else ""
            for phase in ("forward", "forward_backward"):
                if f"{phase}_peak_fraction" in row:
                    note += f"   {phase} {row[f'{phase}_peak_fraction']:.1%} peak"
                if f"{phase}_ratio" in row:
                    note += f"   {phase}/{row[f'{phase}_reference']} {row[f'{phase}_ratio']:.3f}x"
            lines.append(f"{row['implementation']:<11}{cells[0]:>9}{cells[1]:>11}"
                         f"{cells[2]:>10}{cells[3]:>10}{note}")
    return "\n".join(lines)


def main(config: BenchmarkConfig) -> list[dict]:
    if config.peak_run is not None:
        # The row's own work alone: its accuracy reference materializes the logits a fused kernel avoids.
        _prepare(cases(config)[config.peak_run], dataclasses.replace(config, reference_error=False))
        return []
    # Each row's measured peak, before this process opens a backend, which would hold the device each
    # row's peak process needs.
    peaks = [peak_memory.measured([os.path.abspath(__file__), *sys.argv[1:], "--peak-run", str(index)])
             for index in range(len(cases(config)))]
    print(f"Devices: {jax.device_count()} x {jax.devices()[0].device_kind}")
    rows = []
    for _, group in itertools.groupby(cases(config), key=lambda case: (
            case["sequence_length"], case["head_dim"], case["causal"])):
        for row in measure(list(group), config):
            peak = peaks[len(rows)]
            row.update((peak if row["served"] else peak_memory.Peaks()).row())
            rows.append(row)
            for reason in row.get("unavailable", ()):
                print(f"Unavailable vendor implementation: {reason}")
        if config.json_out:
            with open(config.json_out, "w") as handle:
                json.dump(rows, handle, indent=2)
    print(format_table(rows))
    return rows


if __name__ == "__main__":
    main(tyro.cli(BenchmarkConfig))
