"""Matched warm greedy workload for Dew's Server and vLLM.

Every backend receives the same seeded token ids, prompt/output lengths and
maximum number of outstanding requests. EOS is ignored. Output throughput
counts generated tokens over the wall time from submission to completion;
TTFT is submission to the first observed token and ITL is first-to-last time
over the remaining tokens. Client queue time is separate. Dew and vllm-engine
are called in-process; vllm includes its HTTP/streaming transport.

`--rate` adds open-loop runs (Dew and vllm-engine): `--requests` (default
six times the slots) arriving as a Poisson process at each rate, seeded per
slot count, so a request waits in the server's queue rather than the
client's. TTFT is then from the request's arrival, and the token gaps are
per token: each decoding row's time between consecutive tokens.

`--prompt-spread` serves prompts of unlike lengths about `--prompt`, as users
send them: at one length no backend pads any.

Start vLLM in its own environment with bf16, --generation-config vllm and
--gpu-memory-utilization 0.90. sglang-engine runs SGLang's engine in-process,
in its own environment, the same way (bf16, 0.90 of the GPU, no prefix cache).
Pass the same snapshot and --vocab-limit to all runs. Warmup uses disjoint
prompts and the full measured output length.

`--mesh` places Dew's weights on a mesh of those MeshSpec fields before the
server is built, as `dew.pipeline(mesh=...)` does, to time sharded decode;
the record names the mesh, the devices the weights span and the mesh axes
that split them (a weight below the layout's `min_shard` stays whole). For
vllm-engine it sets the engine's parallelism over as many GPUs
(`vllm_parallelism`), so the two run at one shape.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import dataclasses
import hashlib
import io
import json
import os
import platform
import pstats
import sys
import time
from pathlib import Path
from typing import TypedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peak_memory


LONGEST = 8
"""The longest prompt of a `--prompt-spread` run, in `--prompt`s, and the longest answer of an
`--output-spread` one, in `--output`s: what a server's rows hold."""


def longest_prompt(args: argparse.Namespace) -> int:
    """The tokens of the longest prompt a run may serve."""
    return args.prompt * (LONGEST if args.prompt_spread else 1)


def longest_request(args: argparse.Namespace) -> int:
    """The tokens of the longest prompt and answer a run may serve."""
    return longest_prompt(args) + args.output * (LONGEST if args.output_spread else 1)


def prompts_for(slots: int, count: int, args: argparse.Namespace, *, warm: bool = False) -> list[np.ndarray]:
    """`count` prompts of `args.prompt` tokens each, or of unlike lengths about that median
    (`args.prompt_spread`, the standard deviation of their logarithms), alike for every backend."""
    random = np.random.default_rng((2000 if warm else 1000) + slots)
    if not args.prompt_spread:
        return list(random.integers(100, args.vocab_limit, (count, args.prompt), dtype=np.int32))
    lengths = args.prompt * np.exp(random.normal(0, args.prompt_spread, count))
    return [random.integers(100, args.vocab_limit, length, dtype=np.int32)
            for length in lengths.clip(1, longest_prompt(args)).astype(int)]


def budgets_for(slots: int, count: int, args: argparse.Namespace, *, warm: bool = False) -> list[int]:
    """The tokens each of `count` requests draws: `args.output`, or unlike counts about that median
    (`args.output_spread`), alike for every backend, so requests finish and the next ones' prompts come at
    times of their own."""
    if not args.output_spread:
        return [args.output] * count
    drawn = np.random.default_rng((5000 if warm else 4000) + slots).normal(0, args.output_spread, count)
    return (args.output * np.exp(drawn)).clip(1, args.output * LONGEST).astype(int).tolist()


def fingerprint(prompts: list[np.ndarray]) -> str:
    """What names a run's `prompts`: runs of one name served the same."""
    return hashlib.sha256(b"".join(prompt.tobytes() for prompt in prompts)).hexdigest()


def percentiles(values) -> dict[str, float]:
    array = np.asarray(values, float)
    return {"mean": float(array.mean()), "p50": float(np.percentile(array, 50)),
            "p90": float(np.percentile(array, 90)), "p99": float(np.percentile(array, 99))}


def metrics(rows: list[dict[str, float]], wall: float, prompts: list[np.ndarray]) -> dict[str, object]:
    generated = sum(row["tokens"] for row in rows)
    return {"requests": len(rows), "wall_seconds": wall, "output_tokens": generated,
            "output_tokens_per_second": generated / wall,
            "total_tokens_per_second": (generated + sum(map(len, prompts))) / wall,
            **{f"{name}_seconds": percentiles([row[name] for row in rows])
               for name in ("ttft", "itl", "latency", "client_queue")}}


def arrivals_for(slots: int, count: int, rate: float) -> np.ndarray:
    """Seconds from the start at which each of `count` requests arrives, Poisson at `rate` a second."""
    return np.cumsum(np.random.default_rng(3000 + slots).exponential(1 / rate, count))


def open_metrics(rate: float, ttft, gaps, wall: float, tokens: int) -> dict[str, object]:
    return {"rate": rate, "requests": len(ttft), "wall_seconds": wall, "output_tokens": tokens,
            "output_tokens_per_second": tokens / wall, "ttft_seconds": percentiles(ttft),
            "token_gap_seconds": percentiles(gaps)}


def dew_open(server, prompts: list[np.ndarray], budgets: list[int], rate: float):
    """Open-loop Dew: requests submitted as they arrive, a step whenever any is live. Each token
    is stamped when the host reads it (`Ticket.add_tokens_callback`), as the engine side stamps
    each token it streams, so the tokens one step publishes together share a time."""
    arrivals = arrivals_for(server.slots, len(prompts), rate)
    tickets, due = [], []
    stamps: list[list[float]] = []  # each request's token times
    live: list[int] = []
    began = time.perf_counter()
    while len(tickets) < len(prompts) or live:
        now = time.perf_counter() - began
        while len(tickets) < len(prompts) and arrivals[len(tickets)] <= now:
            due.append(began + arrivals[len(tickets)])
            live.append(len(tickets))
            read: list[float] = []
            ticket = server.submit(prompts[len(tickets)], budgets[len(tickets)], key=len(tickets))
            ticket.add_tokens_callback(lambda ticket, read=read: read.extend(
                [time.perf_counter()] * (len(ticket.tokens) - len(read))))
            tickets.append(ticket)
            stamps.append(read)
        if not live:
            time.sleep(max(0.0, arrivals[len(tickets)] - (time.perf_counter() - began)))
            continue
        server.step()
        live = [number for number in live if not tickets[number].done()]
    wall = time.perf_counter() - began
    server.run()
    assert [len(read) for read in stamps] == budgets, [len(read) for read in stamps]
    ttft = [ticket.first - arrival for ticket, arrival in zip(tickets, due, strict=True)]
    gaps = np.concatenate([np.diff(read) for read in stamps])
    return open_metrics(rate, ttft, gaps, wall, sum(budgets))


def dew_run(server, prompts: list[np.ndarray], budgets: list[int]):
    began = time.perf_counter()
    tickets, sent, active = [], [], []
    index, steps = 0, server.steps
    while index < len(prompts) or active:
        while index < len(prompts) and len(active) < server.slots:
            sent.append(time.perf_counter())
            # An integer seed, as a client sends one: the server makes the key.
            ticket = server.submit(prompts[index], budgets[index], key=index)
            tickets.append(ticket)
            active.append(ticket)
            index += 1
        server.step()
        active = [ticket for ticket in active if not ticket.done()]
    wall = time.perf_counter() - began
    server.run()
    results = [ticket.result().host() for ticket in tickets]
    rows = []
    for ticket, start, result, budget in zip(tickets, sent, results, budgets, strict=True):
        count = int(result.lengths[0])
        assert count == budget, (count, budget)
        rows.append({"tokens": count, "ttft": ticket.first - start,
                     "itl": (ticket.finished - ticket.first) / max(count - 1, 1),
                     "latency": ticket.finished - start, "client_queue": start - began})
    return metrics(rows, wall, prompts) | {"steps": server.steps - steps}, results


def profile_decode(server, prompts: list[np.ndarray], output: int, steps: int, directory: Path):
    """Untraced Python costs and a warmed decode-only Dew/XProf capture. The host's wall over the steps and
    its profile are where a step's Python cost shows: one that built its program's dispatch key over the
    weights and cache again each step (`dew.inference.serving_kernel.dispatched` runs an executable it
    asked for once a size of admission) costs about 1 ms a step here (train 329's review)."""
    import jax
    from trace_window import DECODE_CATEGORIES, decode_category, kernel_totals

    import dew
    from dew.telemetry.trace import device_events, window_split

    if -(-len(prompts) // server.admission) + 2 + 2 * steps * server.decode_steps >= output:
        raise ValueError("--output must cover admission, warmup and both decode profiles")
    tickets = [server.submit(prompt, output, key=index) for index, prompt in enumerate(prompts)]
    while server.queued or any(row.prefilled < len(row.prompt) for row in server._rows.values()):
        server.step()
    for _ in range(2):
        server.step()
    server._settle()
    profile = cProfile.Profile()
    began = time.perf_counter()
    profile.enable()
    for _ in range(steps):
        server.step()
    server._settle()
    profile.disable()
    host_wall = time.perf_counter() - began
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("tottime").print_stats(30)
    with dew.Profiler(directory) as capture:
        for _ in range(steps):
            with capture.region("serve.decode"):
                server.step()
        server._settle()
    jax.block_until_ready(server.cache)
    server.run()
    assert all(ticket.done() for ticket in tickets)
    devices = {}
    # The capture just made, which the profiler names (`Profiler.captures`).
    (captured,) = capture.captures
    for plane, events in device_events(captured)[0].items():
        if not plane.startswith("/device:GPU") or not events:
            continue
        kernels = [(event.name, event.start_ns, event.start_ns + event.duration_ns) for event in events]
        durations, counts = kernel_totals(kernels)
        classes = (dict.fromkeys(DECODE_CATEGORIES, 0) | {"other": 0}
                   | kernel_totals(kernels, decode_category)[0])
        split = window_split(kernels)
        busy, window = split["busy"], split["window"]
        devices[plane] = {"window_ms": window / 1e6, "busy_ms": busy / 1e6,
                          "busy_fraction": busy / window, "kernel_count": sum(counts.values()),
                          "kernel_ms": {kind: duration / 1e6 for kind, duration in classes.items()},
                          "top": [{"name": name, "ms": duration / 1e6, "count": counts[name]}
                                  for name, duration in sorted(durations.items(),
                                                               key=lambda item: -item[1])[:30]]}
    return {"directory": str(directory), "steps": steps,
            "host_wall_seconds": host_wall, "host_profile": stream.getvalue(), "devices": devices}


def dew_points(args):
    import jax

    import dew
    from dew.inference.serving import Server
    from dew.inference.serving_caches import DenseKV, PagedKV
    from dew.inference.tasks import TextGeneration
    from dew.interop.loop_release import decoder_of
    from dew.interop.source_options import SourceOptions
    from dew.sampling import Sampling
    from dew.telemetry.compiles import Compiles
    from dew.training import MeshSpec

    began = time.perf_counter()
    mesh = None if args.mesh is None else MeshSpec(**args.mesh)
    options = SourceOptions(text_only=args.text_only, unrounded_inputs=args.weights_alone)
    task = dew.pipeline(args.model, mesh=mesh, dtype="bfloat16", param_dtype="bfloat16", options=options)
    if not isinstance(task, TextGeneration):
        raise ValueError(f"{args.model} loads a {type(task).__name__}, not a text generation it serves")
    task = dataclasses.replace(task, sampling=Sampling(temperature=0, eos_token_ids=None))
    if args.vocab_limit > task.model.vocab_size:
        raise ValueError("--vocab-limit exceeds the model vocabulary")
    capacity = longest_request(args)
    load_seconds = time.perf_counter() - began
    print(f"loaded in {load_seconds:.2f}s", flush=True)
    # Where the weights sit: the devices they span, and the mesh axes that split some weight.
    shardings = [leaf.sharding for leaf in jax.tree.leaves(task.variables)]
    split = {axis for sharding in shardings for entry in sharding.spec
             for axis in (entry if isinstance(entry, tuple) else (entry,)) if axis is not None}
    hardware = {"devices": [device.device_kind for device in jax.devices()], "jax": jax.__version__,
                "load_seconds": load_seconds, "model_class": type(task.model).__name__,
                "expert_inputs": getattr(decoder_of(task.model), "expert_inputs", None),
                "weights": {"split_over": sorted(split), "devices": len(
                    {device for sharding in shardings for device in sharding.device_set})}}
    # No prefix reuse, as the engines run without it (vLLM's enable_prefix_caching=False): the timed
    # repeats replay the warm pass's prompts, which a paged cache's default prefix reuse would serve.
    cache = PagedKV(page_size=args.page_size, prefix_cache=False) if args.kv == "paged" else DenseKV()
    points = []
    for slots in args.slots:
        count = args.requests or max(64, 2 * slots)
        prompts = prompts_for(slots, count, args)
        budgets = budgets_for(slots, count, args)
        warm = prompts_for(slots, slots, args, warm=True)
        began = time.perf_counter()
        server = Server.from_task(task, slots=slots, capacity=capacity, admission=args.admission or None,
                                  decode_steps=args.decode_steps, cache=cache)
        print(f"slots {slots}: built in {time.perf_counter() - began:.2f}s", flush=True)
        # Every admission its devices have room for, and every decoding step, compiled before it is timed.
        server.prepare(sorted({len(prompt) for prompt in prompts}))
        dew_run(server, warm, budgets_for(slots, slots, args, warm=True))
        print(f"slots {slots}: warm in {time.perf_counter() - began:.2f}s", flush=True)
        # The server's step programs, whichever it runs (`dew.inference.serving_kernel._stepped`).
        compiles = Compiles("_stepped").__enter__()
        repeats = []
        for repeat in range(args.repeats):
            measured, generations = dew_run(server, prompts, budgets)
            repeats.append(measured)
            if args.generations and repeat == 0:
                destination = args.out.with_name(f"{args.out.stem}-slots{slots}.npz")
                np.savez(destination,
                         tokens=np.concatenate([row.tokens[:, -args.output:] for row in generations]),
                         raw=np.concatenate([row.raw_log_probs for row in generations]),
                         behavior=np.concatenate([row.behavior_log_probs for row in generations]))
        point = {"slots": slots, "admission": server.admission, "repeats": repeats,
                 "prompt_sha256": fingerprint(prompts),
                 "measured_recompiles": compiles.count}
        compiles.__exit__()
        if args.in_process_peak:
            point.update(peak_memory.Peaks().row())
            point.update({f"process_{field}": held for field, held in peak_memory.local().row().items()})
        if args.rate:
            opened = prompts_for(slots, args.requests or 6 * slots, args)
            given = budgets_for(slots, len(opened), args)
            point["open_loop"] = [dew_open(server, opened, given, rate) for rate in args.rate]
        if args.profile:
            point["profile"] = profile_decode(server, prompts[:slots], args.output, args.profile_steps,
                                              args.out.with_name(f"{args.out.stem}-slots{slots}-profile"))
        points.append(point)
        print(json.dumps(point), flush=True)
    return hardware, points


async def async_sweep(args, request, streamed=None):
    points = []
    for slots in args.slots:
        count = args.requests or max(64, 2 * slots)
        prompts = prompts_for(slots, count, args)
        budgets = budgets_for(slots, count, args)
        warm = prompts_for(slots, slots, args, warm=True)
        gate = asyncio.Semaphore(slots)
        await asyncio.gather(*(request(row, budget, gate, time.perf_counter()) for row, budget in zip(
            warm, budgets_for(slots, slots, args, warm=True), strict=True)))
        repeats = []
        for _ in range(args.repeats):
            began = time.perf_counter()
            rows = await asyncio.gather(*(request(row, budget, gate, began)
                                          for row, budget in zip(prompts, budgets, strict=True)))
            repeats.append(metrics(rows, time.perf_counter() - began, prompts))
        point = {"slots": slots, "repeats": repeats,
                 "prompt_sha256": fingerprint(prompts)}
        if args.rate:
            opened = prompts_for(slots, args.requests or 6 * slots, args)
            given = budgets_for(slots, len(opened), args)
            point["open_loop"] = [await async_open(slots, opened, given, rate, streamed)
                                  for rate in args.rate]
        points.append(point)
        print(json.dumps(point), flush=True)
    return points


async def async_open(slots, prompts, budgets, rate, streamed):
    """Open-loop requests to an engine whose own scheduler queues them."""
    arrivals = arrivals_for(slots, len(prompts), rate)
    began = time.perf_counter()

    async def arrive(index):
        await asyncio.sleep(max(0.0, began + float(arrivals[index]) - time.perf_counter()))
        stamps = await streamed(prompts[index], budgets[index])
        assert len(stamps) == budgets[index], (len(stamps), budgets[index])
        return stamps[0] - (began + arrivals[index]), np.diff(stamps)

    results = await asyncio.gather(*(arrive(index) for index in range(len(prompts))))
    wall = time.perf_counter() - began
    return open_metrics(rate, [ttft for ttft, _ in results], np.concatenate([gaps for _, gaps in results]),
                        wall, sum(budgets))


async def vllm_points(args):
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.url, api_key="none", timeout=600, max_retries=0)

    async def request(prompt, output, gate, queued):
        async with gate:
            sent = time.perf_counter()
            stream = await client.completions.create(
                model=args.model, prompt=prompt.tolist(), max_tokens=output, temperature=0, top_p=1,
                stream=True, stream_options={"include_usage": True},
                extra_body={"ignore_eos": True, "top_k": -1, "min_p": 0, "repetition_penalty": 1})
            first = last = None
            tokens = 0
            async for chunk in stream:
                if chunk.choices:
                    last = time.perf_counter()
                    first = last if first is None else first
                if chunk.usage is not None:
                    tokens = chunk.usage.completion_tokens
            assert first is not None and last is not None and tokens == output, (tokens, output)
            return {"tokens": tokens, "ttft": first - sent, "itl": (last - first) / max(tokens - 1, 1),
                    "latency": last - sent, "client_queue": sent - queued}

    try:
        points = await async_sweep(args, request)
    finally:
        await client.close()
    return {"label": args.hardware}, points


def closed_loop(streamed):
    """A closed-loop request over `streamed(prompt, output)`, the time each of a request's tokens reached
    the client: the in-process engines' one set of clocks."""
    async def request(prompt, output, gate, queued):
        async with gate:
            sent = time.perf_counter()
            stamps = await streamed(prompt, output)
            assert len(stamps) == output, (len(stamps), output)
            return {"tokens": output, "ttft": stamps[0] - sent,
                    "itl": (stamps[-1] - stamps[0]) / max(output - 1, 1),
                    "latency": stamps[-1] - sent, "client_queue": sent - queued}
    return request


class VllmParallelism(TypedDict, total=False):
    """vLLM's engine arguments for its parallelism (`vllm_parallelism`)."""

    tensor_parallel_size: int
    enable_expert_parallel: bool


def vllm_parallelism(mesh: dict[str, int] | None) -> VllmParallelism:
    """vLLM's engine flags for a `--mesh` of 'tensor' and 'expert' sizes: tensor parallelism over
    their product, its experts split over those ranks where 'expert' is above 1
    (`enable_expert_parallel`), vLLM's one engine's way to spread an MoE's experts over GPUs."""
    if not mesh:
        return {}
    if set(mesh) - {"tensor", "expert"}:
        raise ValueError(f"vllm-engine runs a mesh of 'tensor' and 'expert' sizes, not {sorted(mesh)}")
    expert = mesh.get("expert", 1)
    return {"tensor_parallel_size": mesh.get("tensor", 1) * expert, "enable_expert_parallel": expert > 1}


async def stamped(stream, produced) -> list[float]:
    """The time each of a request's tokens reached the client, from an in-process engine's stream of its
    growing output, `produced(chunk)` the tokens each chunk holds so far."""
    stamps: list[float] = []
    async for chunk in stream:
        stamps.extend([time.perf_counter()] * (produced(chunk) - len(stamps)))
    return stamps


async def engine_sweep(args, streamed, engine):
    """An in-process engine's points over its requests (`streamed`), the engine shut down after."""
    try:
        points = await async_sweep(args, closed_loop(streamed), streamed)
    finally:
        engine.shutdown()
    return {"label": args.hardware}, points


def engine_of(backend: str):
    """`backend`'s points over its engine, each in-process engine's in a module of its own
    (`serving_vllm_engine`, `serving_sglang_engine`), whose interpreter alone has its engine."""
    if backend == "vllm":
        return vllm_points
    if backend == "vllm-engine":
        from serving_vllm_engine import engine_points
        return engine_points
    from serving_sglang_engine import sglang_points
    return sglang_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("dew", "vllm", "vllm-engine", "sglang-engine"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--hardware", default="")
    parser.add_argument("--slots", default="32,64,128")
    parser.add_argument("--requests", type=int, default=0)
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--prompt-spread", type=float, default=0.0,
                        help="serve prompts of unlike lengths, log-normal about --prompt with this standard "
                             "deviation (chat traffic's is about 1.2)")
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--output-spread", type=float, default=0.0,
                        help="draw unlike counts of tokens, log-normal about --output with this standard "
                             "deviation, so requests finish one by one")
    parser.add_argument("--vocab-limit", type=int, default=150_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--admission", type=int, default=0)
    parser.add_argument("--decode-steps", type=int, default=None,
                        help="Dew: the decode iterations a device call runs (1)")
    parser.add_argument("--kv", choices=("dense", "paged"), default=None,
                        help="Dew: the server's cache (dense)")
    parser.add_argument("--page-size", type=int, default=None,
                        help="Dew: a paged cache's slots a page (--kv paged; 16)")
    parser.add_argument("--mesh", type=json.loads, default=None,
                        help='Dew: the weights placed on a mesh of these MeshSpec fields ({"tensor": 2}); '
                             "vllm-engine: its tensor and expert parallelism")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=20)
    parser.add_argument("--generations", action="store_true")
    parser.add_argument("--rate", default="", help="open-loop Poisson arrival rates, requests a second")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--peak-run", type=int,
                        help="Dew: run slot count N of --slots alone, for its measured peak "
                             "(tools/peak_memory.py), writing nothing")
    parser.add_argument("--weights-alone", action="store_true",
                        help="serve a quantized release on its quantized weights alone, its products' "
                             "inputs as they are, as vLLM runs its NVFP4 experts on an H100")
    parser.add_argument("--text-only", action="store_true",
                        help="Dew: load only the text backbone when benchmarking a multimodal checkpoint")
    parser.add_argument("--in-process-peak", action="store_true",
                        help="Dew: read each device's peak in-process instead of spawning a separate "
                             "peak subprocess per --slots entry")
    args = parser.parse_args()
    args.slots = [int(value) for value in args.slots.split(",")]
    args.rate = [float(value) for value in args.rate.split(",") if value]
    if args.rate and args.backend == "vllm":
        parser.error("--rate runs Dew and the in-process engines")
    # Dew's server's own settings, which every other backend's engine runs its own of.
    stated = [flag for flag, value in (("--decode-steps", args.decode_steps), ("--kv", args.kv),
                                       ("--page-size", args.page_size),
                                       ("--peak-run", args.peak_run),
                                       ("--text-only", args.text_only or None),
                                       ("--in-process-peak", args.in_process_peak or None))
              if value is not None]
    if stated and args.backend != "dew":
        parser.error(f"{', '.join(stated)} apply only to Dew; {args.backend} does not accept them")
    args.decode_steps = 1 if args.decode_steps is None else args.decode_steps
    args.kv = "dense" if args.kv is None else args.kv
    args.page_size = 16 if args.page_size is None else args.page_size
    if args.mesh is not None and args.backend not in ("dew", "vllm-engine"):
        parser.error("--mesh places Dew's weights, or sets vllm-engine's parallelism; a vLLM server "
                     "takes its own flags")
    if args.backend == "vllm-engine":
        try:
            vllm_parallelism(args.mesh)
        except ValueError as error:
            parser.error(str(error))
    if (min(args.slots) < 1 or min(args.prompt, args.output, args.repeats, args.profile_steps) < 1
            or min(args.requests, args.prompt_spread, args.output_spread) < 0 or args.vocab_limit <= 100):
        parser.error("counts must be positive; --requests=0 chooses the default")
    if args.output_spread and (args.generations or args.profile):
        parser.error("--generations and --profile take requests of one --output")
    if args.peak_run is not None:
        # The timed repeats' work alone: no generations written, no open-loop rates, no profile.
        dew_points(argparse.Namespace(**{**vars(args), "slots": [args.slots[args.peak_run]],
                                         "generations": False, "rate": [], "profile": False}))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Dew's: each slot count's measured peak, in a process of its own, before this one opens a backend; none
    # where its devices keep no high-water (`peak_memory.keeps_high_water`), each slot count's two peak runs
    # measuring only None.
    peaks = ([peak_memory.measured([os.path.abspath(__file__), *sys.argv[1:], "--peak-run", str(index)])
              for index in range(len(args.slots))]
             if args.backend == "dew" and not args.in_process_peak and peak_memory.keeps_high_water()
             else None)
    hardware, points = (dew_points(args) if args.backend == "dew"
                        else asyncio.run(engine_of(args.backend)(args)))
    if args.backend == "dew" and not args.in_process_peak:
        for point, peak in zip(points, peaks or [peak_memory.Peaks()] * len(points), strict=True):
            point.update(peak.row())
    # Each setting recorded where its backend applies it: Dew's server's steps, cache and pages, which every
    # other engine runs its own of, and the mesh, which places Dew's weights or sets vllm-engine's
    # parallelism (`vllm_parallelism`).
    served = ({"decode_steps": args.decode_steps, "kv": args.kv,
               "text_only": bool(args.text_only),
               "peak_mode": "in_process" if args.in_process_peak else "isolated",
               **({"page_size": args.page_size} if args.kv == "paged" else {})}
              if args.backend == "dew" else {})
    served |= {"mesh": args.mesh} if args.backend in ("dew", "vllm-engine") else {}
    record = {"backend": args.backend, "model": args.model, "hardware": hardware,
              "prompt": args.prompt, "prompt_spread": args.prompt_spread, "output": args.output,
              "output_spread": args.output_spread, "vocab_limit": args.vocab_limit,
              "sampling": {"temperature": 0, "ignore_eos": True}, "warm_output": args.output,
              "transport": "HTTP streaming" if args.backend == "vllm" else "in-process",
              **served, "host": platform.processor(), "sweep": points}
    args.out.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
