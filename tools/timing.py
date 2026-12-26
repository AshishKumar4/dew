"""The timing harness: a manifest of cases, timed in one window per GPU kind.

A case is a builder (an import path, `builder(cell, implementation)` returning `(call, draw)`: the callable
and a draw of its arguments by index, so every arm meets the same inputs in the same order), its cells (the
shapes and products it is built for), and its arms. An arm is {name, tree, env, setup, implementation}: `tree`
a commit whose checkout it runs in (None, the window's own), `env` the variables its process starts with,
`setup` a module its process imports first (a patch, a registration), `implementation` what the builder is
given. Arms of one tree and env share a process; each process keeps a compilation cache of its own, so a
revision's compiles are its own.

The window builds every case's every arm first (each compile, and a first call whose output's digest is kept,
so arms are compared bitwise), then times them in interleaved rounds: every round passes every case, its arms
in an order reversed from the round before (ABBA), each arm timed `repeats` calls. The first rounds are its
warm-up (`WARMUP`): timed and kept as every round is, marked, and left out of the verdict, so a round that
still holds an arm's first work (autotuning, allocation, clocks rising) decides nothing. Each round also times
the case's reference arm against itself (`<reference>~aa`, its own build in its own place in the order), so a
row carries the window's own noise. Time is the device's (dew.telemetry.benchmark.device_time: CUPTI, each
kernel and their sum, an eviction's own left out where the case evicts), with each call's wall clock beside
it; a case whose question is host-bound latency asks for the wall clock alone (`"clock": "wall"`). Profiles
(Nsight Compute) run after every round, each arm's in a process of its own, never in a timed one.

Run by a node's session, a window builds beside the node's other jobs, packed as any job is, and holds its
GPUs alone only for what it measures: each case's rounds run inside a window the harness asks the session
for (`dew.telemetry.benchmark.exclusive_window`), and a case's profiles inside one of their own.

    python tools/timing.py run MANIFEST.json --out DIR    # DIR/timing.jsonl's rows, DIR/profiles' reports
    python tools/timing.py jobs --ref SHA KIND=MANIFEST.json ... > JOBS.json   # a window a GPU kind
    python tools/timing.py worker                         # one process's arms, JSON lines on stdin and stdout

A row: case, cell, arm, tree, jax, implementation, round (a warm-up's below 0), warmup, repeat, order (its
place in the window's run order),
device_ms (the sum), kernels ([name, ms], launch order), wall_ms, digest, evicted, cache ("cold": each
process's compilation cache is new to its window), gpu (name, uuid, driver, clocks as the round began)."""
import argparse
import contextlib
import functools
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TextIO

import xla_flags
from reference_source import loaded

TOOLS = Path(__file__).resolve().parent
INSTRUMENT = TOOLS.parent / "src/dew/telemetry/benchmark.py"
"""The window's own device timer, which every arm's process loads by its path (`instrument`), never its
tree's: one instrument for every arm, whatever the arm's commit holds."""
ROUNDS = 6
"""A case's rounds unless it names its own: an arm's verdict is its rounds' ratios judged against the A/A's
at `LEVEL` (`dew.telemetry.benchmark.judged`), and six rounds are the fewest whose ratios reach an interval
at 0.95 (five reach 0.9375 at most); the rounds, not the calls within one, are a window's independent
pairs."""
WARMUP = 1
"""A case's warm-up rounds unless it names its own, before its `ROUNDS` (the harness's proof,
2026-11-06, A100: the A/A's round ratios ran 0.797-1.002, a first round holding an arm's cold work)."""
NCU_SECTIONS = ("SpeedOfLight", "MemoryWorkloadAnalysis", "SchedulerStats", "WarpStateStats", "LaunchStats",
                "Occupancy")
"""The Nsight Compute sections a profile reads unless its case names its own."""


def digest(output) -> str:
    """The sha256 of an output's leaves' bytes, in order: two arms' outputs agree bitwise where it does."""
    import jax
    import numpy as np

    hashed = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(output):
        hashed.update(np.asarray(leaf).tobytes())
    return hashed.hexdigest()


def built(case: dict, cell: dict, arm: dict) -> tuple:
    """`case`'s builder's (call, draw) for `cell` and `arm`'s implementation. A builder is `file.py:function`,
    a file the window holds (`main` makes its path absolute), loaded by its path so every arm builds alike,
    its imports of Dew from the arm's tree; or `module:function`, imported where the worker runs (the arm's
    tree)."""
    source, _, function = case["builder"].partition(":")
    if source.endswith(".py"):
        module = loaded(f"_timing_builder_{Path(source).stem}", source)
    else:
        module = importlib.import_module(source)
    return getattr(module, function)(cell, arm.get("implementation"))


@functools.cache
def instrument():
    """Load the window's timer and share its process-wide CUPTI owner with the arm's own imports.

    An older arm may have no timing coordinator. Load it from the instrument's tree before arm setup,
    once under its package name, so setup cannot create a second owner.
    """
    path = Path(os.environ.get("DEW_TIMING_INSTRUMENT", INSTRUMENT))
    owner = "dew.telemetry._cupti"
    if owner not in sys.modules:
        loaded(owner, path.with_name("_cupti.py"))
    return loaded("_timing_instrument", path)


def worker(clock: str) -> int:
    """One process's arms: `build` (an arm compiled and called once: its digest), `time` (`repeats` calls,
    their device and wall times), `once` (one call, for a profiler wrapping this process), `quit`. Each
    request a JSON line on stdin, each answer one on stdout."""
    import jax

    timing = instrument() if clock == "device" else None
    for module in filter(None, os.environ.get("DEW_TIMING_SETUP", "").split(",")):
        importlib.import_module(module)
    held: dict[str, tuple] = {}
    with contextlib.ExitStack() as stack:
        timer = None
        if timing is not None:
            timer = stack.enter_context(timing.device_time())
        out = sys.stdout
        for line in sys.stdin:
            request = json.loads(line)
            if request["op"] == "quit":
                break
            if request["op"] == "build":
                call, draw = built(request["case"], request["cell"], request["arm"])
                held[request["key"]] = (call, draw)
                answer = {"digest": digest(jax.block_until_ready(call(*draw(0)))), "jax": jax.__version__,
                          "tree": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                 text=True).stdout.strip()}
            elif request["op"] == "time":
                call, draw = held[request["key"]]
                answer = {"calls": [timed(timer, call, draw((request["index"] + repeat) % request["draws"]),
                                          request["evict"]) for repeat in range(request["repeats"])]}
            elif request["op"] == "once":
                # A profiler started off (`--profile-from-start off`) sees the second call alone: the first's
                # compile and its autotuning launches are never profiled.
                import ctypes

                call, draw = built(request["case"], request["cell"], request["arm"])
                jax.block_until_ready(call(*draw(0)))
                cuda = ctypes.CDLL("libcuda.so.1")
                cuda.cuProfilerStart()
                jax.block_until_ready(call(*draw(0)))
                cuda.cuProfilerStop()
                answer = {}
            elif request["op"] == "release":
                held.pop(request["key"], None)
                import gc

                gc.collect()
                answer = {}
            else:
                raise ValueError(f"no request {request['op']!r}")
            out.write(json.dumps(answer) + "\n")
            out.flush()
    return 0


def timed(timer, call, args: tuple, evict: bool) -> dict:
    """One call's device time (each kernel, and their sum) where `timer` reads it, and a second call's wall
    clock: the device read runs its call once untimed first (`DeviceTime`), so the two are separate calls."""
    import jax

    kernels = [] if timer is None else [[kernel.name, kernel.milliseconds]
                                        for kernel in timer.kernels(call, *args, evicted=evict)]
    start = time.perf_counter()
    jax.block_until_ready(call(*args))
    wall = (time.perf_counter() - start) * 1e3
    return {"device_ms": sum(ms for _, ms in kernels) if kernels else None, "kernels": kernels,
            "wall_ms": wall}


def worker_env(env: dict, clock: str, tree: Path) -> dict:
    """An arm's `env` as its worker on `clock` runs, in `tree`: a worker reading device time runs no command
    buffers, which CUPTI does not read whole (`benchmark.Ungraphed`), unless the arm's own env names them; the
    flag goes after the XLA flags the worker would inherit, whose last occurrence holds. A file of flags
    XLA_FLAGS names is read as the worker reads it, from its tree (`xla_flags.located`)."""
    if clock != "device":
        return env
    ungraphed = instrument().UNGRAPHED_FLAG
    # The flags the worker inherits, the arm's where it names any (an empty value its own), read once (a file
    # of them, `xla_flags.inline`): its check and its worker's env read the one state of that file.
    owned = "XLA_FLAGS" in env
    flags = xla_flags.inline(xla_flags.located(env["XLA_FLAGS"] if owned else os.environ.get("XLA_FLAGS", ""),
                                               tree))
    if not (owned and xla_flags.flag(flags, ungraphed[2:-1]) is not None):
        flags = xla_flags.appended(flags, ungraphed)
    return {**env, "XLA_FLAGS": flags}


class Process:
    """A worker (`worker`) in an arm's tree, its env and setup its own, and a compilation cache of its own."""

    def __init__(self, tree: Path, env: dict, setup: list[str], clock: str, cache: Path):
        cache.mkdir(parents=True, exist_ok=True)
        env = worker_env(env, clock, tree)
        # Several workers share one GPU: none preallocates it unless an arm's env says otherwise.
        variables = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", **env,
                     "DEW_TIMING_INSTRUMENT": str(INSTRUMENT), "JAX_COMPILATION_CACHE_DIR": str(cache),
                     "PYTHONPATH": os.pathsep.join([str(tree / "src"), str(tree), str(tree / "tools")]),
                     "DEW_TIMING_SETUP": ",".join(setup)}
        self.child = subprocess.Popen([sys.executable, str(TOOLS / "timing.py"), "worker", "--clock", clock],
                                      cwd=tree, env=variables, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True)
        assert self.child.stdin is not None and self.child.stdout is not None  # Both piped above.
        self.requests, self.answers = self.child.stdin, self.child.stdout

    def ask(self, request: dict) -> dict:
        self.requests.write(json.dumps(request) + "\n")
        self.requests.flush()
        line = self.answers.readline()
        if not line:
            raise RuntimeError(f"the worker for {request.get('key', request['op'])} ended with "
                               f"{self.child.wait()}")
        return json.loads(line)

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self.requests.write(json.dumps({"op": "quit"}) + "\n")
            self.requests.close()
        self.child.wait()


def fetchable(manifest: dict, repo: Path) -> None:
    """Every arm's tree a commit the window can check out: held here and on a remote branch (pushed, so a
    node's clone fetches it), or fetched from origin now; else refused before the window starts, naming the
    arm."""
    for case in manifest["cases"]:
        for arm in case["arms"]:
            tree = arm.get("tree")
            if tree is None:
                continue

            def git(*arguments: str) -> subprocess.CompletedProcess:
                return subprocess.run(["git", "-C", str(repo), *arguments], capture_output=True, text=True,
                                      check=False)

            held = git("cat-file", "-e", f"{tree}^{{commit}}").returncode == 0
            if held and git("branch", "-r", "--contains", tree).stdout.strip():
                continue
            if not held and git("fetch", "-q", "origin", tree).returncode == 0:
                continue
            why = "held here but on no remote branch: push it" if held else "not fetchable from origin"
            raise SystemExit(f"timing: case {case['name']} arm {arm['name']}: tree {tree} is {why}, so no "
                             "node can check it out")


def checkout(tree: str | None, out: Path, repo: Path) -> Path:
    """The checkout an arm of `tree` runs in: the window's own, or a worktree of that commit under `out`."""
    if tree is None:
        return repo
    where = out / "trees" / tree[:12]
    if not where.exists():
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(where), tree],
                       check=True)
    return where


def arms_of(case: dict) -> list[dict]:
    """A case's arms, and its reference's A/A arm (`<reference>~aa`: the reference built again, in its
    process)."""
    reference = case.get("reference", case["arms"][0]["name"])
    found = next(arm for arm in case["arms"] if arm["name"] == reference)
    return [*case["arms"], {**found, "name": f"{reference}~aa"}]


def gpu() -> dict:
    """The window's GPU as nvidia-smi reads it now, or {} where there is none (a CPU window)."""
    answer = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem",
                             "--format=csv,noheader"], capture_output=True, text=True, check=False) \
        if Path("/usr/bin/nvidia-smi").exists() else None
    if answer is None or answer.returncode != 0:
        return {}
    name, uuid, driver, sm, memory = [field.strip() for field in answer.stdout.splitlines()[0].split(",")]
    return {"name": name, "uuid": uuid, "driver": driver, "sm_clock": sm, "memory_clock": memory}


def rounded(case: dict, units: list[dict], rows: TextIO, order: int) -> int:
    """`case`'s built `units` timed in interleaved rounds, the warm-up's first: each call's row written to
    `rows`, numbered from `order`. The number the next call takes."""
    for round_ in range(-case.get("warmup", WARMUP), case.get("rounds", ROUNDS)):
        facts = gpu()
        for index, _ in enumerate(case["cells"]):
            mine = [unit for unit in units if unit["index"] == index]
            for unit in mine if round_ % 2 == 0 else mine[::-1]:
                answer = unit["process"].ask({
                    "op": "time", "key": unit["key"], "repeats": case.get("repeats", 5),
                    "evict": case.get("evict", False), "draws": case.get("draws", 1),
                    "index": round_ * case.get("repeats", 5)})
                for repeat, called in enumerate(answer["calls"]):
                    rows.write(json.dumps({
                        "case": case["name"], "cell": unit["cell"], "arm": unit["arm"]["name"],
                        "tree": unit["built"]["tree"], "jax": unit["built"]["jax"],
                        "implementation": unit["arm"].get("implementation"), "round": round_,
                        "warmup": round_ < 0, "repeat": repeat, "order": order, **called,
                        "digest": unit["built"]["digest"], "evicted": case.get("evict", False),
                        "cache": "cold", "gpu": facts}) + "\n")
                order += 1
    return order


def run(manifest: dict, out: Path, repo: Path) -> int:
    """Every case of `manifest` built, timed in interleaved rounds and profiled: its rows in
    out/timing.jsonl."""
    clock = manifest.get("clock", "device")
    out.mkdir(parents=True, exist_ok=True)
    processes: dict[str, Process] = {}

    def process(arm: dict, clock_of: str) -> Process:
        group = json.dumps([arm.get("tree"), arm.get("env", {}), arm.get("setup"), clock_of], sort_keys=True)
        if group not in processes:
            name = hashlib.sha256(group.encode()).hexdigest()[:12]
            processes[group] = Process(checkout(arm.get("tree"), out, repo), arm.get("env", {}),
                                       [arm["setup"]] if arm.get("setup") else [], clock_of,
                                       out / "caches" / name)
        return processes[group]

    order = 0
    try:
        with open(out / "timing.jsonl", "w") as rows:
            # A case at a time: its arms built, timed and released, so a window holds one case's arms at once.
            for case in manifest["cases"]:
                units = []
                for index, cell in enumerate(case["cells"]):
                    for arm in arms_of(case):
                        key = f"{case['name']}/{index}/{arm['name']}"
                        worker_of = process(arm, case.get("clock", clock))
                        answer = worker_of.ask({"op": "build", "key": key, "case": case, "cell": cell,
                                                "arm": arm})
                        units.append({"key": key, "index": index, "cell": cell, "arm": arm,
                                      "process": worker_of, "built": answer})
                with instrument().exclusive_window():
                    order = rounded(case, units, rows, order)
                for unit in units:
                    unit["process"].ask({"op": "release", "key": unit["key"]})
    finally:
        for worker_of in processes.values():
            worker_of.close()
    # The window's verdict written before any profile runs: a failed profile fails the job, its rows and
    # summary kept (train 642's review: ncu's failure left every row and no summary).
    summarized(manifest, out)
    for case in manifest["cases"]:
        if "profile" in case:
            profiled(case, out, repo)
    return 0


def profiled(case: dict, out: Path, repo: Path) -> None:
    """Each of `case`'s cells and arms profiled by Nsight Compute (`profile`: its kernel regex, count,
    sections and source-level sampling), each in a process of its own, its report under out/profiles, all of
    them inside one window a node's session gives (`dew.telemetry.benchmark.exclusive_window`)."""
    profile = case["profile"]
    (out / "profiles").mkdir(exist_ok=True)
    trees = {arm["name"]: checkout(arm.get("tree"), out, repo) for arm in case["arms"]}
    with instrument().exclusive_window():
        for index, cell in enumerate(case["cells"]):
            for arm in case["arms"]:
                tree = trees[arm["name"]]
                sections = [word for section in profile.get("sections", NCU_SECTIONS)
                            for word in ("--section", section)]
                sampling = ["--section", "SourceCounters"] if profile.get("pcsamp") else []
                report = out / "profiles" / f"{case['name']}-{index}-{arm['name']}"
                request = json.dumps({"op": "once", "case": case, "cell": cell, "arm": arm})
                path = os.pathsep.join([str(tree / "src"), str(tree), str(tree / "tools")])
                variables = {**os.environ, **arm.get("env", {}), "PYTHONPATH": path,
                             "DEW_TIMING_SETUP": arm.get("setup") or ""}
                # Profiling off until the worker's `once` starts it around its second call, so no compile,
                # autotuning or warm-up launch is what ncu captures.
                subprocess.run(["ncu", "--profile-from-start", "off", "-k", f"regex:{profile['kernel']}",
                                "-c", str(profile.get("count", 1)),
                                *sections, *sampling, "-o", str(report), sys.executable,
                                str(TOOLS / "timing.py"), "worker", "--clock", "wall"],
                               input=request + "\n" + json.dumps({"op": "quit"}) + "\n", text=True,
                               cwd=tree, env=variables, check=True)


LEVEL = 0.95
"""The level a window judges an arm at (`dew.telemetry.benchmark.judged`), unless its case names its own."""


def summarized(manifest: dict, out: Path) -> None:
    """The window's verdict, out/summary.json and its table out/summary.md, from its rows, so every window
    decides alike. Per case, cell and arm: the median of its measure (device ms, or wall ms where the case's
    clock is the wall's); its paired ratio to the reference each round past the warm-up (the arm's round
    median over the reference's: a round's calls share its state, its clocks and its neighbours, so a
    round, not a call, is one pair), each round's in order, judged against the A/A arm's at the case's level
    by Dew's one judgment (`dew.telemetry.benchmark.judged`: the ratios' median and interval beside the
    A/A's, the window's noise band, `differs` where neither chance nor the band accounts for it); and whether
    its digest is the reference's. A window of too few rounds to reach an interval at its level says so in
    place of a verdict. Beside them, the window's run order (each
    `order`'s case, cell and arm) and each round's GPU."""
    import statistics

    benchmark = instrument()

    rows = [json.loads(line) for line in (out / "timing.jsonl").read_text().splitlines()]
    cases, lines = [], []
    for case in manifest["cases"]:
        measure = "wall_ms" if case.get("clock", manifest.get("clock", "device")) == "wall" else "device_ms"
        reference = case.get("reference", case["arms"][0]["name"])
        level = case.get("level", LEVEL)
        lines += [f"### {case['name']} ({measure}, reference {reference}, level {level})", "",
                  "| cell | arm | median | ratio median | ratio interval | ratio by round | differs "
                  "| digest |",
                  "|---|---|---|---|---|---|---|---|"]
        cells = []
        for index, cell in enumerate(case["cells"]):
            mine = [row for row in rows if row["case"] == case["name"] and row["cell"] == cell
                    and not row["warmup"]]

            def by_round(arm: str, mine: list[dict] = mine, measure: str = measure) -> dict[int, float]:
                """`arm`'s median call each round."""
                found: dict[int, list[float]] = {}
                for row in mine:
                    if row["arm"] == arm and row[measure] is not None:
                        found.setdefault(row["round"], []).append(row[measure])
                return {round_: statistics.median(values) for round_, values in found.items()}

            def paired(arm: str, base: dict[int, float]) -> list[float]:
                """`arm`'s round medians each over the reference's of its round, in round order."""
                rounds = by_round(arm)
                return [rounds[round_] / base[round_] for round_ in sorted(rounds) if round_ in base]

            base = by_round(reference)
            alone = paired(f"{reference}~aa", base)
            digest = next(row["digest"] for row in mine if row["arm"] == reference)
            band, why = None, None
            arms = []
            for arm in [found["name"] for found in arms_of(case)]:
                ratios = paired(arm, base)
                values = [row[measure] for row in mine if row["arm"] == arm and row[measure] is not None]
                judgment = None
                # The reference and its A/A are the band's own ends, never judged against it.
                if arm not in (reference, f"{reference}~aa") and ratios and alone:
                    try:
                        judgment = benchmark.judged(ratios, alone, level=level)
                    except ValueError as refused:
                        why = str(refused)
                    else:
                        band = judgment.alone
                same = next(row["digest"] for row in mine if row["arm"] == arm) == digest
                arms.append({"arm": arm, "median": statistics.median(values) if values else None,
                             "ratio_median": statistics.median(ratios) if ratios else None,
                             "ratio_interval": list(judgment.interval) if judgment else None,
                             "ratios": ratios, "differs": judgment.differs if judgment else None,
                             "digest_is_reference": same})
                interval = f"{judgment.interval[0]:.4f}-{judgment.interval[1]:.4f}" if judgment else "-"
                median = f"{arms[-1]['median']:.4f}" if values else "-"
                ratio = f"{arms[-1]['ratio_median']:.4f}" if ratios else "-"
                each = " ".join(f"{value:.4f}" for value in ratios) or "-"
                verdict = "-" if judgment is None else "yes" if judgment.differs else "no"
                lines.append(f"| {index}: {json.dumps(cell)} | {arm} | {median} | {ratio} | {interval} | "
                             f"{each} | {verdict} | {'same' if same else 'differs'} |")
            cells.append({"cell": cell, "noise_band": list(band) if band else None, "unjudged": why,
                          "arms": arms})
            if why:
                lines.append(f"| {index}: {json.dumps(cell)} | unjudged: {why} | | | | | | |")
        cases.append({"case": case["name"], "measure": measure, "reference": reference, "level": level,
                      "cells": cells})
        lines.append("")
    order = [{"order": row["order"], "case": row["case"], "cell": row["cell"], "arm": row["arm"]}
             for row in rows if row["repeat"] == 0]
    gpus = {f"{row['case']}/{row['round']}": row["gpu"] for row in rows if row["repeat"] == 0}
    (out / "summary.json").write_text(json.dumps({"cases": cases, "run_order": order, "gpu_by_round": gpus},
                                                 indent=1))
    (out / "summary.md").write_text("\n".join(lines))


WINDOW_MINUTES = 15
"""A window's minutes past its cases' own: its workers' start and its arms' builds."""
PROFILED_MINUTES = 2
"""A window's minutes for each cell and arm a case profiles (`profiled`): a process of its own, its compile
and Nsight Compute's replays (M-EM-38's on an A100, 79-85 s each; LF-HSNCU's and LF-GDN-NCU's on a GH200,
23-56 s)."""


def jobs(ref: str, manifests: dict[str, Path], name: str) -> dict:
    """One measurement window a GPU kind, as the GPU fleet takes them (its `node submit`): each a timing
    (`"kind"`), or a profile where any of its cases profiles, which a node runs with its GPU's performance
    counters open (the fleet's `"counters"` field; row 4557: a profiling window submitted as a
    timing ran Nsight Compute with them closed), packed beside the node's other jobs and alone on its GPU
    around its rounds, at `ref`, running this harness over that kind's manifest (beside the jobs' file,
    which stages it as $SESSION/extra/<its name>), its minutes a minute for each 60 timed calls and
    `PROFILED_MINUTES` for each profiled cell and arm past `WINDOW_MINUTES` (every pending
    measurement of a kind is batched into its window)."""
    windows = []
    for kind, path in manifests.items():
        manifest = json.loads(path.read_text())
        calls = sum(len(case["cells"]) * (len(case["arms"]) + 1)
                    * (case.get("warmup", WARMUP) + case.get("rounds", ROUNDS)) * case.get("repeats", 5)
                    for case in manifest["cases"])
        profiled = sum(len(case["cells"]) * len(case["arms"])
                       for case in manifest["cases"] if "profile" in case)
        windows.append({"name": f"{name}-{kind}", "ref": ref, "gpu": kind,
                        "kind": "profile" if profiled else "timing",
                        "minutes": WINDOW_MINUTES + math.ceil(calls / 60) + PROFILED_MINUTES * profiled,
                        "keep": [],
                        "run": f'python tools/timing.py run "$SESSION/extra/{path.name}" --out "$OUT"'})
    return {"jobs": windows}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run")
    running.add_argument("manifest", type=Path)
    running.add_argument("--out", type=Path, required=True)
    batching = commands.add_parser("jobs")
    batching.add_argument("--ref", required=True)
    batching.add_argument("--name", default="WINDOW")
    batching.add_argument("manifests", nargs="+", help="KIND=MANIFEST.json, one a GPU kind")
    serving = commands.add_parser("worker")
    serving.add_argument("--clock", choices=("device", "wall"), default="device")
    arguments = parser.parse_args(argv)
    if arguments.command == "worker":
        return worker(arguments.clock)
    if arguments.command == "jobs":
        found = {kind: Path(path)
                 for kind, _, path in (entry.partition("=") for entry in arguments.manifests)}
        print(json.dumps(jobs(arguments.ref, found, arguments.name), indent=1))
        return 0
    repo = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                               check=True).stdout.strip())
    manifest = json.loads(arguments.manifest.read_text())
    for case in manifest["cases"]:
        source, _, function = case["builder"].partition(":")
        if source.endswith(".py"):
            case["builder"] = f"{(repo / source).resolve()}:{function}"
    fetchable(manifest, repo)
    return run(manifest, arguments.out.resolve(), repo)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
