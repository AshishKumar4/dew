#!/usr/bin/env python3
"""The performance gate: one fixed battery, two Dew trees, one machine.

    python tools/perf_gate.py run --base main=/content/main --head head=/content/head \\
        --model /content/hf/Qwen3-0.6B --flowers /content/flowers --out gate.json
    python tools/perf_gate.py report gate.json --table gate.md --verdicts verdicts.json
    python tools/perf_gate.py compile --base main=/content/main --head head=/content/head --kind h100 \\
        --out compile.json

`run` measures every row of `BATTERY` in three arms, the base, the head and the base again
(`<base>~aa`, its A/A), in `ROUNDS` rounds, each round's arms in an order drawn at random and kept
(`orders`), each row a process of its own in the tree's own locked environment
(tools/environments.py), so a change of a locked wheel is measured with the code. A row runs a tree's
own copy of its tool where the tree has one and the head's otherwise, with the tree's `src` first on the
path, so a tree from before a tool existed is measured by the newer tool, and a row a tree cannot run (a
tree older than its tool, or than the locks) is reported, not gated. `report` judges each row by Dew's
one judgment of a time against another (`dew.telemetry.benchmark.judged`): each round's head over its
base, against each round's A/A over its base, at `LEVEL`; a row regresses when that judgment differs
and its median ratio is worse by more than the row's floor, the change the gate acts on (`verdict`). It
writes the table, and each row's verdict for a runner (`--verdicts`), and exits 1 on a failed row.
`compile` judges each step's planning and compile, ahead of its run, for a GPU none of which is attached
(`dew.training.ahead.compile_ahead`), on any host, the same way.

The battery is the training step (a dense and an MoE decoder, a DiT, an
MM-DiT, FLUX.2 and Wan), the forward pass of three vision towers and the SD
VAE's decoder, LM serving at 32 and 128 slots, a full-depth Dory server's warm compile,
attention forward and backward, the image input pipeline, a checkpoint's save and restore, and the
Qwen3.5 training step against PyTorch's, a judged pairing of its own run once a gate.
docs/performance.md, "The performance gate", says how it runs before main
takes a commit.
"""

import argparse
import contextlib
import functools
import json
import math
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_cases import DIT_B, FINETUNE_1_7B, FINETUNE_4B, FORWARD, LM_DENSE, LM_HYBRID, LM_MOE
from environments import CACHE, Unlocked, environment, machine_lock
import xla_flags

FLOOR = 0.02
"""The least change of a row the gate acts on, as a fraction of the base's: a change the judgment finds
smaller than this is reported (`different, below floor`) and passes. Not a noise allowance: the A/A's
interval is the noise (`verdict`)."""
COMPILE_FLOOR = 0.25
"""The least growth of a compile the gate fails a head for: the materiality of the project's rule that
compile time is performance and a head that grows it materially gives the reason, a quarter."""
ROUNDS = 6
"""A run's rounds unless it names its own: the fewest whose ratios reach an interval at `LEVEL`
(`dew.telemetry.benchmark.judged`); five reach 0.9375 at most."""
LEVEL = 0.95
"""The level each row is judged at."""
ALONE = "~aa"
"""The A/A arm's suffix: the base measured again, in processes and a compile cache of its own."""
UNQUALIFIED = ("incomplete", "partial", "unjudged")
"""The states that judge nothing and fail the gate: the gate's own, never a head's."""


class ProbeFailed(RuntimeError):
    """A probe that ran in a tree and exited other than 0: its rows `failed:`, which a base's comparison owes
    (`verdict`'s "base failed"), where a row a tree cannot run (`not run:`, one older than its lock) has none
    to owe."""

# FLUX.2 and Wan 2.1 1.3B at their head width over a few of their blocks: the
# rotary, the joint attention and the modulated feed-forwards of the hot path.
FLUX2 = {"num_layers": 2, "num_single_layers": 4, "heads": 12, "head_dim": 128,
         "joint_attention_dim": 3 * 768, "axes_dims_rope": [32, 32, 32, 32]}
WAN = {"num_attention_heads": 12, "attention_head_dim": 128, "text_dim": 768, "ffn_dim": 8960,
       "num_layers": 4}
STEP_CASES = {
    "step lm-dense 4x1024": {"architecture": "causal_transformer", "config": LM_DENSE, "dtype": "bfloat16",
                             "batch_size": 4, "seq_len": 1024},
    "step lm-moe 4x1024": {"architecture": "causal_transformer", "config": LM_MOE, "dtype": "bfloat16",
                           "batch_size": 4, "seq_len": 1024},
    "step lm-hybrid 4x1024": {"architecture": "causal_transformer", "config": LM_HYBRID, "dtype": "bfloat16",
                              "batch_size": 4, "seq_len": 1024},
    "step simple-dit-b 32x64px": {"architecture": "simple_dit", "config": DIT_B, "dtype": "bfloat16",
                                  "batch_size": 32, "image_size": 64},
    "step simple-mmdit-b 32x64px": {"architecture": "simple_mmdit", "config": DIT_B, "dtype": "bfloat16",
                                    "batch_size": 32, "image_size": 64},
    "step flux2 4x32px": {"architecture": "flux2_transformer", "config": FLUX2, "dtype": "bfloat16",
                          "batch_size": 4, "image_size": 32, "channels": 128},
    "step wan 2x5x32px": {"architecture": "wan_transformer", "config": WAN, "dtype": "bfloat16",
                          "batch_size": 2, "image_size": 32, "channels": 16, "frames": 5},
    "step finetune-4b 1x2048": {"architecture": "causal_transformer", "config": FINETUNE_4B,
                                "dtype": "bfloat16", "batch_size": 1, "seq_len": 2048, "optimizer": "adamw"},
    "step finetune-1.7b 1x2048": {"architecture": "causal_transformer", "config": FINETUNE_1_7B,
                                  "dtype": "bfloat16", "batch_size": 1, "seq_len": 2048,
                                  "optimizer": "adamw"},
}
SLOTS = (32, 128)
"""The serving rows' slot counts."""
ATTENTION = ("rime", "flash", "cudnn")
"""One attention comparison. Only Dew's own route is gated across revisions."""

# A checkpoint of lm-dense's whole training state, saved and then restored onto its shardings, and the
# measured peak of a save and restore in a process of their own (tools/peak_memory.py), taken before this
# one opens a backend.
CHECKPOINT = """
import importlib.util, json, os, sys, tempfile, time
if sys.argv[2:] != ["--peak-run"]:
    # The gate's own helper, by its path (the script's second argument), whatever tools/ the tree holds;
    # the workload's modules still come from the tree's, as its peak runs' do.
    spec = importlib.util.spec_from_file_location("peak_memory", sys.argv[2])
    peak_memory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(peak_memory)
    peaks = peak_memory.measured([os.path.abspath(__file__), sys.argv[1], "--peak-run"])
import jax
from benchmark_cases import Case
from benchmark_models import build_trainer
from dew.checkpoints import Checkpoints
case = Case(**json.loads(sys.argv[1]))
trainer = build_trainer(case)
state, shardings, _ = trainer.place()
state = jax.block_until_ready(state)
template = jax.tree.map(lambda leaf, where: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where),
                        state, shardings)
saves, restores = [], []
# A train state is checkpointed under its own step, which a restore checks.
step = int(state.step)
for _ in range(3):
    with tempfile.TemporaryDirectory() as directory:
        checkpoints = Checkpoints(directory)
        started = time.perf_counter()
        checkpoints.save(step, state, None)
        checkpoints.wait()
        saves.append(time.perf_counter() - started)
        started = time.perf_counter()
        jax.block_until_ready(checkpoints.restore(template, step)[0])
        restores.append(time.perf_counter() - started)
if sys.argv[2:] != ["--peak-run"]:
    print(json.dumps({"save_ms": 1e3 * sorted(saves)[1], "restore_ms": 1e3 * sorted(restores)[1],
                      **peaks.row()}))
"""


HIGHER_IS_BETTER = ("items/s", "% mfu")
"""The units a larger value of is the better (`Row.unit`)."""


@dataclass(frozen=True)
class Row:
    name: str
    unit: str
    """'ms', 's' or 'GiB' (a measured peak), lower is better, or 'items/s' or '% mfu' (model FLOPs
    utilization), higher is better."""
    tool: str
    """The tools/ file the row runs, or '' for a script of this file's."""
    gated: bool = True
    """Whether a regression of this row fails the gate, or is only shown."""
    hardware: tuple[str, ...] | None = None
    """The device kinds that measure this row, each a substring of one (`hardware_status`); an absent
    device is not a pass."""
    head_only: bool = False
    """Compare the head with an external reference, not with the base tree."""
    floor: float = FLOOR
    """The least change the row is failed for (`FLOOR`, a compile's `COMPILE_FLOOR`)."""


@dataclass(frozen=True)
class Probe:
    """One process of the battery: the rows it measures, the arguments of the
    tool they name, and how that tool's output reads into their values."""

    rows: tuple[Row, ...]
    arguments: Callable[[argparse.Namespace, Path], list[str]]
    """The tool's arguments, from the run's and the file the tool writes."""
    read: Callable[[str, Path], tuple]
    """Each row's value in the rows' order, from the tool's standard output
    and the file it wrote."""

    @property
    def tool(self) -> str:
        """The tools/ file the probe's rows run."""
        return self.rows[0].tool


GIB = 2 ** 30
PEAK_BASIS = "all each device's client held at once"
"""What a run's results say its peak rows are (`peak`), which `report` asks of results it reads again:
those that say nothing are from before, a peak on Rime's plugin the arrays' alone."""


def peak(record: dict) -> float | None:
    """A tool's record's measured peak device memory in GiB (`peak_device_bytes`, tools/peak_memory.py), or
    None where it measured none, which the gate shows unmeasured, never as zero: a device that does not say
    its peak, or a tree whose tool states no parts beside it (`Peaks.row`) and so took the arrays' own
    high-water for the whole, which a workspace a head adds is not in."""
    measured = record.get("peak_device_bytes") if "peak_in_use_bytes" in record else None
    return None if measured is None else measured / GIB


def _stepped(out: Path) -> tuple:
    """A step's time, its measured peak and its model FLOPs utilization (benchmark_step's train/mfu, in
    percent), all from the one invocation; a tree whose tool predates the MFU wrote none, which the gate
    shows unmeasured. Its compile, which an arm's cache holds from its first round on, is judged ahead of
    the run on any host (`compile`)."""
    [step] = json.loads(out.read_text())
    # A timing from a window whose steps went non-finite (its loss, or its step's own finiteness) is no
    # measurement: refused, as the probe's failure, never a sample (audit, 2026-11-14).
    if step.get("finite") is False or not math.isfinite(float(step.get("loss", 0.0))):
        raise ValueError(f"its step went non-finite ({step.get('nonfinite_steps', 'some')} steps; loss "
                         f"{step.get('loss')}): no timing of it is a measurement")
    mfu = step.get("mfu")
    # The window's whole elapsed time a step: a pause a head adds is a regression, never averaged past; a
    # part that stalled is said beside it (`stalled`), its row's diagnostics.
    return step["ms_per_step"], peak(step), None if mfu is None else 100.0 * mfu


STALL = 1.5
"""How many times its window's median a part of a step's timed window takes to be said stalled (`stalled`)."""


def stalled(out: Path) -> dict | None:
    """A step's timed window's worst part where it took `STALL` times its parts' median or more: its ms a
    step, the median's, and whose time it was (`host` where its dispatch was as slow, `device` where only
    its readiness was); None where no part stalled, or its tool times no parts. A diagnostic beside the
    step's time, which stays the window's whole elapsed time."""
    [step] = json.loads(out.read_text())
    series, sent = step.get("window_ms_series"), step.get("window_dispatch_ms_series")
    if not series:
        return None
    middle = statistics.median(series)
    worst = max(range(len(series)), key=series.__getitem__)
    if series[worst] < STALL * middle:
        return None
    by = None if not sent else "host" if sent[worst] >= STALL * statistics.median(sent) else "device"
    return {"part_ms": series[worst], "median_ms": round(middle, 3), "by": by}


def _forwarded(out: Path, name: str) -> tuple:
    """A forward's time and its measured peak; a tree whose tool predates the peak wrote the time alone."""
    entry = json.loads(out.read_text())[name]
    return (entry, None) if isinstance(entry, float) else (entry["ms"], peak(entry))


def _served(out: Path) -> tuple:
    """Each slot count's best repeat, then its median repeat, then its measured peak. A host-bound
    row's noise only ever slows it (32 slots spread 33% by median)."""
    sweep = {entry["slots"]: entry for entry in json.loads(out.read_text())["sweep"]}
    repeats = {slots: [repeat["output_tokens_per_second"] for repeat in entry["repeats"]]
               for slots, entry in sweep.items()}
    return (*[max(repeats[slots]) for slots in SLOTS],
            *[statistics.median(repeats[slots]) for slots in SLOTS],
            *[peak(sweep[slots]) for slots in SLOTS])


def _attended(out: Path) -> tuple:
    """Each implementation's forward and backward time, then each one's measured peak."""
    rows = {row["implementation"]: row for row in json.loads(out.read_text())}
    rime = rows.pop("rime")
    vendor, = rows.values()
    why = vendor.get("reason") or vendor.get("backward_reason")
    absent = {"unavailable": why or vendor["implementation"]}
    values = []
    for read in (lambda entry: entry.get("forward_backward_ms"), peak):
        values.append(read(rime))
        values.extend(read(vendor) if name == vendor["implementation"] and not why else absent
                      for name in ATTENTION[1:])
    return tuple(values)


def _qwen35_comparison(out: Path) -> tuple:
    """The paired tool's judgment (its rounds against the reference's A/A) as an external-reference row's
    result (`reference_verdict`)."""
    record = json.loads(out.read_text())
    comparison = record["comparison"]
    return ({"value": comparison["dew_tokens_per_s"], "ratio": comparison["dew_over_torch"],
             **{key: comparison[key] for key in ("interval", "alone", "differs", "rounds")},
             "passed": comparison["performance_claim_passed"]}
            if comparison is not None else {"error": record.get("error", "incomplete pair")},)


STEP_HARDWARE = {"step finetune-4b 1x2048": ("H100", "GH200"), "step finetune-1.7b 1x2048": ("A100",)}
"""The devices a step case is sized for (`Row.hardware`): a full fine-tune's, frozen once (batch, sequence,
dtype, optimizer) and measured on each kind apart, the 4B one on Hopper's 80 GB or more (an H100, or the
GH200 the fleet's perf runs measure Hopper on)."""


PROBES = [
    # Each step's time, peak and MFU; its compile is judged ahead of the run (`compile`).
    *[Probe((Row(name, "ms", "benchmark_step.py", hardware=STEP_HARDWARE.get(name)),
             Row(f"peak {name}", "GiB", "benchmark_step.py", hardware=STEP_HARDWARE.get(name)),
             Row(f"mfu {name}", "% mfu", "benchmark_step.py", hardware=STEP_HARDWARE.get(name))),
            lambda _, out, case=case: ["--cases", json.dumps([case]), "--warmup", "10", "--steps", "30",
                                       "--json-out", str(out)],
            lambda _, out: _stepped(out))
      for name, case in STEP_CASES.items()],
    # A process for each forward, so a module one tree lacks costs that row alone.
    *[Probe((Row(name, "ms", "benchmark_forward.py"), Row(f"peak {name}", "GiB", "benchmark_forward.py")),
            lambda _, out, name=name: ["--cases", name, "--json-out", str(out)],
            lambda _, out, name=name: _forwarded(out, name))
      for name in FORWARD],
    Probe((*[Row(f"serve qwen3-0.6b {slots} slots", "items/s", "benchmark_lm_serving.py") for slots in SLOTS],
           # The median of the same repeats: the stalls best-of-five hides (a recompile, a pause), shown.
           *[Row(f"serve qwen3-0.6b {slots} slots, median repeat", "items/s", "benchmark_lm_serving.py",
                 gated=False) for slots in SLOTS],
           *[Row(f"peak serve qwen3-0.6b {slots} slots", "GiB", "benchmark_lm_serving.py")
             for slots in SLOTS]),
          lambda args, out: ["--backend", "dew", "--model", args.model, "--slots", ",".join(map(str, SLOTS)),
                             "--repeats", "5", "--out", str(out)],
          lambda _, out: _served(out)),
    # The Server's warm compiles over Dory 1.0 4B as released (random weights), program by program: its
    # construction's decode step, then each admission width's prefill. XLA's fusion of nGPT's per-layer
    # normalization grew the prefill's compile quadratically with depth at the released width, a warm of
    # 3012 s on an A100, where a narrow width showed none of it (ledger 635); the whole warm is shown
    # beside them. The tool reads and writes no compile cache, so every round's sample is a cold compile.
    Probe((*(Row(f"compile serve dory-1.0-4b {program}", "s", "benchmark_serving_compile.py",
                 floor=COMPILE_FLOOR)
             for program in ("construction", *(f"admission {rows}" for rows in (1, 2, 4, 8)))),
           Row("compile serve dory-1.0-4b warm 16 slots", "s", "benchmark_serving_compile.py",
               gated=False)),
          lambda _, out: ["--family", "dory-1.0-4b", "--slots", "16", "--json-out", str(out)],
          lambda _, out: (lambda record: (record["construction_seconds"],
                                          *record["by_admission_width"].values(),
                                          record["warm_seconds"]))(json.loads(out.read_text()))),
    Probe(tuple(Row(f"{prefix}attention {implementation} S=2048 D=128 causal fwd+bwd", unit,
                    "benchmark_attention.py", gated=implementation == "rime")
                for prefix, unit in (("", "ms"), ("peak ", "GiB")) for implementation in ATTENTION),
          lambda _, out: ["--implementations", "rime", "vendor", "--sequence-lengths", "2048",
                          "--head-dims", "128",
                          "--causal", "True", "--json-out", str(out)],
          lambda _, out: _attended(out)),
    Probe((Row("image pipeline flowers 128px, device crop+flip+jitter", "items/s",
               "benchmark_image_pipeline.py"),
           Row("peak image pipeline flowers 128px, device crop+flip+jitter", "GiB",
               "benchmark_image_pipeline.py")),
          lambda args, out: ["--flowers", args.flowers, "--images", "512", "--repeats", "3", "--no-training",
                             "--out", str(out)],
          lambda _, out: (lambda pipeline: (pipeline["images_per_second"], peak(pipeline)))(
              json.loads(out.read_text())["pipeline"]["device_crop_flip_jitter"])),
    Probe((Row("checkpoint lm-dense save", "ms", ""), Row("checkpoint lm-dense restore", "ms", ""),
           Row("peak checkpoint lm-dense save and restore", "GiB", "")),
          lambda _, out: [str(_script(out, CHECKPOINT)),
                          json.dumps({**STEP_CASES["step lm-dense 4x1024"], "batch_size": 1}),
                          str(Path(__file__).resolve().with_name("peak_memory.py"))],
          lambda printed, _: (lambda record: (record["save_ms"], record["restore_ms"], peak(record)))(
              json.loads(printed.strip().splitlines()[-1]))),
    Probe((Row("reference qwen3.5-0.8b 8x3072 vs torch", "items/s", "reference_runs/qwen35_pair.py",
               hardware=("A100-SXM4-80GB",), head_only=True),),
          lambda args, out: ["--torch-python", args.torch_python, "--out", str(out), "--claim"],
          lambda _, out: _qwen35_comparison(out)),
]
BATTERY = [row for probe in PROBES for row in probe.rows]


def _script(out: Path, source: str) -> Path:
    """`source` as a file beside the probe's output, which a measured peak runs again in a process of its own
    (`python <file>`, as tools/peak_memory.py runs a program)."""
    script = out.with_suffix(".py")
    script.write_text(source)
    return script


def _tools(tree: Path, tool: str, newer: Path) -> Path:
    """The tree's own tools/ where it has `tool`, else the head's (`newer`), else this file's own
    directory, where a gate run outside a checkout keeps the tools no tree has yet."""
    for tools in (tree / "tools", newer, Path(__file__).resolve().parent):
        if (tools / tool).is_file():
            return tools
    return newer


def _run(tree: Path, python: Path, tool: str, argv: list[str], newer: Path, timeout: float,
         cache: Path | None = None, settings: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    # Keep one attention timing protocol across the head, base and A/A, each using its own source.
    tools = (newer.resolve() if tool == "benchmark_attention.py"
             else _tools(tree, tool or "benchmark_step.py", newer))
    env = {**os.environ, **(settings or {}), "PYTHONPATH": f"{tree.resolve() / 'src'}:{tools}"}
    if cache is not None:
        # The arm's own compile cache, empty at the gate's start: its first round compiles cold, its later
        # rounds load what that round compiled, and no arm loads another's programs. Every program is kept,
        # however quickly it compiled or small it is (the cache's write thresholds, which Dew's own cache
        # setup clears too); a later round still traces and lowers, then loads. The processes a measured peak
        # runs in (a step's whole measurement, tools/benchmark_step.py's `measured_row`) keep a cache of their
        # own across its rounds too (tools/peak_memory.py's PEAK_CACHE).
        env.update(JAX_ENABLE_COMPILATION_CACHE="true", JAX_COMPILATION_CACHE_DIR=str(cache),
                   JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
                   JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
                   DEW_PEAK_CACHE=str(cache.with_name(f"{cache.name}-peaks")))
    command = [str(python), *([str(tools / tool)] if tool else []), *argv]
    return subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True, timeout=timeout)


def claimed(row: Row) -> bool:
    """A row `--claim` requires: an external reference's comparison on the device it names. A step sized
    for one device (a fine-tune's) is limited to it too, and off it unmeasured, which fails no claim."""
    return row.hardware is not None and row.head_only


def hardware_status(row: Row, device_kind: str) -> str | None:
    """A hardware-limited row is unmeasured off its named device, never silently passed."""
    if row.hardware is not None and not any(name in device_kind for name in row.hardware):
        return f"not measured on this hardware: requires {' or '.join(row.hardware)}, found {device_kind}"
    return None


def measure(tree: Path, python: Path, args: argparse.Namespace, newer: Path, is_head: bool = True,
            cache: Path | None = None, settings: dict[str, str] | None = None,
            role: str | None = None) -> dict:
    """One sample of every row in `tree`, run by `python` with `settings` in its environment: a number, or
    why the row could not run there, and beside each the seconds its probe's process took (`seconds <row>`). The head's external references (`Row.head_only`), each a judged
    pairing of its own, run in its first round alone (`is_head`)."""
    sample = {}

    @functools.cache
    def hardware() -> str:
        """This machine's device kind, read once and only when a row names hardware."""
        return subprocess.run([str(python), "-c", "import jax; print(jax.devices()[0].device_kind)"],
                              env={**os.environ, **(settings or {})}, capture_output=True, text=True,
                              check=True).stdout.strip()

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "out.json"
        for index, probe in enumerate(PROBES):
            names = [row.name for row in probe.rows]
            external = all(row.head_only for row in probe.rows)
            if external and not is_head:
                continue
            claiming = args.claim and any(map(claimed, probe.rows))
            if not claiming and not chosen(probe, args.only):
                continue
            done = None
            try:
                unsupported = {row.name: hardware_status(row, hardware()) for row in probe.rows
                               if row.hardware is not None}
                if any(unsupported.values()):
                    sample.update({name: reason for name, reason in unsupported.items()
                                   if reason is not None})
                    continue
                # A step this tree's prepare compiled ahead (`ahead_battery`) runs as its first step, so the
                # GPU compiles none of it: its role's own (`role`, base or head, the A/A the base's), never a
                # name the caller chose or its checkout's directory name, which two trees may share (rows
                # 14123, P-F5).
                handed = Path(getattr(args, "ahead", None) or "/nonexistent") / (role or tree.name)
                stepped = probe.tool == "benchmark_step.py" and handed.is_dir()
                handoff = ["--ahead", str(handed)] if stepped else []
                began = time.perf_counter()
                done = _run(tree, python, probe.tool, [*probe.arguments(args, out), *handoff], newer, 3600,
                            cache, settings)
                # The probe's process's seconds, beside each of its rows, so a run's time is read probe by probe
                # (its step's compile is in its evidence, `compile_seconds`): where a GPU's minutes went.
                sample.update({f"seconds {name}": round(time.perf_counter() - began, 3) for name in names})
                if done.returncode != 0 and not external:
                    raise ProbeFailed(f"{probe.tool} exited {done.returncode}: {done.stderr[-1500:]}")
                values = probe.read(done.stdout, out)
                # A peak the tree's tool did not measure (`peak`) is unmeasured, its row's sample None,
                # beside the rows it did measure.
                sample.update({row.name: {**value, "exit_code": done.returncode} if external
                               else value if value is None or isinstance(value, dict) else float(value)
                               for row, value in zip(probe.rows, values, strict=True)})
                # A step whose window stalled in one part, said beside its rows (`stalled`).
                if probe.rows[0].name.startswith("step ") and out.is_file() and (stall := stalled(out)):
                    sample.update({f"stalled {row.name}": stall for row in probe.rows})
            except Exception as error:  # a row that cannot run in this tree is reported, not gated
                said = "failed" if isinstance(error, ProbeFailed) else "not run"
                failure = ({"error": str(error)[-400:],
                            "exit_code": None if done is None else done.returncode}
                           if external else f"{said}: {str(error)[-400:]}")
                sample.update(dict.fromkeys(names, failure))
            if out.is_file():
                evidence = Path(args.out).resolve().with_suffix("")
                evidence.mkdir(parents=True, exist_ok=True)
                target = evidence / f"{tree.name}-{Path(scratch).name}-{index}.json"
                shutil.copyfile(out, target)
                sample.update({f"evidence {name}": str(target) for name in names})
            out.unlink(missing_ok=True)
    return sample


def run(args: argparse.Namespace) -> int:
    """Every row of the battery (`--only`'s) in the three arms (`arms`), `--rounds` rounds of them (`rounds`);
    the machine's lock recorded (`lock`), which the run's compile ahead installs (`compile`)."""
    unmatched(args.only, [row.name for row in BATTERY])
    (base, base_path), (head, head_path) = arm_trees(args)
    settings = dict(setting.split("=", 1) for setting in getattr(args, "head_env", None) or [])
    lock = machine_lock()
    pythons, unbuilt = environments(((base, base_path), (head, head_path)), lock, args.environments)
    claiming = getattr(args, "claim", False)
    rows = [row for row in BATTERY if not args.only or any(word in row.name for word in args.only)
            or (claiming and claimed(row))]
    # The A/A arm is the base again: its tree, environment and settings.
    arms = arms_of(base, head, base_path, head_path)
    results = {"base": base, "head": head, "alone": f"{base}{ALONE}", "rounds": args.rounds,
               "rows": [row.__dict__ for row in rows], "samples": {arm: [] for arm in ARMS}, "orders": [],
               "claim": claiming, "head settings": settings, "lock": lock, "peaks": PEAK_BASIS,
               "environments": {name: str(python.parent.parent) for name, python in pythons.items()},
               "seconds": {"first round": 0.0, "later rounds": 0.0}}
    beside = Path(args.out).resolve().parent
    beside.mkdir(parents=True, exist_ok=True)
    # Each arm's compile cache, for this run alone: removed at its end, so no run loads another's programs.
    with tempfile.TemporaryDirectory(prefix="perf-gate-cache-", dir=beside) as caches:

        def sample(arm: str, round_: int) -> dict:
            tree, path = arms[arm]
            if tree in unbuilt:
                return dict.fromkeys((row.name for row in rows if not row.head_only), unbuilt[tree])
            return measure(path, pythons[tree], args, head_path / "tools", arm == "head" and round_ == 0,
                           Path(caches) / arm, settings=settings if arm == "head" else None,
                           role="head" if arm == "head" else "base")

        # A timed step's window warms first (`rounds`); a compile's or a server's, measured cold, needs none.
        rounds(args, results, sample, warm=any(row.name.startswith("step ") for row in rows))
    return report(argparse.Namespace(results=args.out, table=None, claim=True)) if claiming else 0


ARMS = ("base", "head", "alone")
"""A run's three arms (`arms_of`), as its samples, orders and plans key them, whatever its trees are named."""


def arm_trees(args: argparse.Namespace) -> tuple[tuple[str, Path], tuple[str, Path]]:
    """`--base` and `--head` (`NAME=PATH`), each its name and tree: two names, or the run's samples, its
    environments and its results would read one tree's as both."""
    (base, base_path), (head, head_path) = (spec.split("=", 1) for spec in (args.base, args.head))
    if base == head:
        raise SystemExit(f"--base and --head are both named {base!r}: name each its own")
    return (base, Path(base_path)), (head, Path(head_path))


def arms_of(base: str, head: str, base_path: Path, head_path: Path) -> dict[str, tuple[str, Path]]:
    """A run's three arms (`ARMS`), each its tree's name and path: the base, the head, and the base again (its
    A/A, named `<base>~aa` in the results' `alone`), whose ratios to the base each round are the run's own
    noise (`verdict`)."""
    return dict(zip(ARMS, ((base, base_path), (head, head_path), (base, base_path)), strict=True))


def environments(trees: tuple[tuple[str, Path], ...], lock: str, cache: str) -> tuple[dict, dict]:
    """Each tree's Python, in the environment its own `lock` names, so a change of a locked wheel is measured
    too; and why a tree that holds no such lock (one older than the locks) cannot run a row."""
    pythons, unbuilt = {}, {}
    for name, path in trees:
        try:
            pythons[name] = environment(path, lock, Path(cache or CACHE))
        except Unlocked as missing:
            unbuilt[name] = f"not run: {missing}"
    return pythons, unbuilt


def rounds(args: argparse.Namespace, results: dict, sample: Callable[[str, int], dict],
           warm: bool = False) -> None:
    """`results`' arms sampled `--rounds` rounds (`sample` of an arm and a round), each round's arms in an
    order drawn at random and kept (`orders`), so no arm holds one place in every round and the rounds'
    ratios fall either side of their medians as the judgment reads them (`verdict`), with `warm` after a warm
    arm before the first round, which the judgment never reads (results' `warm`); the results written after
    each arm, so an interrupted run reports what it measured, partial."""
    from dew._files import write_atomically

    places = secrets.SystemRandom()
    for round_ in range(args.rounds):
        order = places.sample(list(results["samples"]), len(results["samples"]))
        results["orders"].append(order)
        began = time.perf_counter()
        # A warm arm before the run's first round, discarded: the run's first arm lost a window part as
        # the GPU settled, software power-capped below its locked clock (2026-11-15,
        # PK-PERF-PROOF-warm-3e781a5f5: 121 ms against 27.6 ms a step, 1620-1815 MHz, reason 0x4), so no
        # judged arm runs first. Its reading is kept apart, a diagnostic (`warm`); the base's tree runs it.
        if warm and round_ == 0:
            results.setdefault("warm", []).append(sample("alone", round_))
            write_atomically(args.out, json.dumps(results, indent=2))
            print(f"round {round_ + 1}: warm arm measured (discarded)", flush=True)
        for arm in order:
            results["samples"][arm].append(sample(arm, round_))
            write_atomically(args.out, json.dumps(results, indent=2))
            print(f"round {round_ + 1}: {arm} measured", flush=True)
        results["seconds"]["first round" if round_ == 0 else "later rounds"] += time.perf_counter() - began
        write_atomically(args.out, json.dumps(results, indent=2))


COMPILE_TARGETS = {"a100": ("sm80", 40, "A100"), "h100": ("sm90", 80, "H100"), "gh200": ("sm90", 96, "GH200")}
"""Each GPU kind the fleet's perf runs measure, as `compile` plans its steps for it: its CUDA generation, whose
multiprocessors `dew.training.ahead.built_target` states, its memory in GiB, the planner's capacity, and the
device its sized steps run on (`STEP_HARDWARE`). A declared target, not the live run's program: a live run
plans on its allocator's own pool, which its record keeps."""
AHEAD_ATTENTION = "xla"
"""The attention every arm's step compiles with ahead of its run: the route a GPU takes (FlashAttention's
custom call, the template) lowers on no compile-only GPU (ledger 4616), so each offline row is the step's
compile with XLA's attention in place of its attention kernel, the same in every arm and named so in the
row (`compile_battery`), until that route lowers without a device."""
COMPILED = """
import json, sys
from benchmark_cases import Case
from benchmark_models import ahead_of
from dew import kernels
case = Case(**json.loads(sys.argv[1]))
generation, capacity, attention = sys.argv[2], int(sys.argv[3]), sys.argv[4]
with kernels.use(attention=attention):
    ahead = ahead_of(case, generation, capacity)
print(json.dumps({"seconds": ahead.planned_seconds,
                  "parts": dict(getattr(ahead, "planned_parts", None) or {}) or None,
                  "plan": {key: (ahead.plan or {}).get(key) for key in sys.argv[5].split(",")}}))
"""
"""A step's planning and compile ahead of its run, for compile-only GPUs of a generation (`compile`): the
seconds the planner took, its derivations and every compile (`AheadOfTime.planned_seconds`), those seconds by
their parts (`AheadOfTime.planned_parts`: JAX's traces, lowerings and compiles; None in a tree before
them), and the configuration it selected (`SELECTED`), the last two diagnostics beside the
row."""
SELECTED = ("split", "rows", "remat", "head_tile", "head_fused", "xla_defaults", "narrow")
"""The fields of a compiled plan that name the configuration its planner selected (dew.training.planning's
admitted record), kept with their own values beside each compile's seconds: a head that plans otherwise shows
it."""


def compiled_sample(printed: str) -> tuple[float, dict, dict | None]:
    """A compile ahead's printed result (`COMPILED`) as a row's sample, the planner's seconds, its plan and
    its seconds by their parts."""
    compiled = json.loads(printed.strip().splitlines()[-1])
    return float(compiled["seconds"]), compiled["plan"], compiled.get("parts")


STEP_PARTS = ("traced", "lowered", "compiled")
"""The parts of a step's planning that are its step's own compile (`AheadOfTime.planned_parts`, JAX's traces,
lowerings and compiles, `dew.telemetry.compiles.EVENTS`): a tree whose parts hold `start`, the initializer's
fresh state's own trace, lowering and compile, keeps it apart from them (6740: since 62a8603cb2 put that
compile in the planning, its whole gained work a step's compile did not, and dit and finetune read as
regressed)."""
SHOWN_PARTS = ("start",)
"""The planning's other parts, each a row of its own beside the step's (`compile_rows`), gated as it is."""


def compile_rows(name: str) -> list[Row]:
    """Compile row `name`'s rows (`compile_battery`): the step's own compile (`STEP_PARTS`) and each of the
    planning's other parts (`SHOWN_PARTS`), each gated, so a head that slows the initializer's compile is no
    faster to its first step than it was; and the whole planning and prepare under its own name, as every
    earlier gate recorded it, shown, not gated, as a tree that moved a compile into it reads more work there
    that no part of it took longer at (6740). A base whose tree records no start apart compares none of the
    parts (`compile_samples`)."""
    return [Row(f"{name} step", "s", "", floor=COMPILE_FLOOR),
            Row(name, "s", "", gated=False, floor=COMPILE_FLOOR),
            *(Row(f"{name} {part}", "s", "", floor=COMPILE_FLOOR) for part in SHOWN_PARTS)]


def compile_samples(name: str, seconds: float, parts: Mapping[str, float] | None) -> dict[str, object]:
    """Compile row `name`'s samples of one round (`compile_rows`): the whole planning's `seconds`, and its
    `parts`' step and others where the tree records `start` apart; else each of those not measured, as a
    tree before it mixes its initializer into its step's parts (`STEP_PARTS`), never compared as a step's."""
    if not parts or "start" not in parts:
        apart = "not measured: its tree records no start part apart from its step's (6740)"
        return {name: seconds, f"{name} step": apart, **{f"{name} {part}": apart for part in SHOWN_PARTS}}
    return {name: seconds, f"{name} step": sum(float(parts.get(part, 0.0)) for part in STEP_PARTS),
            **{f"{name} {part}": float(parts.get(part, 0.0)) for part in SHOWN_PARTS}}


def unmatched(only: list[str] | None, names: list[str]) -> None:
    """Refused (SystemExit) before any setup where a word of `only` names none of `names`: a selection that
    measures nothing writes an empty receipt a runner would read as a gate passed."""
    if missing := [word for word in only or () if not any(word in name for name in names)]:
        raise SystemExit(f"--only {' '.join(missing)}: no row's name holds it")


def chosen(probe: "Probe", only: list[str] | None) -> bool:
    """Whether `--only`'s words (`only`, none: every probe) choose `probe`: any of them in any of its rows'
    names, as `run` and `ahead_battery` both select it."""
    return not only or any(word in row.name for row in probe.rows for word in only)


def ahead_battery(args: argparse.Namespace) -> int:
    """Each step of `--kind`'s compiled ahead of its run (benchmark_step --compile-ahead, for one
    compile-only GPU of the kind, `COMPILE_TARGETS`), in each tree's environment of `--lock`, into
    `--out`/<its role, base or head>: what `run --ahead` hands each arm's step rows, so the GPU compiles
    none of a step that is the program compiled ahead (the fleet's perf jobs, in their GPU-free prepare). A
    tree whose own benchmark_step has no `--compile-ahead` (one older than the handoff), asked of the tool
    itself, is named and runs as before, its GPU compiling. A tree that has it and fails to compile ahead,
    or whose tool cannot say what it takes, fails the battery (exit 1), and so the prepare that ran it: a
    failure printed and passed over left the run to compile on the GPU unremarked (2026-11-12)."""
    generation, gib, device = COMPILE_TARGETS[args.kind]
    roles = dict(zip(("base", "head"), arm_trees(args), strict=True))
    trees = dict(roles.values())
    role_of = {name: role for role, (name, _) in roles.items()}
    head_path = roles["head"][1]
    pythons, unbuilt = environments(tuple(roles.values()), args.lock, args.environments)
    # The step probes `run` would run (`chosen`, by any of its rows' names: its step's, its peak's, its
    # MFU's), each compiled ahead, so a run handed this directory finds every step it measures (row 10796).
    cases = [STEP_CASES[probe.rows[0].name] for probe in PROBES
             if probe.tool == "benchmark_step.py" and probe.rows[0].name in STEP_CASES and chosen(probe, args.only)
             and device in STEP_HARDWARE.get(probe.rows[0].name, (device,))]
    # What each tree's benchmark_step takes, asked first: every tree's steps are compiled ahead, or none is,
    # so no arm's GPU compiles (and autotunes) what another arm's prepare compiled offline (review: a base
    # that could not compile over the node's GPUs ran tuned on the GPU beside a head compiled at autotune 0).
    built = {name: path for name, path in trees.items() if name not in unbuilt and cases}
    taken = {name: _run(Path(path), pythons[name], "benchmark_step.py", ["--help"], head_path / "tools", 600)
             for name, path in built.items()}
    if failed := [name for name, done in taken.items() if done.returncode]:
        for name in failed:
            print(f"{name}: its benchmark_step could not say what it takes: {taken[name].stderr[-400:]}",
                  flush=True)
        return 1
    if lacking := [name for name, done in taken.items() if "--compile-ahead" not in done.stdout]:
        # A tree before the handoff.
        print(f"{', '.join(lacking)}: its benchmark_step takes no --compile-ahead: no tree's steps are "
              "compiled ahead, every arm compiling its own on the GPU", flush=True)
        return 0
    target = ["--capacity-gib", str(gib)]
    for name, path in built.items():
        done = _run(Path(path), pythons[name], "benchmark_step.py",
                    ["--cases", json.dumps(cases), "--compile-ahead", str(Path(args.out) / role_of[name]),
                     "--generation", generation, *target], head_path / "tools", 3600)
        said = f"into {args.out}" if done.returncode == 0 else f"not: {done.stderr[-400:]}"
        print(f"{name}: steps compiled ahead {said}", flush=True)
        failed += [name] if done.returncode else []
    return 1 if failed else 0


def compile_battery(args: argparse.Namespace) -> int:
    """Each step of `--kind`'s planned and compiled ahead of its run, for one compile-only GPU of its
    generation (`COMPILE_TARGETS`), XLA's autotuning off as no GPU is attached to time a candidate
    (docs/design/training.md), its attention XLA's in every arm (`AHEAD_ATTENTION`), each row named so,
    in the three arms and their rounds as `run` measures (`arms_of`, `rounds`),
    every arm's every round a process of its own with an empty compile cache: each sample a cold plan and
    compile, which the GPU's rounds load from their caches. Each tree compiles in the environment of
    `--lock`, the lock of the GPU run it stands beside (its `lock`), whose compiler the GPU run's programs
    come from. A step holding a kernel this host cannot lower is refused at its compile, a round it did not
    run; each sample's selected plan is kept (`plans`), so a head that plans otherwise shows it beside its
    time, which is judged all the same: the planner's own work is what a run spends."""
    if xla_flags.flag(os.environ.get("XLA_FLAGS", ""), "xla_gpu_autotune_level") is not None:
        raise SystemExit("compile: XLA_FLAGS sets the autotuning level, which planning ahead keeps off; a "
                         "gate compiles as a run does with no GPU attached, so unset it")
    generation, gib, device = COMPILE_TARGETS[args.kind]
    unmatched(args.only, list(STEP_CASES))
    (base, base_path), (head, head_path) = arm_trees(args)
    pythons, unbuilt = environments(((base, base_path), (head, head_path)), args.lock, args.environments)
    cases = {f"compile {name.removeprefix('step ')} ({AHEAD_ATTENTION} attention)": case
             for name, case in STEP_CASES.items()
             if (not args.only or any(word in name for word in args.only))
             and device in STEP_HARDWARE.get(name, (device,))}
    rows = [row for name in cases for row in compile_rows(name)]
    arms = arms_of(base, head, base_path, head_path)
    results = {"base": base, "head": head, "alone": f"{base}{ALONE}", "rounds": args.rounds,
               "rows": [row.__dict__ for row in rows], "samples": {arm: [] for arm in ARMS}, "orders": [],
               "plans": {arm: [] for arm in ARMS}, "parts": {arm: [] for arm in ARMS},
               "target": {"kind": args.kind, "generation": generation,
                                                              "capacity_gib": gib, "lock": args.lock},
               "seconds": {"first round": 0.0, "later rounds": 0.0}}
    beside = Path(args.out).resolve().parent
    beside.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="perf-gate-compile-", dir=beside) as work:
        script = _script(Path(work) / "compiled.json", COMPILED)

        def sample(arm: str, round_: int) -> dict:
            tree, path = arms[arm]
            taken, plans, parts = {}, {}, {}
            for name, case in cases.items():
                if tree in unbuilt:
                    taken |= {row.name: unbuilt[tree] for row in compile_rows(name)}
                    continue
                with tempfile.TemporaryDirectory(dir=work) as cache:
                    argv = [str(script), json.dumps(case), generation, str(gib << 30), AHEAD_ATTENTION,
                            ",".join(SELECTED)]
                    done = _run(path, pythons[tree], "", argv, head_path / "tools", 3600,
                                Path(cache) / "compiles")
                if done.returncode != 0:
                    taken |= {row.name: f"failed: {done.stderr[-400:]}" for row in compile_rows(name)}
                    continue
                seconds, plans[name], parts[name] = compiled_sample(done.stdout)
                taken |= compile_samples(name, seconds, parts[name])
            results["plans"][arm].append(plans)
            results["parts"][arm].append(parts)
            return taken

        rounds(args, results, sample)
    return 0


def measured(sample: object) -> bool:
    """Whether a round's sample of a row is a measurement: a finite positive number. A row a
    round could not run holds why (`not run: ...`), and a round that wrote no sample holds None."""
    return isinstance(sample, float) and math.isfinite(sample) and sample > 0


def reference_verdict(head: list) -> tuple[str, dict]:
    """A reference row's verdict: its pairing's own judgment (tools/reference_runs/qwen35_pair.py: its rounds,
    its A/A, `dew.telemetry.benchmark.judged`), read from the head's first round, which alone runs it, its
    exit status kept even where it failed. No base sample is needed: a head that reaches the reference can
    qualify while its parent still trails it. A nonzero child exit is a measured failure, not an unmeasured
    row; a pairing of fewer than `ROUNDS` rounds, or with no judgment, qualifies nothing."""
    sample = head[0] if head else None
    if isinstance(sample, str) and sample.startswith("not measured on this hardware"):
        return "not measured on this hardware", {}
    if not isinstance(sample, dict):
        return "incomplete", {}
    numbers = {"exit_codes": [sample.get("exit_code")],
               **{key: sample[key] for key in ("value", "ratio", "interval", "alone", "differs", "rounds")
                  if key in sample}}
    if sample.get("exit_code") != 0 or sample.get("passed") is False:
        return "failed", numbers
    if (sample.get("passed") is not True or not isinstance(sample.get("rounds"), int)
            or sample["rounds"] < ROUNDS or not {"ratio", "interval", "alone"} <= numbers.keys()):
        return "incomplete", numbers
    return "passed", numbers


def verdict(row: Row, base: list, head: list, alone: list) -> tuple[str, dict]:
    """Whether `row` moved from the `base` samples to the `head` ones, judged against the base's A/A
    (`alone`), each a sample a round, and the numbers that say so.

    Each round's head over its base is a ratio, and so is each round's A/A over its base; Dew's one judgment
    of a time against another (`dew.telemetry.benchmark.judged`) reads the head's ratios' median and its
    interval at `LEVEL` beside the A/A's, the noise of this run's own placement, and says whether they
    differ. A row that differs and whose median ratio is worse by more than its floor regresses, better by
    more is faster, and within it is different below its floor, which passes: the floor is the change the
    gate acts on, not a noise allowance. A row whose A/A interval reaches past its floor could not see a
    change of that size, and says so (`insensitive`). The judgment's interval holds each ratio's median
    where the rounds' ratios are independent draws of one distribution, each falling either side of its
    median as a fair coin, which the rounds' random order supports and does not prove.

    A row the base cannot run in any round (a tree older than its tool) is not compared; one the base runs
    and the head runs in no round is broken; one neither runs leaves the battery incomplete. A row any arm
    measured in some rounds and not in others, or measured as NaN, an infinity or zero, is partial: the
    rounds that ran are not judged as if they were all, nor are the rounds every arm measured picked out.
    Too few rounds to reach an interval are unjudged."""
    from dew.telemetry import benchmark

    if row.head_only:
        return reference_verdict(head)
    if row.hardware and any(isinstance(x, str) and x.startswith("not measured on this hardware")
                            for x in [*base, *head, *alone]):
        return "not measured on this hardware", {}
    if row.tool == "benchmark_attention.py" and not row.gated:
        diagnostics = {arm: [x["unavailable"] for x in taken if isinstance(x, dict) and "unavailable" in x]
                       for arm, taken in zip(ARMS, (base, head, alone), strict=True)}
        if any(diagnostics.values()) and all(
                measured(x) or isinstance(x, dict) and "unavailable" in x for x in (*base, *head, *alone)):
            return "not compared", {"unavailable": diagnostics}
    if not any(measured(x) for x in base) and not any(measured(x) for x in head):
        return "incomplete", {}
    if not any(measured(x) for x in base):
        # A base whose probe ran and failed is no tree that predates the row: the comparison is owed.
        return ("base failed" if any(isinstance(x, str) and x.startswith("failed:") for x in base)
                else "not compared"), {}
    if not any(measured(x) for x in head):
        return "broken", {}
    missing = {name: sum(not measured(x) for x in samples)
               for name, samples in (("base", base), ("head", head), ("A/A", alone))
               if not samples or not all(map(measured, samples))}
    if missing or not len(base) == len(head) == len(alone):
        return "partial", {"unmeasured rounds": missing}
    numbers = {"base": statistics.median(base), "head": statistics.median(head)}
    try:
        judged = benchmark.judged([after / before for before, after in zip(base, head, strict=True)],
                                  [again / before for before, again in zip(base, alone, strict=True)],
                                  level=LEVEL)
    except ValueError as few:
        return "unjudged", {**numbers, "why": str(few)}
    worse = (lambda ratio: ratio < 1) if row.unit in HIGHER_IS_BETTER else (lambda ratio: ratio > 1)
    low, high = judged.interval
    material = not 1 - row.floor <= judged.ratio <= 1 + row.floor
    state = ("level" if not judged.differs else "different, below floor" if not material
             else "regressed" if worse(low) and worse(high) else "faster")
    insensitive = judged.alone[0] < 1 - row.floor or judged.alone[1] > 1 + row.floor
    return state, {**numbers, "ratio": judged.ratio, "interval": list(judged.interval),
                   "alone": list(judged.alone), "differs": judged.differs, "insensitive": insensitive}


def report(args: argparse.Namespace) -> int:
    """The verdict table of a run's results (`run`'s or `compile`'s), 1 when the head failed a row: a gated
    row that regressed, a row the head broke, or one the gate could not judge (UNQUALIFIED). With
    `--verdicts`, each row's state and numbers as JSON, which a runner acts on where the gate ran, in the
    head's environment (the fleet's perf runs)."""
    results = json.loads(Path(args.results).read_text())
    base, head = results["base"], results["head"]
    # A round a run never reached counts as unmeasured, so an interrupted run is partial.
    rounds = results.get("rounds", max(map(len, results["samples"].values())))
    samples = {name: [*taken, *[{}] * (rounds - len(taken))] for name, taken in results["samples"].items()}
    lines = [f"| row | unit | {base} | {head} | ratio | interval | A/A interval | verdict |",
             "|---|---|---:|---:|---:|---|---|---|"]
    failed, verdicts = [], {}
    if not results["rows"]:
        failed.append("no rows: the run measured nothing (its selection matched none)")
    claiming = getattr(args, "claim", False) or results.get("claim", False)
    if claiming:
        included = {row["name"] for row in results["rows"]}
        failed.extend(f"{row.name} (required hardware row omitted)" for row in BATTERY
                      if claimed(row) and row.name not in included)
    for spec in results["rows"]:
        row = Row(**spec)
        # A peak of another basis is none: its row is unmeasured, the run's times judged as they are.
        comparable = row.unit != "GiB" or results.get("peaks") == PEAK_BASIS
        state, numbers = verdict(row, *(
            [sample.get(row.name) if comparable else None for sample in samples[arm]] for arm in ARMS))
        # A compile's plans, each arm's selected configurations, beside its verdict: why its planning moved.
        selected = {arm: [plans[row.name] for plans in results.get("plans", {}).get(arm, [])
                          if row.name in plans] for arm in ARMS}
        # Its planning's seconds by their parts, each arm's every round, beside its verdict (row 6108): which
        # part moved, where a compile's whole did.
        spent = {arm: [parts[row.name] for parts in results.get("parts", {}).get(arm, [])
                       if parts.get(row.name)] for arm in ARMS}
        verdicts[row.name] = {"state": state, "unit": row.unit, "gated": row.gated, **numbers,
                              **({"plans": selected} if any(selected.values()) else {}),
                              **({"parts": spent} if any(spent.values()) else {})}
        if (state in (*UNQUALIFIED, "broken", "failed", "base failed") or (state == "regressed" and row.gated)
                or (claiming and claimed(row) and state in
                    ("not measured on this hardware", "not compared"))):
            failed.append(f"{row.name} ({state})")
        if not row.gated:
            state = f"{state}, not gated"
        if selected["base"] and any(plan != selected["base"][0] for plans in selected.values()
                                    for plan in plans):
            state += " (its arms planned otherwise: the verdicts' plans)"
        if spent["base"] and spent["head"]:
            shared = [part for part in spent["head"][0]
                      if all(part in each for each in (*spent["base"], *spent["head"]))]
            state += " (parts, median s base/head: " + ", ".join(
                f"{part} {statistics.median(each[part] for each in spent['base']):.2f}/"
                f"{statistics.median(each[part] for each in spent['head']):.2f}" for part in shared) + ")"
        stalls = [found[f"stalled {row.name}"] for arm in ARMS for found in samples[arm]
                  if isinstance(found, dict) and f"stalled {row.name}" in found]
        if stalls:
            worst = max(stalls, key=lambda stall: stall["part_ms"])
            verdicts[row.name]["stalled"] = stalls
            by = worst["by"] or "unknown"
            state += (f" (stalled in {len(stalls)} samples, in its time: worst part "
                      f"{worst['part_ms']:.2f} ms against {worst['median_ms']:.2f}, the {by}'s)")
        if state.startswith("partial"):
            state += " (" + ", ".join(f"{arm} {count} of {rounds} rounds unmeasured"
                                      for arm, count in numbers["unmeasured rounds"].items()) + ")"
        if numbers.get("insensitive"):
            state += f", insensitive (its A/A reaches past its {row.floor:.0%} floor)"
        if "why" in numbers:
            state += f" ({numbers['why']})"
        cells = (["-"] * 5 if row.head_only or "ratio" not in numbers else
                 [f"{numbers['base']:.2f}", f"{numbers['head']:.2f}", f"{numbers['ratio']:.4f}",
                  *(f"{low:.4f}-{high:.4f}" for low, high in (numbers["interval"], numbers["alone"]))])
        if row.head_only and "exit_codes" in numbers:
            state += " (exit codes " + ", ".join(str(code) for code in numbers["exit_codes"]) + ")"
            cells = ["-", f"{numbers['value']:.2f}" if "value" in numbers else "-",
                     f"{numbers['ratio']:.4f}x reference" if "ratio" in numbers else "-",
                     *(f"{low:.4f}-{high:.4f}" if key in numbers else "-"
                       for key in ("interval", "alone") for low, high in [numbers.get(key) or (0, 0)])]
        lines.append(f"| {row.name} | {row.unit} | " + " | ".join(cells) + f" | {state} |")
    if "seconds" in results:
        # The two budgets apart: the first round's cold compiles, the later rounds' timing on cached programs.
        lines.append("")
        lines.append("Rounds: " + ", ".join(f"{part} {spent:.0f} s"
                                            for part, spent in results["seconds"].items()))
    if results.get("head settings"):
        lines.append("")
        lines.append(f"{head} ran with " + ", ".join(f"{name}={value!r}"
                                                     for name, value in results["head settings"].items()))
    table = "\n".join(lines) + "\n"
    print(table)
    if args.table:
        Path(args.table).write_text(table)
    if getattr(args, "verdicts", None):
        Path(args.verdicts).write_text(json.dumps({"rows": verdicts, "failed": failed}, indent=1))
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="tools/perf_gate.py")
    operations = parser.add_subparsers(dest="operation", required=True)
    running = operations.add_parser("run")
    running.add_argument("--base", required=True, help="name=path of the tree to compare against")
    running.add_argument("--head", required=True, help="name=path of the tree under test")
    running.add_argument("--rounds", type=int, default=ROUNDS)
    running.add_argument("--ahead", help="the steps each tree's prepare compiled ahead (`ahead`), by tree")
    running.add_argument("--model", required=True, help="a local Qwen3-0.6B snapshot")
    running.add_argument("--flowers", required=True, help="the TFDS oxford_flowers102 directory")
    running.add_argument("--out", required=True)
    running.add_argument("--environments", default="",
                         help="where each tree's locked environment is built (tools/environments.py's cache)")
    running.add_argument("--torch-python", default="",
                         help="pinned reference interpreter for the Qwen3.5 row")
    running.add_argument("--claim", action="store_true",
                         help="require every reference row on its hardware, including under --only")
    running.add_argument("--only", nargs="*", default=[],
                         help="measure only the rows whose names hold one of these words")
    running.add_argument("--head-env", action="append", default=[], metavar="NAME=VALUE",
                         help="set in the head's processes alone; with one tree as base and head, an A/B "
                              "of that setting (an XLA flag) on every row")
    reporting = operations.add_parser("report")
    reporting.add_argument("results")
    reporting.add_argument("--table")
    reporting.add_argument("--claim", action="store_true",
                           help="fail if a reference row was unmeasured on its hardware")
    reporting.add_argument("--verdicts", help="where each row's state and numbers are written as JSON")
    compiling = operations.add_parser("compile", help="each step planned and compiled ahead of its run for a "
                                                      "GPU kind, on any host (`compile_battery`)")
    compiling.add_argument("--base", required=True, help="name=path of the tree to compare against")
    compiling.add_argument("--head", required=True, help="name=path of the tree under test")
    compiling.add_argument("--kind", required=True, choices=sorted(COMPILE_TARGETS))
    compiling.add_argument("--lock", required=True,
                           help="the lock whose compiler the GPU run used (its results' `lock`)")
    compiling.add_argument("--rounds", type=int, default=ROUNDS)
    compiling.add_argument("--out", required=True)
    compiling.add_argument("--environments", default="",
                           help="where each tree's locked environment is built (environments.py's cache)")
    compiling.add_argument("--only", nargs="*", default=[],
                           help="compile only the steps whose names hold one of these words")
    aheading = operations.add_parser("ahead", help="each step compiled ahead of its run, into a directory "
                                                   "`run --ahead` hands its step rows (`ahead_battery`)")
    for flag in ("--base", "--head", "--kind", "--lock", "--out"):
        aheading.add_argument(flag, required=True, choices=sorted(COMPILE_TARGETS) if flag == "--kind" else None)
    aheading.add_argument("--environments", default="")
    aheading.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    with contextlib.suppress(BrokenPipeError):
        return {"run": run, "compile": compile_battery, "ahead": ahead_battery,
                "report": report}[args.operation](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
