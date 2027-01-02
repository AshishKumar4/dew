"""Throughput accounting, the FLOP count and the profiler hook.

None of the performance work is evaluable without these numbers, so they get
the same treatment as the training maths.
"""

import itertools
import os
import pathlib
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, TimingRegression as Regression
from jax.sharding import NamedSharding, PartitionSpec as P
from recording import RecordingTracker

from dew._cache import autotune_dir
from dew.data.dataset import Loader
from dew.telemetry.instrumentation import StepFlops, step_flops
from dew.training import Trainer

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


def make_trainer(**kwargs):
    return Trainer(Regression(), optax.adam(1e-3), key=jax.random.key(0), **kwargs)


# --------------------------------------------------------------------------
# What the FLOP count counts
# --------------------------------------------------------------------------


def test_each_bounds_logged_utilization_reads_back_with_its_bound():
    """A utilization the trainer logs under the name its count's bound gives it (`StepFlops.utilizations`:
    train/hfu_upper_bound where a loop was counted at its stated bound) is read back, value and bound alike,
    by the one reader of logged utilizations (`logged_utilization`, the profile report's), for every bound;
    an interval that logged none reads none (the report read train/hfu alone, so a bounded step's HFU was
    None)."""
    from dew.telemetry.instrumentation import BOUND_MARKS, logged_utilization

    for unsized, bounded in itertools.product((0.0, 1.0), repeat=2):
        flops = StepFlops(1.0, 2.0, unsized, bounded)
        logged = flops.utilizations(1, 1.0, peak=1.0)
        assert logged_utilization(logged, "hfu") == (2.0, flops.bound)
        assert logged_utilization(logged, "hlo_flops_util") == (1.0, flops.bound)
    assert {StepFlops(1.0, 2.0, unsized, bounded).bound
            for unsized, bounded in itertools.product((0.0, 1.0), repeat=2)} == set(BOUND_MARKS)
    assert logged_utilization({"train/mfu": 0.5}, "hfu") is None


def test_a_logs_finiteness_verdict_stops_the_loop_whatever_an_older_report_holds():
    """A read whose steps were not finite stops the loop at the next tick (`LogWriter.raise_failure`), its
    verdict delivered apart from reporting: an older log's report a slow tracker holds does not hold it
    back, nor does the loop step past more than one unchecked interval (row 9022: the verdict sat behind
    the older report while the loop dispatched on)."""
    from dew.training.interval import LogWriter

    writer, held = LogWriter(), threading.Event()

    def stopped():
        raise RuntimeError("not finite")

    try:
        writer.submit(lambda: 1, lambda value: held.wait(), lambda: True)
        writer.submit(stopped, lambda value: None, lambda: True)
        writer.submit(lambda: 3, lambda value: None, lambda: True)
        with pytest.raises(RuntimeError):
            writer.raise_failure(wait=False)
    finally:
        held.set()
        writer.close()

class TickGatedTracker(RecordingTracker):
    """Marks each step's tick, so an input can start a batch's delay only
    when the loop is about to ask for it: the loop reads a step's log once
    the next step is dispatched, just before it asks for the batch after."""

    def __init__(self, steps):
        super().__init__()
        self.ticked = [threading.Event() for _ in range(steps + 1)]

    def log(self, scalars, step):
        super().log(scalars, step)
        if "train/step_time_ms" in scalars:
            self.ticked[step].set()


def test_fit_reports_the_wait_on_input_and_a_later_compile():
    """An input slower than the step shows as train/data_wait_ms, and a batch
    of a shape the loop has not met, a later phase's its loader states
    (`Loader.batches`), compiles inside its tick, which reports the compile as
    train/compile_s; the ticks that compiled nothing report none.

    Each batch's 100 ms delay starts at the tick of the step two before the
    one it feeds, read as the step before is dispatched, when the loop is
    about to ask for it, so the loop waits nearly all of it however long its
    own work between reads takes. A delay that ran beside the loop's work
    would leave a wait of 100 ms less that work, which a loaded runner
    stretched past 58 ms."""
    steps = 10
    tracker = TickGatedTracker(steps)

    def slow():
        rng = np.random.default_rng(0)
        for index, rows in enumerate(itertools.chain([BATCH] * 2, itertools.repeat(2 * BATCH))):
            if 1 < index <= steps:
                tracker.ticked[index - 1].wait()
            time.sleep(0.1)
            x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
            yield {"x": x, "y": 2 * x[:, :2]}

    make_trainer(tracker=tracker).fit(
        Loader(lambda partition: slow(), None, batch=BATCH, records=None, batches=(BATCH, 2 * BATCH)),
        steps=steps, log_every=1)

    ticks = [p for _, p in tracker.scalars if "train/step_time_ms" in p]
    assert len(ticks) == 10
    waits = [p["train/data_wait_ms"] for p in ticks]
    assert min(waits[-4:]) >= 50, waits
    assert [("train/compile_s" in p) for p in ticks] == [False, False, True] + [False] * 7
    assert ticks[2]["train/compile_s"] > 0


GATHERED = """
HloModule gathers, is_scheduled=true

body {
  p = (s32[], f32[2,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  w = f32[2,8] get-tuple-element(p), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  each = f32[4,8] all-gather(w), replica_groups={{0,1}}, dimensions={0}
  ROOT t = (s32[], f32[2,8]) tuple(next, w)
}

cond {
  p = (s32[], f32[2,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(3)
  ROOT lt = pred[] compare(i, n), direction=LT
}

gathering {
  b = f32[2,8] parameter(0)
  ROOT g = f32[4,8] all-gather(b), replica_groups={{0,1}}, dimensions={0}
}

idle {
  b = f32[2,8] parameter(0)
  ROOT twice = f32[4,8] concatenate(b, b), dimensions={0}
}

ENTRY e {
  w0 = f32[4,8] parameter(0)
  w1 = f32[2,8] parameter(1)
  x = f32[2,8] parameter(2)
  w2 = f32[2,8] parameter(3)
  whole = f32[8,8] all-gather(w0), replica_groups={{0,1}}, dimensions={0}
  started = (f32[2,8], f32[4,8]) all-gather-start(w1), replica_groups={{0,1}}, dimensions={0}
  landed = f32[4,8] all-gather-done(started)
  ahead = (f32[2,8], f32[4,8]) all-gather-start(w2), replica_groups={{0,1}}, dimensions={0}
  between = f32[2,8] add(x, x)
  behind = f32[4,8] all-gather-done(ahead)
  rows = f32[4,8] all-gather(x), replica_groups={{0,1}}, dimensions={0}
  flag = pred[] parameter(4)
  chosen = f32[4,8] conditional(flag, w2, w2), true_computation=gathering, false_computation=idle
  zero = s32[] constant(0)
  state = (s32[], f32[2,8]) tuple(zero, w1)
  loop = (s32[], f32[2,8]) while(state), condition=cond, body=body
  ROOT out = (f32[8,8], f32[4,8], f32[4,8], f32[4,8], f32[2,8]) tuple(whole, landed, behind, rows, between)
}
"""
"""Three weights' gathers in a scheduled module: the first's (256 bytes) run as one op, the second's (128
bytes) started and completed with nothing between, the third's (128 bytes) with a launch between, the third
again in one branch of a conditional (128 bytes, at fewest never), and a loop of three trips gathering the
second, which it carries unchanged (128 bytes a trip); a batch's input's (parameter 2) gathered as one op."""


@pytest.mark.mesh(devices=2)
def test_a_gather_of_a_batchs_input_counts_in_no_weights_gathers():
    """A step's arguments a weight, an input it gathers whole before its product, and an argument it never
    reads (JAX prunes it, the entry's parameters numbered past it), its loss and gradients taken under a remat
    that saves nothing, and a constant past what JAX embeds, which it hoists to an entry parameter ahead of
    the arguments: the weight's 128 bytes gathered in its forward and again in its backward's recompute; the
    input's gathers, of an argument as directly as the weight's, are a batch's and count in neither (every
    argument was read as a weight before; the constant shifted every argument's parameter past the one it
    held, read through JAX's private kept indices). Read with the arguments' origins unknown, the weight's
    gathers are unread, never none. Read in a scheduled module (`gathered_weights`, `GATHERED`): a gather in
    a loop's body of a weight the loop carries unchanged counts once a trip, one in a conditional's branch at
    fewest never and at most once, and only a gather started apart from its completion with a launch between
    is one a launch may hide (row 21049: one completed as it started counted as hidden; row 21046: a loop's
    and a branch's gathers counted none); a batch's input counts in none."""
    from dew.telemetry.instrumentation import entry_weights, gathered_weights, weight_gathers

    mesh = jax.make_mesh((2,), ("fsdp",), devices=jax.devices()[:2])
    rows = P("fsdp", None)
    unread = jax.ShapeDtypeStruct((3,), jnp.float32, sharding=NamedSharding(mesh, P()))
    weight = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=NamedSharding(mesh, rows))
    inputs = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(mesh, rows))

    def local(weight, inputs):
        whole = jax.lax.all_gather(weight, "fsdp", axis=0, tiled=True)
        return jnp.sum(jax.lax.all_gather(inputs, "fsdp", axis=0, tiled=True) @ whole)

    layer = jax.checkpoint(jax.shard_map(local, mesh=mesh, in_specs=(rows, rows), out_specs=P(),
                                         check_vma=False), policy=jax.checkpoint_policies.nothing_saveable)

    table = np.linspace(0.0, 1.0, 512, dtype=np.float32)  # 2 KiB

    def step(unread, weight, inputs):
        del unread
        loss, grads = jax.value_and_grad(layer, argnums=(0, 1))(weight, inputs)
        return loss * jnp.sum(jnp.asarray(table)), grads

    compiled = jax.jit(step).trace(unread, weight, inputs).lower().compile()
    assert weight_gathers(compiled, entry_weights(compiled, [False, True, False])) == {
        "forward": 128, "backward": 128, "unknown": 0}
    unknown = weight_gathers(compiled, entry_weights(compiled, [None, None, None]))
    assert unknown is not None and unknown["forward"] == unknown["backward"] == 0 < unknown["unknown"]

    def weights(number: int, element: int | None) -> bool:
        del element
        return number in (0, 1, 3)

    gathered = gathered_weights(GATHERED, weights)
    assert gathered is not None
    assert [(each.bytes, each.runs, each.hidden) for each in gathered] == [
        (256, (1.0, 1.0), False), (128, (1.0, 1.0), False), (128, (1.0, 1.0), True), (128, (0.0, 1.0), False),
        (128, (3.0, 3.0), False)], gathered
    assert {each.groups for each in gathered} == {((0, 1),)}, gathered
    assert weight_gathers(GATHERED, weights) == {"forward": 896, "backward": 0, "unknown": 128}


def a_fused_attention_counts_the_pairs_its_mask_computes(window):
    """A causal kernel computes about half the scores, a sliding window fewer: the forward's two
    products and the backward's four count one multiply-add per pair it reaches, head and width, the
    model's work, and the hardware's adds the backward's recomputed `Q K^T`, which the kernel kept off
    memory (row 3948). On an H100 FlashAttention-3 counted the whole square of a causal call, twice its
    work."""
    batch, length, heads, width = 1, 256, 2, 128
    shape = jax.ShapeDtypeStruct((batch, length, heads, width), jnp.bfloat16)
    spans = {} if window is None else {"local_window_size": (window, 0)}

    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, implementation="cudnn", is_causal=True, **spans)

    def loss(q, k, v):
        return attend(q, k, v).astype(jnp.float32).sum()

    pairs = sum(min(row, length if window is None else window) + 1 for row in range(length))
    product = 2 * batch * heads * pairs * width
    forward = step_flops(jax.jit(attend).lower(shape, shape, shape).compile())
    both = step_flops(jax.jit(jax.grad(loss, argnums=(0, 1, 2))).lower(shape, shape, shape).compile())
    assert forward is not None and (forward.model, forward.hardware) == (2 * product, 2 * product)
    assert both is not None and (both.model, both.hardware) == ((2 + 4) * product, (2 + 4 + 1) * product)


def a_run_prepared_on_a_gpu_keeps_its_picks_where_the_policy_puts_them(tmp_path):
    """A run `prepare_process` readies with no directory of its own caches under the user's cache
    directory, and its GPU compile writes the autotuner's picks to this jaxlib's own directory there
    (`autotune_dir`), which its XLA_FLAGS name before the backend opens; JAX puts none of its own in
    the cache directory, whose picks would serve every jaxlib alike."""
    import subprocess
    import sys

    program = (
        "from dew.training import prepare_process\n"
        "prepare_process(multi_host=False)\n"
        "import jax, jax.numpy as jnp\n"
        "a = jnp.ones((512, 512), jnp.bfloat16)\n"
        "jax.jit(lambda x: jax.nn.relu(x @ x.T) @ x)(a).block_until_ready()\n"
        "print(jax.config.jax_compilation_cache_dir)\n"
    )
    env = {key: value for key, value in os.environ.items()
           if key not in ("XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE",
                          "DEW_XLA_CACHE_ROOT")}
    env.update(XLA_FLAGS="--xla_gpu_autotune_level=4", XDG_CACHE_HOME=str(tmp_path))
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    cache = pathlib.Path(done.stdout.strip().splitlines()[-1])
    assert cache.is_relative_to(tmp_path)
    picks = pathlib.Path(autotune_dir(str(cache)))
    assert any(path.is_file() for path in picks.rglob("*"))
    assert not (cache / "xla_gpu_per_fusion_autotune_cache_dir").exists()
