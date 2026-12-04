"""Throughput accounting, the FLOP count and the profiler hook.

None of the performance work is evaluable without these numbers, so they get
the same treatment as the training maths.
"""

import itertools
import json
import os
import pathlib
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, TimingRegression as Regression, batches as batches
from jax.sharding import NamedSharding, PartitionSpec as P
from recording import RecordingTracker

from dew._cache import autotune_dir
from dew.data.dataset import Loader
from dew.telemetry.instrumentation import StepFlops, hlo_flops, step_flops
from dew.training import Trainer
from dew.training.interval import Interval

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


def make_trainer(**kwargs):
    return Trainer(Regression(), optax.adam(1e-3), key=jax.random.key(0), **kwargs)


# --------------------------------------------------------------------------
# What the FLOP count counts
# --------------------------------------------------------------------------


def _cudnn_attention(config: str) -> str:
    """A module of one cuDNN fused attention forward over `[1, 256, 2, 128]` query, key and value, its backend
    config `config`."""
    return f"""HloModule step

ENTRY %main () -> f32[] {{
  %q = bf16[1,256,2,128]{{3,2,1,0}} parameter(0)
  %k = bf16[1,256,2,128]{{3,2,1,0}} parameter(1)
  %v = bf16[1,256,2,128]{{3,2,1,0}} parameter(2)
  %attention = (bf16[1,2,256,128]{{3,1,2,0}}, u8[0]{{0}}) custom-call(%q, %k, %v), \
custom_call_target="__cudnn$fmhaSoftmax", backend_config={config}
  ROOT %zero = f32[] constant(0)
}}
"""


@pytest.mark.parametrize("spaced", [False, True], ids=["as written", "as an executable states it"])
@pytest.mark.parametrize("window", [None, 64])
def test_a_cudnn_attention_counts_the_pairs_its_stated_mask_computes(window, spaced):
    """cuDNN's fused attention states its mask in its JSON backend config, `mask_type` and a
    `sliding_window_length` of the window's left side and the query's own key: a causal call counts the
    keys up to each query, a windowed one those within its window, whether its JSON is compact, as a module
    is written, or spaced, as XLA prints the proto an executable's module holds (`ProtoToHumanReadableJson`;
    an A100's and a GH200's causal calls counted their whole square, row 5256)."""
    length = 256
    stated = {"cudnn_fmha_backend_config": {"mask_type": "CAUSAL",
                                            "sliding_window_length": 0 if window is None else window + 1}}
    config = json.dumps(stated, indent=1 if spaced else None, separators=None if spaced else (",", ":"))
    counted = hlo_flops(_cudnn_attention(config))
    pairs = sum(min(row, length if window is None else window) + 1 for row in range(length))
    product = 2 * 2 * pairs * 128
    assert counted is not None and (counted.model, counted.hardware) == (2 * product, 2 * product)


BOUNDED_KERNEL = """HloModule step

ENTRY %main (p0: f32[8,16]) -> (f32[8,16], f32[8,16]) {
  %p0 = f32[8,16]{1,0} parameter(0)
  %bounded = f32[8,16]{1,0} custom-call(%p0), custom_call_target="tpu_custom_call", \
backend_config="{\\"custom_call_config\\": {\\"cost_estimate\\": {\\"flops\\": 3000}}}", \
frontend_attributes={dew_bounded="1",dew_model_flops="2000"}
  %exact = f32[8,16]{1,0} custom-call(%p0), custom_call_target="tpu_custom_call", \
backend_config="{\\"custom_call_config\\": {\\"cost_estimate\\": {\\"flops\\": 1000}}}"
  ROOT %pair = (f32[8,16]{1,0}, f32[8,16]{1,0}) tuple(%bounded, %exact)
}
"""


def test_a_kernel_declaring_its_statement_the_most_makes_the_count_an_upper_bound():
    """A Pallas kernel that declares the work it states the most its data takes (`BOUNDED`: a grouped GEMM's,
    whose groups' sizes are data) is counted at that statement as a bound's (`StepFlops.bounded`, its
    hardware's), its model's share as declared, beside a kernel stating its work exactly: the step's
    utilizations named upper bounds (row 14274)."""
    flops = hlo_flops(BOUNDED_KERNEL)
    assert (flops.model, flops.hardware, flops.bounded) == (3000.0, 4000.0, 3000.0)
    assert flops.bound == "_upper_bound"


def test_each_bounds_logged_utilization_reads_back_with_its_bound():
    """A utilization the trainer logs under the name its count's bound gives it (`StepFlops.utilizations`:
    train/hfu_upper_bound where a loop was counted at its stated bound) is read back, value and bound alike,
    by the one reader of logged utilizations (`logged_utilization`, the profile report's), for every bound;
    an interval that logged none reads none (train 1025's F3: the report read train/hfu alone, so a bounded
    step's HFU was None)."""
    from dew.telemetry.instrumentation import BOUND_MARKS, logged_utilization

    for unsized, bounded in itertools.product((0.0, 1.0), repeat=2):
        flops = StepFlops(1.0, 2.0, unsized, bounded)
        logged = flops.utilizations(1, 1.0, peak=1.0)
        assert logged_utilization(logged, "hfu") == (2.0, flops.bound)
        assert logged_utilization(logged, "hlo_flops_util") == (1.0, flops.bound)
    assert {StepFlops(1.0, 2.0, unsized, bounded).bound
            for unsized, bounded in itertools.product((0.0, 1.0), repeat=2)} == set(BOUND_MARKS)
    assert logged_utilization({"train/mfu": 0.5}, "hfu") is None


class Pending(np.ndarray):
    """A step's loss the test says is computed or not (`is_ready`), as one on the devices says."""

    finished = False

    def is_ready(self) -> bool:
        return self.finished


def test_a_log_its_reader_reads_late_ends_where_the_loop_saw_its_step_done():
    """A log whose step had not finished at its take ends its interval where the loop first saw the step
    done as it stepped (`Interval.seen`), not where a reader that runs late reads it: read after the loop
    took the next log, whose step was done at its take, it leaves that next interval its own seconds and
    rates, which a read's own clock would leave none (row 2786: a loaded process's last tick logged no
    `train/step_time_ms`, and a test gated on each tick's waited on one that never came)."""
    interval = Interval(last_log_time=time.time(), last_saved=None)
    first, second = (np.asarray(1.0).view(Pending) for _ in range(2))

    def take(step, loss):
        return interval.take(step, loss, {}, np.asarray(a=True), (None, None), {}, {})

    early = take(1, first)
    first.finished = True
    time.sleep(0.05)
    interval.seen()
    seen = time.time()
    time.sleep(0.05)
    second.finished = True
    late = take(2, second)
    time.sleep(0.05)
    # The reader reads the first log only now, after the loop took the second.
    _, _, done = early.read(None, None)
    _, elapsed, _ = late.read(None, done)
    assert done <= seen and elapsed >= 0.05
    # A step found done at its take notes every watched step before it, though the earlier one has not yet
    # said so, no later than itself.
    fourth, fifth = (np.asarray(1.0).view(Pending) for _ in range(2))
    pending = take(4, fourth)
    fifth.finished = True
    found = take(5, fifth)
    _, _, before = pending.read(None, done)
    assert found.done is not None and before <= found.done
    found.read(None, before)
    # A step the loop notes done after its log was read is noted for no log: nothing waits on it.
    third = np.asarray(1.0).view(Pending)
    take(6, third).read(None, done)
    third.finished = True
    interval.seen()
    assert not interval.finished and not interval.watched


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


@pytest.mark.mesh(devices=2)
def test_a_gather_of_a_batchs_input_counts_in_no_weights_gathers():
    """A step's arguments a weight, an input it gathers whole before its product, and an argument it never
    reads (JAX prunes it, the entry's parameters numbered past it), its loss and gradients taken under a remat
    that saves nothing: the weight's 128 bytes gathered in its forward and again in its backward's
    recompute; the input's gathers, of an argument as directly as the weight's, are a batch's and count in
    neither (train 1581's F1: every argument was read as a weight). Read with the arguments' origins
    unknown, the weight's gathers are unread, never none."""
    from dew.telemetry.instrumentation import entry_weights, weight_gathers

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

    def step(unread, weight, inputs):
        del unread
        return jax.value_and_grad(layer, argnums=(0, 1))(weight, inputs)

    compiled = jax.jit(step).trace(unread, weight, inputs).lower().compile()
    assert weight_gathers(compiled, entry_weights(compiled, [False, True, False])) == {
        "forward": 128, "backward": 128, "unknown": 0}
    unknown = weight_gathers(compiled, entry_weights(compiled, [None, None, None]))
    assert unknown is not None and unknown["forward"] == unknown["backward"] == 0 < unknown["unknown"]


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
           if key not in ("XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE")}
    env.update(XLA_FLAGS="--xla_gpu_autotune_level=4", XDG_CACHE_HOME=str(tmp_path))
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    cache = pathlib.Path(done.stdout.strip().splitlines()[-1])
    assert cache.is_relative_to(tmp_path)
    picks = pathlib.Path(autotune_dir(str(cache)))
    assert any(path.is_file() for path in picks.rglob("*"))
    assert not (cache / "xla_gpu_per_fusion_autotune_cache_dir").exists()
