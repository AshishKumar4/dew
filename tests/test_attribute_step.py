"""tools/attribute_step.py: where a profiled step's device time goes, by part and kind.

A profile can attribute one operation through the XProf table, another only through
its kernels. Exercise both sources with the HLO each capture needs.
"""

import json

import pytest
from generation_support import RIME_LAUNCHES
from jax.profiler import ProfileData
from tool_support import load

attribute = load("attribute_step")

ADD = """%add (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}
"""
"""A reduction's adder, which a module's every reduce calls: XLA's parser reads a module whole, each
computation it calls defined."""

MODULE = """HloModule jit_step

ENTRY %main.1 {
  %p0 = bf16[8,3072,8,256]{3,2,1,0} parameter(0)
  %bitcast.remat.237 = bf16[1024,4096]{1,0} parameter(1)
  %bitcast.2097.0 = bf16[4096,3584]{1,0} parameter(2)
  %custom-call.1589 = (bf16[1024,3584]{1,0}, s8[4194304]{0}) custom-call(%bitcast.remat.237, \
%bitcast.2097.0), custom_call_target="__cublas$lt$matmul"
  ROOT %copy.5 = bf16[8,3072,8,256]{2,3,1,0} copy(%p0)
}
"""

TRACED = ('metadata={op_name="jit(step)/transpose(jvp(MultimodalTransformer.hidden_states))/'
          'language_model.hidden_states/layers_3/input_layernorm/OP" '
          'source_file="/root/dew/src/dew/nn/attention.py" source_line=292}')
NAMELESS = "\n".join([
    "HloModule jit_step",
    "",
    *ADD.splitlines(),
    "",
    "%fused_norm.4 (param_0: f32[8,3072,1024]) -> (f32[8,3072], f32[8,3072,1024]) {",
    "  %param_0 = f32[8,3072,1024]{2,1,0} parameter(0)",
    "  %multiply.9 = f32[8,3072,1024]{2,1,0} multiply(%param_0, %param_0), " + TRACED.replace("OP", "mul"),
    "  %constant.1 = f32[] constant(0)",
    "  %reduce.2 = f32[8,3072]{1,0} reduce(%multiply.9, %constant.1), dimensions={2}, to_apply=%add, "
    + TRACED.replace("OP", "reduce_sum"),
    "  ROOT %tuple.1 = (f32[8,3072]{1,0}, f32[8,3072,1024]{2,1,0}) tuple(%reduce.2, %multiply.9)",
    "}",
    "",
    "ENTRY %main.2 (p0: f32[8,3072,1024]) -> (f32[8,3072], f32[8,3072,1024]) {",
    "  %p0 = f32[8,3072,1024]{2,1,0} parameter(0)",
    "  ROOT %input_reduce_fusion.4 = (f32[8,3072]{1,0}, f32[8,3072,1024]{2,1,0}) fusion(%p0), kind=kInput, "
    "calls=%fused_norm.4",
    "}",
    "",
])


COLUMNS = ["program_id", "category", "hlo_op_name", "hlo_op_expression", "tf_op_name", "occurrences",
           "total_self_time", "source_info"]
"""XProf's hlo_stats columns every capture here reports, in its order."""


def captured(tmp_path, cells, peak: float = 1e6):
    """Write or replace the XProf tables without changing the kernel timeline."""
    reports = tmp_path / "profile" / "capture-a" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "hlo_stats.json").write_text(json.dumps([{
        "cols": [{"id": name} for name in COLUMNS],
        "rows": [{"c": [{"v": value} for value in values]} for values in cells]}]))
    (reports / "roofline_model.json").write_text(json.dumps({"p": {"peak_flop_rate": peak}}))


def traced(tmp_path, kernels):
    """The capture's trace beside its reports, as JAX writes it (plugins/profile/<run>/<host>.xplane.pb):
    `kernels`, each (stream, name, start ms, end ms, program id or None for a transfer no program
    launches, and optionally the HLO op it ran), on one GPU's plane, its events carrying XLA's program_id
    and hlo_op stats."""
    names = sorted({kernel[1] for kernel in kernels})
    lines = []

    def stats(program, op) -> str:
        found = "" if program is None else f" stats {{ metadata_id: 1 int64_value: {program} }}"
        return found + ("" if op is None else f' stats {{ metadata_id: 2 str_value: "{op}" }}')

    for number, stream in enumerate(sorted({kernel[0] for kernel in kernels}), 1):
        events = "".join(
            f"events {{ metadata_id: {names.index(name) + 1} offset_ps: {round(start * 1e9)} "
            f"duration_ps: {round((end - start) * 1e9)}{stats(program, op)} }} "
            for each, name, start, end, program, op in ((*kernel, None)[:6] for kernel in kernels)
            if each == stream)
        lines.append(f'lines {{ id: {number} name: "{stream}" timestamp_ns: 0 {events}}}')
    metadata = "".join(f'event_metadata {{ key: {index} value {{ id: {index} name: "{name}" }} }} '
                       for index, name in enumerate(names, 1))
    text = (f'planes {{ id: 1 name: "/device:GPU:0" {" ".join(lines)} {metadata}'
            'stat_metadata { key: 1 value { id: 1 name: "program_id" } } '
            'stat_metadata { key: 2 value { id: 2 name: "hlo_op" } } }')
    run = tmp_path / "profile" / "capture-a" / "plugins" / "profile" / "run"
    run.mkdir(parents=True)
    (run / "host.xplane.pb").write_bytes(ProfileData.text_proto_to_serialized_xspace(text))


BENCHMARK = {"model_flops_per_step": 2.5e11, "device": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
GEMM = "%custom-call.1589 = (bf16[1024,3584]{1,0}, s8[4194304]{0}) custom-call()"


def attributed(tmp_path, module=None, *, program=15, entry=None) -> dict:
    """Run the tool against a capture and any matching module and benchmark entry."""
    out = tmp_path / "attribution.json"
    command = ["--trace", str(tmp_path / "profile"), "--out", str(out)]
    if module is not None:
        dump = tmp_path / "hlo"
        dump.mkdir(exist_ok=True)
        (dump / f"module_{program:04d}.jit_step.sm_8.0_gpu_after_optimizations.txt").write_text(module)
        command.extend(("--hlo", str(dump)))
    if entry is not None:
        path = tmp_path / "entry.json"
        path.write_text(json.dumps(entry))
        command.extend(("--entry", str(path)))
    assert attribute.main(command) == 0
    return json.loads(out.read_text())["time"]


def nameless(tmp_path, module=NAMELESS, source=""):
    fusion = ("%input_reduce_fusion.4 = (f32[8,3072]{1,0}, f32[8,3072,1024]{2,1,0}) "
              "fusion(f32[8,3072,1024]{2,1,0} %p0)")
    captured(tmp_path, [("15", "input fusion", "input_reduce_fusion.4", fusion, "", "1", 2000.0, source)],
             311869.0)
    return attributed(tmp_path, module)


def test_a_nameless_fusion_is_attributed_by_the_ops_it_fuses(tmp_path):
    """A multi-output fusion takes the part and direction of the operators it fuses."""
    time = nameless(tmp_path)
    assert time["by_part_kind_ms"] == {"norm": {"reduce": 2.0}}
    assert time["by_part_ms"] == {"norm": {"backward": 2.0}}
    # Its name and source its fused ops', so the op is found in the model's code from the split alone.
    [record] = time["top_ops"]
    assert "layers_3/input_layernorm" in record["framework"], record
    assert record["source"] == "dew/nn/attention.py:292", record


def test_a_nameless_fusions_name_and_frame_are_one_fused_ops_together(tmp_path):
    """The name and frame a nameless fusion is reported by are one of its fused ops' together, whatever
    frame XProf's row states beside them (another op's), each whole where it holds a space."""
    elsewhere = "<div class='source-info' title='/root/dew/src/dew/nn/mlp.py:7'>mlp.py:7</div>"
    spaced = NAMELESS.replace("input_layernorm/", "gate mixer/").replace("/root/dew/",
                                                                         "/root/my project/dew/")
    time = nameless(tmp_path, spaced, elsewhere)
    [record] = time["top_ops"]
    assert record["framework"].endswith("layers_3/gate mixer/mul"), record
    assert record["source"] == "dew/nn/attention.py:292", record


UPDATE = "\n".join([
    "HloModule jit_step",
    "",
    "%fused_update.7 (param_0: f32[1024], param_1: f32[1024], param_2: f32[1024]) -> bf16[1024] {",
    "  %param_0 = f32[1024]{0} parameter(0)",
    "  %param_1 = f32[1024]{0} parameter(1)",
    "  %param_2 = f32[1024]{0} parameter(2)",
    "  %divide.3 = f32[1024]{0} divide(%param_1, %param_2)",
    "  %subtract.4 = f32[1024]{0} subtract(%param_0, %divide.3)",
    "  ROOT %convert.5 = bf16[1024]{0} convert(%subtract.4), "
    "metadata={op_name=\"jit(step)/convert_element_type\" "
    "source_file=\"/root/dew/src/dew/training/narrow.py\" source_line=94}",
    "}",
    "",
    "ENTRY %main.3 (w: f32[1024], mu: f32[1024], nu: f32[1024]) -> bf16[1024] {",
    "  %w = f32[1024]{0} parameter(0), metadata={op_name=\"current.variables['params']['w']\"}",
    "  %mu = f32[1024]{0} parameter(1), metadata={op_name=\"current.opt_state[0].mu['w']\"}",
    "  %nu = f32[1024]{0} parameter(2), metadata={op_name=\"current.opt_state[0].nu['w']\"}",
    "  %bitcast.6 = f32[1024]{0} bitcast(%nu)",
    "  ROOT %loop_convert_fusion.7 = bf16[1024]{0} fusion(%w, %mu, %bitcast.6), kind=kLoop, "
    "calls=%fused_update.7, metadata={op_name=\"jit(step)/convert_element_type\" "
    "source_file=\"/root/dew/src/dew/training/narrow.py\" source_line=94}",
    "}",
    "",
])


def test_a_fusion_that_reads_optimizer_state_is_the_optimizers(tmp_path):
    """AdamW's update of a leaf is one fusion, named by its root, the parameter narrowed for
    the next step's compute (otherwise counted as "other"): the moments it reads say it is the
    optimizer's."""
    fusion = ("%loop_convert_fusion.7 = bf16[1024]{0} fusion(f32[1024]{0} %w, f32[1024]{0} %mu, "
              "f32[1024]{0} %bitcast.6)")
    captured(tmp_path, [("3", "loop fusion", "loop_convert_fusion.7", fusion,
                         "jit(step)/convert_element_type", "1", 3000.0, "src/dew/training/narrow.py:94")],
             311869.0)
    time = attributed(tmp_path, UPDATE, program=3)
    assert time["by_part_kind_ms"] == {"optimizer": {"elementwise": 3.0}}
    # A capture with no accelerator timeline (no trace here) says so: its device time is unknown, not 0.
    assert time["device_busy_ms_per_step"] is None and time["op_self_time_ms_per_step"] == 3.0


def test_the_peak_is_dews_dense_bf16_figure_for_a_named_device(tmp_path):
    """XProf's roofline gives an RTX PRO 6000 a 3,742 TFLOP/s peak, a sparse low-precision figure:
    every MFU field reads Dew's dense bf16 table where the entry names the device, and none is
    written where it does not, XProf's figure kept beside for reference."""
    gemm = "%custom-call.1 = bf16[8,8]{1,0} custom-call()"
    captured(tmp_path, [("15", "custom-call", "custom-call.1", gemm, "jit(step)/dot_general", "1", 1000.0,
                         "")], 3742430.0)
    traced(tmp_path, [("Stream #14(Compute)", "cublas_gemm", 0, 1, 15)])
    time = attributed(tmp_path, entry=BENCHMARK)
    assert time["peak_gflops"] == 500e3
    assert time["mfu_bf16_of_device_time"] == 0.5
    # An expression with only the output type cannot establish input precision.
    assert time["mfu_mixed_of_device_time"] is None
    assert time["bf16_equiv_throughput_tflops"] == 250.0
    time = attributed(tmp_path, entry={"model_flops_per_step": 2.5e11})
    assert time["xprof_peak_gflops"] == 3742430.0
    assert (time["peak_gflops"], time["mfu_bf16_of_device_time"], time["mfu_mixed_of_device_time"],
            time["gemm_lost_ms"], time["gemm_fraction_of_peak"]) == (None, None, None, None, None)
    assert time["device_busy_ms_per_step"] == 1.0

    # The original BF16 utilization also holds under mixed accounting when both inputs are known.
    captured(tmp_path, [("15", "custom-call", "custom-call.1589", GEMM, "", "1", 1000.0, "")])
    work = 2 * 1024 * 4096 * 3584
    config = {"gemm_backend_config": {"dot_dimension_numbers": {"lhs_contracting_dimensions": ["1"]}}}
    module = MODULE.replace('custom_call_target="__cublas$lt$matmul"',
                            'custom_call_target="__cublas$lt$matmul", backend_config=' + json.dumps(config))
    time = attributed(tmp_path, module, entry={**BENCHMARK, "model_flops_per_step": work})
    assert time["mfu_mixed_of_device_time"] == time["mfu_bf16_of_device_time"] == round(work / 5e11, 4)


@RIME_LAUNCHES
def test_a_step_with_native_scaled_products_charges_each_issues_own_peak(tmp_path):
    """The products have identical BF16 outputs. Their plans select different tensor arithmetic."""
    import jax
    import jax.numpy as jnp
    from kernel_compile import lowered_for

    from dew._rime import composites
    from dew.nn.kernels.generation import gpu_target
    from dew.telemetry.instrumentation import hlo_instructions

    width = 2048
    source = jax.ShapeDtypeStruct((width, width), jnp.bfloat16)
    mx = jax.eval_shape(lambda x: composites.block_quantize(x, format="mxfp8"), source)
    nv = jax.eval_shape(lambda x: composites.block_quantize(x, format="nvfp4", tensor_scale=1.0), source)

    def products(a, b, c, d):
        return (composites.gemm(a[0], b[0], a[1], b[1], scale_mode="mxfp8", output_dtype=jnp.bfloat16),
                composites.gemm(c[0], d[0], c[1], d[1], scale_mode="nvfp4", output_dtype=jnp.bfloat16))

    program = lowered_for(products, (mx, mx, nv, nv), "sm103").compile()
    calls = [name for name, op in hlo_instructions(program).items() if op.target == "__rime$kernel"]
    captured(tmp_path, [("15", "custom-call", name, "", "", "1", 10.0, "") for name in calls])
    traced(tmp_path, [("Stream #1", name, i / 100, (i + 1) / 100, 15, name) for i, name in enumerate(calls)])
    work = 2 * width ** 3
    target = gpu_target("sm103")
    report = attributed(tmp_path, program.as_text(), entry={"device": target.device_kind,
                                                           "model_flops_per_step": 2 * work})
    assert report["by_kind_ms"]["gemm"] == 0.02
    assert report["fp8_gemm_flops_per_step"] == report["nvfp4_gemm_flops_per_step"] == work
    launches = {record["precision"]: record for record in report["gemms_by_lost_time"]}
    prices = {mode: work / target.peaks[mode] for mode in ("fp8", "nvfp4")}
    for mode, seconds in prices.items():
        assert launches[mode]["fraction_of_peak"] == round(seconds / 1e-5, 3)
    assert report["mfu_mixed_of_device_time"] == round(sum(prices.values()) / 2e-5, 4)


@RIME_LAUNCHES
def test_the_row_capacity_of_a_grouped_product_is_not_its_measured_work(tmp_path):
    """Unrouted rows contribute no work. The plan can only state an upper bound."""
    import jax
    import jax.numpy as jnp
    from kernel_compile import lowered_for

    from dew._rime import composites
    from dew.telemetry.instrumentation import hlo_instructions

    rows = jax.ShapeDtypeStruct((4096, 256), jnp.bfloat16)
    offsets = jax.ShapeDtypeStruct((5,), jnp.int32)
    program = lowered_for(composites.grouped_tgmm, (rows, rows, offsets), "sm103").compile()
    ops = hlo_instructions(program)
    calls = [name for name, op in ops.items() if op.target == "__rime$kernel" and op.bounded]
    assert calls
    captured(tmp_path, [("15", "custom-call", name, "", "", "1", 10.0, "") for name in calls])
    report = attributed(tmp_path, program.as_text(), entry=BENCHMARK)
    assert report["gemm_fraction_of_peak"] is None and report["gemm_lost_ms"] is None
    assert not report["gemms_by_lost_time"]
    assert all(op["kind"] == "gemm" and op["gflops"] is None for op in report["top_ops"])


def test_the_step_program_is_the_one_the_device_timeline_spent_most_on(tmp_path):
    """The step is the program whose kernels took the device's time, though XProf's table, which attributes
    a step under command buffers in part, sums more self time to a bookkeeping program (a decision trainer's,
    row 15703): the split is the step's. Where the table holds no row of that step and its kernels name no
    op, their time is the split's, unattributed, and what reads the GEMMs whole unknown (row 15731)."""
    gemm = "%custom-call.1 = bf16[8,8]{1,0} custom-call()"
    step = ("15", "custom-call", "custom-call.1", gemm, "jit(step)/dot_general", "1", 400.0, "")
    bookkeeping = ("99", "fusion", "fusion.1", "%fusion.1 = f32[] fusion()", "jit(bookkeep)/add", "1", 900.0,
                   "")
    captured(tmp_path, [step, bookkeeping])
    traced(tmp_path, [("Stream #14(Compute)", "cublas_gemm", 0, 3, 15),
                      ("Stream #14(Compute)", "add", 3, 3.1, 99)])
    time = attributed(tmp_path)
    assert time["step_program"] == "15" and time["device_busy_ms_per_step"] == 3.0, time
    assert time["by_kind_ms"], time
    captured(tmp_path, [bookkeeping])
    time = attributed(tmp_path)
    assert time["step_program"] == "15" and time["by_kind_ms"] == {"unattributed": 3.0}, time
    assert (time["gemm_fraction_of_peak"], time["gemm_lost_ms"]) == (None, None), time


def test_a_step_xprofs_table_holds_no_row_of_is_split_from_its_own_kernels(tmp_path):
    """A decision trainer's step under command buffers has no row of XProf's table, which sums its time to
    other programs; its kernels on the timeline name the HLO op each ran (XLA's hlo_op stat), so its split
    is theirs, each op's kind its dumped instruction's: its cuBLAS GEMM a GEMM, an op the dump does not hold
    and kernels naming no op unattributed, each counted in the step's time (row 15713, 15731). The stream
    tells each op's time and not its calls: a GEMM that launches two kernels a call is no two calls, so no
    rate is read off it, and what reads the GEMMs whole (their loss, fraction of peak, FP8 share) is
    unknown; its traffic too (row 15732)."""
    traced(tmp_path, [("Stream #14(Compute)", "gemm_kernel", 0, 1, 15, "custom-call.1589"),
                      ("Stream #14(Compute)", "gemm_reduce", 1, 2, 15, "custom-call.1589"),
                      ("Stream #14(Compute)", "loop_add", 2, 2.5, 15, "fusion.999"),
                      ("Stream #14(Compute)", "memset", 2.5, 2.75, 15),
                      ("Stream #14(Compute)", "gemm_kernel", 3, 3.1, 99, "custom-call.1589")])
    captured(tmp_path, [("99", "custom-call", "custom-call.1589", GEMM, "jit(bookkeep)/dot_general", "10",
                         900.0, "")])
    time = attributed(tmp_path, MODULE, entry=BENCHMARK)
    assert time["step_program"] == "15" and time["by_kind_ms"] == {"gemm": 2.0, "unattributed": 0.75}, time
    assert time["op_self_time_ms_per_step"] == 2.75, time
    [gemm_op] = [record for record in time["top_ops"] if record["kind"] == "gemm"]
    assert (gemm_op["gflops"], gemm_op["hbm_mib"], time["gemms_by_lost_time"]) == (None, None, []), gemm_op
    assert (time["gemm_fraction_of_peak"], time["gemm_lost_ms"], time["fp8_gemm_flops_per_step"],
            time["mfu_mixed_of_device_time"]) == (None, None, None, None), time
    assert time["mfu_bf16_of_device_time"] is not None, time


def test_a_step_xprofs_table_holds_some_ops_of_is_split_with_its_other_ops_kernels(tmp_path):
    """Where XProf's table holds a row of one op the step's kernels ran and none of another (a step under
    command buffers in part), the other's time is its kernels', so the split is the step's whole, and what
    reads the GEMMs whole (their loss, fraction of peak, FP8 share) is unknown: the table's one GEMM is no
    reading of all of them (row 15831). A table holding every op the kernels name keeps its own reading."""
    reported = ("15", "custom-call", "custom-call.1589", GEMM, "jit(step)/dot_general", "10", 2000.0, "")
    traced(tmp_path, [("Stream #14(Compute)", "gemm_kernel", 0, 2, 15, "custom-call.1589"),
                      ("Stream #14(Compute)", "loop_add", 2, 2.5, 15, "fusion.999")])
    captured(tmp_path, [reported])
    time = attributed(tmp_path, MODULE, entry=BENCHMARK)
    assert time["by_kind_ms"] == {"gemm": 2.0, "unattributed": 0.5}, time
    assert (time["gemm_fraction_of_peak"], time["gemm_lost_ms"], time["fp8_gemm_flops_per_step"],
            time["mfu_mixed_of_device_time"]) == (None, None, None, None), time
    added = ("15", "loop fusion", "fusion.999", "%fusion.999 = f32[] fusion()", "jit(step)/add", "10", 500.0,
             "")
    captured(tmp_path, [reported, added])
    time = attributed(tmp_path, MODULE, entry=BENCHMARK)
    assert time["gemm_fraction_of_peak"] is not None and time["fp8_gemm_flops_per_step"] is not None, time


@pytest.mark.gpu(reason="a profiled case reads its device timeline, which a CPU trace holds none of")
def test_a_profiled_benchmark_case_writes_the_reports_attribute_step_reads(tmp_path):
    """tools/benchmark_step.py's `--profile-dir` captures the case's steps as a `dew.Profiler` capture with
    its reports, the `reports/hlo_stats.json` this tool reads (`--trace`, `capture_of`), beside the trace
    the benchmark's timeline reads; on one device, as a person runs it. In the GPU tier its step is compiled
    in the part's prepare, on the node's CPU for its GPU (the tool's `--compile-ahead`, under the tier's
    store), and its run loads it (`--ahead`): the GPU compiles none of it (row 7888)."""
    import os
    import subprocess
    import sys

    from lane_environment import outside_suite
    from test_benchmark_step import SMOKE_CASE, peak_row
    from tier_wire import TRUTHS, preparing
    from tool_support import REPO_ROOT

    ahead = os.path.join(os.environ[TRUTHS], "profiled-benchmark-case") if TRUTHS in os.environ else None
    if preparing():
        import model_flows

        node = model_flows.node_target()
        tool = str(REPO_ROOT / "tools/benchmark_step.py")
        done = subprocess.run([sys.executable, tool, *SMOKE_CASE, "--compile-ahead", ahead,
                               "--generation", node.generation,
                               "--capacity-gib", str(node.memory // 2**30)],
                              env={**outside_suite(os.environ), "JAX_PLATFORMS": "cpu",
                                   "PYTHONPATH": str(REPO_ROOT / "src")},
                              capture_output=True, text=True, timeout=900)
        assert done.returncode == 0, done.stderr[-4000:]
        return
    peak_row(tmp_path, "cuda", "--profile-dir", str(tmp_path / "traces"), "--profile-steps", "1",
             *(("--ahead", ahead) if ahead is not None else ()))
    (case,) = (tmp_path / "traces").iterdir()
    assert (attribute.capture_of(case) / "reports" / "hlo_stats.json").is_file()
