"""A run's and a block's kernel choices (`dew.kernels.Kernels`): one field an op, each holding exactly the
kernels that op's selectors serve and a site's own kernels, so a command line offers every kernel and no
other (api03), and a block naming them runs them."""

import dataclasses
import typing

from dew import kernels
from dew.nn.kernels import generation


def test_the_kernels_type_names_every_choice_with_exactly_its_kernels():
    """The CLI and programmatic overrides must dispatch every selector and site choice."""
    from tools import kernel_choices

    served = kernel_choices.served()
    text = kernel_choices.MODULE.read_text()
    first, last = kernel_choices.block(text)
    generated = kernel_choices.rendered(served, kernel_choices.keyword_only_now())
    assert text.splitlines()[first:last + 1] == generated
    hints = typing.get_type_hints(kernels.Kernels)
    offered = {field.name: frozenset(value for member in typing.get_args(hints[field.name])
                                     for value in typing.get_args(member))
               for field in dataclasses.fields(kernels.Kernels)}
    assert set(offered) == set(generation.CHOICES) and offered == served
    for name, choices in offered.items():
        choice = generation.Choice(name)
        original = generation.kernel_named(choice)
        for value in choices:
            with kernels.use(kernels.Kernels(**{name: value})):
                assert generation.kernel_named(choice) == value
        assert generation.kernel_named(choice) == original


def test_an_ops_bound_call_is_stated_by_its_choice_whatever_its_declared_cells_hold():
    """An op's call bound to its named choice (`selection.Op.bound`, a pullback run outside its forward's
    scope) holds that choice and its kernel's name alone, what it reads: an identity states it (a marked
    span's key, `dew._stated`) whatever the op's declared cells hold, one no statement holds among them, where
    it walked every cell at each span (the grouped GEMM's 0.26 s a span: 29 of a ternary product's 53 s, and
    143 of a wide MLP contract's 167 s). The selective scan's selector, given cells declaring its portable
    kernel on an H100, one keyed by a kind no statement holds."""
    from dew._stated import stated
    from dew.nn.kernels.recurrence_selective import SELECTIVE

    cell = (SELECTIVE.kernels[-1], "a receipt")
    op = dataclasses.replace(SELECTIVE, declared={("sm90", "forward"): cell, ("sm90", object()): cell})

    def doubled(x):
        return 2 * x

    with generation.chosen(selective_scan="xla"):
        bound, plain = op.bound(doubled), SELECTIVE.bound(doubled)
    assert bound is not doubled
    assert stated(bound, "an op's bound call") == stated(plain, "its op's own bound call")


def test_a_routes_decision_builds_what_its_kernels_build_once_a_call_once():
    """A route asked outside a kernel's own call (a backward's kept launch, a fused region's analysis) is a
    call's making: what its kernels' requirements build once a call (a launch's description, its tiles'
    verdicts) is built once however many of them ask, where each asking built it again (a GH200 dense
    product's route described its launch 119,000 times, 39 s of a cold trace)."""
    import collections

    from dew.nn.kernels import selection, tuning

    built: collections.Counter[str] = collections.Counter()
    described = object()

    def holds(case: str) -> bool:
        def build() -> str:
            built[case] += 1
            return case

        return all(tuning.once_a_call(described, ("described",), build) == case for _ in range(3))

    kernels = (selection.Kernel("first", (selection.Requirement("first takes it", holds,
                                                                row=generation.INHERENT),)),)
    taken = selection.decided(selection.Op(generation.Choice("grouped_matmul"), kernels), "call")
    assert taken.kernel == "first" and built == {"call": 1}, (taken, built)


def test_a_selector_asks_each_kernel_once_and_none_past_the_one_taking_the_call():
    """A measured winner can avoid planning every other arm. A rejected one is asked once."""
    import collections

    from dew.nn.kernels import selection

    asked: collections.Counter[str] = collections.Counter()

    @dataclasses.dataclass(frozen=True)
    class Call:
        taking: frozenset[str]
        cell: tuple[str, str] = ("sm80", "forward")

    def kernel(name: str, *, generic: bool = False) -> selection.Kernel:
        def holds(case: Call) -> bool:
            asked[name] += 1
            return name in case.taking

        return selection.Kernel(name, (selection.Requirement(f"{name} takes it", holds,
                                                             row=generation.INHERENT),), generic=generic)

    kernels = (kernel("first"), kernel("second"), kernel("third"), kernel("portable", generic=True))
    choice = generation.Choice("grouped_matmul")
    op = selection.Op(choice, kernels)
    taken = selection.decided(op, Call(frozenset({"second", "third", "portable"})))
    assert (taken.kernel, taken.preferred, taken.refusal) == ("second", "second", None)
    assert asked == {"first": 1, "second": 1}
    asked.clear()
    generic = selection.decided(op, Call(frozenset({"portable"})))
    assert (generic.kernel, generic.preferred) == ("portable", "first")
    assert generic.refusal is not None and generic.refusal.code == "first takes it"
    assert asked == {"first": 1, "second": 1, "third": 1, "portable": 1}
    asked.clear()
    declaring = {name: selection.Op(choice, kernels, declared={Call.cell: (declared, "a receipt")})
                 for name, declared in (("third", kernels[2]), ("first", kernels[0]))}
    measured = selection.decided(declaring["third"], Call(frozenset({"first", "second", "third"})))
    assert (measured.kernel, measured.preferred) == ("third", "first")
    assert measured.refusal is not None and measured.refusal.kind == "measured"
    assert asked == {"third": 1}
    asked.clear()
    passed = selection.decided(declaring["first"], Call(frozenset({"second"})))
    assert (passed.kernel, passed.preferred, passed.refusal) == ("second", "second", None)
    assert asked == {"first": 1, "second": 1}


def test_only_the_retained_selector_decisions_reach_the_diagnostics(caplog):
    """An isolated probe, a withdrawn trace and a draw must leave the eventual call observable."""
    import logging

    from dew.nn.kernels import selection

    attempted = selection.Kernel("fused", (selection.Requirement(
        "placement", lambda ready: ready, "split operands", generation.INHERENT, "handoff"),))
    fallback = selection.Kernel("apart", (), generic=True)
    op = selection.Op(generation.Choice.GATED_MLP, (attempted, fallback))
    with caplog.at_level(logging.INFO, logger=generation.__name__), generation.assumed("sm103"):
        with generation.routes() as retained:
            with generation.routes(alone=True) as probe:
                taken = selection.select(op, case=False)
            assert probe == [taken] and not retained
            marks = generation.route_marks()
            with generation.routes() as nested:
                generation.reported(probe)
            assert retained == nested == probe
            generation.withdrawn(marks)
            with generation.drawing():
                selection.select(op, case=False)
            assert not retained and not [r for r in caplog.records if r.name == generation.__name__]
            with kernels.use(gated_mlp="fused"):
                kept = selection.select(op, case=False)
                assert kept.kernel == "apart" and kept.forced == "fused"
        assert retained == [kept]
        assert len([r for r in caplog.records if r.name == generation.__name__]) == 1


def test_a_program_rime_compiles_runs_rime_and_jax_kernels_and_refuses_xla_kernel_languages():
    """Where Rime's PJRT plugin compiles the program, a selector runs Rime's composites or JAX's own
    operations, and a launch in one of XLA's kernel languages is refused before any of its requirements is
    asked, a generic one too; named, it raises. Where XLA compiles the program, all run."""
    import jax

    from dew.nn.kernels import selection

    class RimeDevice:
        """A device of Rime's PJRT plugin for CUDA as a call's placement reads it (`placed_platform`)."""

        platform = "rime_cuda"

    asked: list[str] = []

    def kernel(name: str, **flags: bool) -> selection.Kernel:
        def holds(_) -> bool:
            asked.append(name)
            return True
        takes = selection.Requirement("takes", holds, row=generation.INHERENT)
        return selection.Kernel(name, (takes,), **flags)

    choice = generation.Choice("grouped_matmul")
    mosaic, triton = kernel("mosaic"), kernel("vector", generic=True)
    rime, xla = kernel("rime", rime=True), kernel("xla", generic=True, portable=True)
    with jax.default_device(RimeDevice()):
        taken = selection.decided(selection.Op(choice, (mosaic, rime, xla)), "call")
        assert (taken.kernel, taken.refusal and taken.refusal.code) == ("rime", None) and asked == ["rime"]
        asked.clear()
        portable = selection.decided(selection.Op(choice, (mosaic, triton, xla)), "call")
        assert portable.kernel == "xla" and asked == ["xla"]
        asked.clear()
        # A Rime kernel stands in for the preferred launch before the portable kernels declared ahead of it.
        rime_last = kernel("rime", generic=True, rime=True)
        behind = selection.decided(selection.Op(choice, (mosaic, xla, rime_last)), "call")
        assert (behind.kernel, behind.preferred, behind.refusal.code) == ("rime", "mosaic", "compiler")
        asked.clear()
        try:
            selection.decided(selection.Op(choice, (mosaic, xla)), "call", "mosaic")
        except selection.KernelRefused as refused:
            assert refused.first.code == "compiler" and asked == []
        else:
            raise AssertionError("a named launch in an XLA kernel language ran where Rime compiles the "
                                 "program")
    compiled_by_xla = selection.decided(selection.Op(choice, (mosaic, rime, xla)), "a call XLA compiles")
    assert compiled_by_xla.kernel == "mosaic"


def test_a_call_on_rimes_plugin_reads_its_gpus_generation_and_fuses_on_rimes_gemm(monkeypatch):
    """A call placed on Rime's plugin in a process whose default backend is another reads its GPU's
    generation, as one on XLA's CUDA backend does; a GEMM's fused epilogue and prologue, which run in Rime's
    grouped GEMM, and an adapter's joined product, which runs the GEMM's own selection, are taken there.
    Where the process opened both CUDA lowerings, each platform's branch of a kernel's call chooses for its
    own compiler, whatever the call is placed on."""
    import jax
    import jax.numpy as jnp
    from jax._src import xla_bridge

    from dew.nn.kernels import fused_gemm, low_rank, selection

    class RimeDevice:
        """A device of Rime's PJRT plugin for CUDA, a B200, as a call's placement reads it."""

        platform = "rime_cuda"
        compute_capability = "10.0"

    with jax.default_device(RimeDevice()):
        assert generation.device_generation() == "sm100"
        for stage in (fused_gemm.EPILOGUE, fused_gemm.PROLOGUE):
            assert selection.decided(stage, fused_gemm.Tiling(())).kernel == "fused"
        adapter = low_rank.LowRankCase(quantized=False, dtype=jnp.dtype(jnp.bfloat16))
        assert selection.decided(low_rank.LOW_RANK, adapter).kernel == "fused"
    opened = dict.fromkeys(("cpu", "cuda", "rime_cuda"))
    monkeypatch.setattr(xla_bridge, "backends", lambda: opened)
    branches = generation.lowered_by_each(lambda: generation.xla_lowers())
    assert {platform: branch() for platform, branch in branches.items()} == {"cuda": True, "rime_cuda": False}
    with jax.default_device(RimeDevice()):
        assert branches["cuda"]() and not generation.xla_lowers()


def test_a_call_on_xlas_gpu_where_rimes_plugin_is_the_default_reads_its_gpus_generation(monkeypatch):
    """A process holding both CUDA backends, Rime's plugin its default, places a call on a device of XLA's
    CUDA backend: the call reads that GPU's generation, not its platform's name."""
    import jax

    class Client:
        platform_version = "cuda 13.4"

    class CudaDevice:
        """An H100 of XLA's CUDA backend, as a call's placement reads it."""

        platform = "gpu"
        compute_capability = "9.0"
        client = Client()

    monkeypatch.setattr(jax, "default_backend", lambda: "rime_cuda")
    with jax.default_device(CudaDevice()):
        assert generation.device_generation() == "sm90"


def test_a_call_on_a_gpu_the_process_runs_on_reads_its_generation_whatever_the_default(monkeypatch):
    """A process whose default backend is the host's CPU (`JAX_PLATFORMS=cpu,cuda`) places a call on a device
    of XLA's CUDA backend that it runs on: the call reads that GPU's generation, not its platform's name."""
    import jax

    class Client:
        platform_version = "cuda 13.4"
        runtime_type = "stream_executor"

    class CudaDevice:
        """An H100 of XLA's CUDA backend, as a call's placement reads it."""

        platform = "gpu"
        compute_capability = "9.0"
        client = Client()

    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    with jax.default_device(CudaDevice()):
        assert generation.device_generation() == "sm90"


def test_an_assumption_that_rimes_plugin_compiles_lowers_none_of_xlas_kernel_languages():
    """A step planned ahead for Rime's plugin (`assumed(..., rime=True)`) lowers for Rime's composites on its
    generation's GPU, and none of XLA's kernel languages, which an assumption for XLA lowers."""
    with generation.assumed("sm100"):
        assert generation.xla_lowers() and generation.lowering_platform() == "cuda"
        assert generation.lowering_capability() == (10, 0)
    with generation.assumed("sm100", rime=True):
        assert not generation.xla_lowers() and generation.lowering_platform() == "rime_cuda"
        assert generation.lowering_capability() is None and generation.rime_capability() == (10, 0)


def test_a_kernels_price_states_the_compiler_its_branch_lowers_for(monkeypatch):
    """Each CUDA lowering's branch (`generation.lowered_by_each`) prices its kernels for its own compiler: a
    price states which, so neither branch's kernels are priced and lowered afresh, and one's kept kernels are
    not the other's."""
    from jax._src import xla_bridge

    from dew.nn.kernels import options

    monkeypatch.setattr(xla_bridge, "backends", lambda: dict.fromkeys(("cpu", "cuda", "rime_cuda")))
    branches = generation.lowered_by_each(options.price_context)
    prices = {platform: branch() for platform, branch in branches.items()}
    assert None not in prices.values() and prices["cuda"] != prices["rime_cuda"], prices


def test_xla_choice_disables_stage5_without_dropping_other_rime_composites_or_xla_flags(monkeypatch):
    """Under `kernels.use(attention="xla")`, a mixed program with a selector-chosen Rime grouped GEMM beside
    plain XLA matmul disables only `RIME_FUSION_PASS` so explicit `rime.*` composites keep their
    `__rime$kernel` launches while Stage 5 plain-HLO fusion stays off (row 20248); a plain XLA GEMM under
    `kernels.use(grouped_matmul="xla")` compiles without `RIME_FUSION_PASS` and unions it with any passes
    already named in `XLA_FLAGS` (`options.without_pass`), as a block disabling `RIME_REWRITER_PASS`
    (`options.compiled_with`) does."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.kernels import compiling, gemm, options
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 1)), ("data",))
    whole = NamedSharding(mesh, PartitionSpec())
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)
    w = jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16, sharding=whole)
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=whole)

    with compiling_for("sm103", mesh), kernels.use(attention="xla"):
        mixed = options.program(
            lambda a, b, s: (gemm.gemm(a, b, s, out_dtype=jnp.bfloat16), a @ a)
        ).compiled(x, w, sizes)
    (mixed_mod,) = hlo.compiled_modules(mixed)
    rime_calls = [op for op in hlo.instructions(mixed_mod) if op.custom_call_target == "__rime$kernel"]
    assert len(rime_calls) == 1, rime_calls

    monkeypatch.setenv("XLA_FLAGS", "--xla_disable_hlo_passes=horizontal-loop-fusion")
    with compiling_for("sm103", mesh), kernels.use(grouped_matmul="xla"):
        plain_lowered = jax.jit(lambda a, b: a @ b).lower(x, x)
        targeted_opts = compiling.targeted(plain_lowered, options.compiler_options())
        plain_compiled = options.program(lambda a, b: a @ b).compiled(x, x)
    assert targeted_opts is not None
    disabled = set(str(targeted_opts[options.DISABLED_PASSES]).split(","))
    assert {"horizontal-loop-fusion", options.RIME_FUSION_PASS} <= disabled, targeted_opts
    assert options.RIME_COMPOSITE_PASS not in disabled, targeted_opts
    (plain_mod,) = hlo.compiled_modules(plain_compiled)
    assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(plain_mod))

    # A block compiling as XLA writes it: both Rime passes join the run's own, which an option replaces.
    with options.compiled_with({options.DISABLED_PASSES: options.RIME_REWRITER_PASS}):
        written = options.compiler_options()
    written_disabled = set(str(written[options.DISABLED_PASSES]).split(","))
    assert {"horizontal-loop-fusion", options.RIME_FUSION_PASS,
            options.RIME_COMPOSITE_PASS} <= written_disabled, written

    # Preserves embedded `xla_disable_hlo_passes` on lowered jits when ambient `kernels.use(...="xla")`
    # merges `RIME_FUSION_PASS` in `compiling.targeted`.
    with compiling_for("sm103", mesh), kernels.use(grouped_matmul="xla"):
        embedded_lowered = jax.jit(
            lambda a, b: a @ b,
            compiler_options=options.without_pass(None, options.RIME_REWRITER_PASS),
        ).lower(x, x)
        embedded_opts = compiling.targeted(embedded_lowered, None)
    assert embedded_opts is not None
    embedded_disabled = set(str(embedded_opts[options.DISABLED_PASSES]).split(","))
    assert {"horizontal-loop-fusion", options.RIME_FUSION_PASS,
            options.RIME_COMPOSITE_PASS} <= embedded_disabled, embedded_opts


def _inner_xla_only(a, b):
    from dew.nn.kernels import gemm

    with kernels.use(grouped_matmul="xla"):
        return gemm.gemm(a, b, out_dtype=a.dtype)


def _inner_xla_grad(a, b):
    import jax.numpy as jnp

    return jnp.sum(_inner_xla_only(a, b).astype(jnp.float32))


def test_call_scoped_xla_choice_survives_direct_jit_ad_vmap_and_skips_rime_pjrt():
    """Call-scoped `kernels.use(...="xla")` inside a traced function expires before compile; wrapping the
    forced-XLA op in `rime.xla_passthrough` keeps it on XLA under both `options.program(...).compiled(...)`
    and direct `jax.jit(...).lower(...).compile()` across `jax.grad`, `jax.vmap` (including closed NumPy
    operands), and static NumPy host scales, while keeping explicit `rime.*` composites and unmarked dots
    on Rime right beside it and emitting no `rime.xla_passthrough` under Rime PJRT (`rime_cuda`)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import norms
    from dew.nn.kernels import gemm, lowered as lowered_mod, options, xla_products
    from dew.telemetry import hlo, instrumentation

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 1)), ("data",))
    whole = NamedSharding(mesh, PartitionSpec())
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)
    w = jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16, sharding=whole)
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=whole)
    xb = jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16, sharding=whole)
    host_scale = np.ones((256,), np.float32)

    def inner_xla_mixed(a, b, s):
        rime_out = gemm.gemm(a, b, s, out_dtype=jnp.bfloat16)
        with kernels.use(grouped_matmul="xla"):
            xla_out = gemm.gemm(a, a, out_dtype=jnp.bfloat16)
        return rime_out, xla_out, a @ a

    def inner_overridden(a, b):
        with kernels.use(grouped_matmul="xla"), kernels.use(grouped_matmul="rime"):
            return gemm.gemm(a, b, out_dtype=jnp.bfloat16)

    def inner_xla_dot(a, b):
        with kernels.use(grouped_matmul="xla"):
            return xla_products.xla_dot(a, b)

    def inner_xla_norm_numpy(a):
        return norms.rms_normalized(a, host_scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                    scale_after_cast=False, fp32_statistics=True, implementation="xla")

    with compiling_for("sm103", mesh):
        inner_lowered = jax.jit(_inner_xla_only).lower(x, x)
        inner_compiled = options.program(inner_xla_mixed).compiled(x, w, sizes)
        direct_compiled = jax.jit(inner_xla_mixed).lower(x, w, sizes).compile()
        xla_only_arms = {
            "grad": jax.jit(jax.grad(_inner_xla_grad, argnums=(0, 1))).lower(x, x).compile(),
            "vmap_grad": jax.jit(jax.vmap(jax.grad(_inner_xla_grad, argnums=(0, 1)))).lower(xb, xb).compile(),
            "vmap_grad_unbatched_rhs": jax.jit(
                jax.vmap(jax.grad(_inner_xla_grad, argnums=(0, 1)), in_axes=(0, None))
            ).lower(xb, x).compile(),
            "vmap_paired": jax.jit(jax.vmap(_inner_xla_only)).lower(xb, xb).compile(),
            "vmap_unbatched_rhs": jax.jit(
                jax.vmap(_inner_xla_only, in_axes=(0, None))
            ).lower(xb, x).compile(),
            "vmap_xla_dot": jax.jit(jax.vmap(inner_xla_dot)).lower(xb, xb).compile(),
            "norm_numpy": jax.jit(inner_xla_norm_numpy).lower(x).compile(),
        }
        override_compiled = jax.jit(inner_overridden).lower(x, x).compile()
    with generation.assumed("sm103", rime=True):
        rime_pjrt_lowered = jax.jit(_inner_xla_only).lower(x, x)
    assert "stablehlo.composite" not in lowered_mod.operations(rime_pjrt_lowered)
    for compiled in (inner_compiled, direct_compiled):
        (mod,) = hlo.compiled_modules(compiled)
        calls = [op for op in hlo.instructions(mod) if op.custom_call_target == "__rime$kernel"]
        assert len(calls) == 2, calls
        assert not any(op.opcode == "call" for op in hlo.instructions(mod))
    assert not lowered_mod.reached_operations(inner_lowered, lowered_mod.rime_launch)
    assert instrumentation._rime_launched(inner_lowered.compiler_ir("stablehlo")) is None
    failures = {
        name: [(op.computation, op.name)
               for op in hlo.instructions(hlo.compiled_modules(compiled)[0])
               if op.custom_call_target == "__rime$kernel"]
        for name, compiled in xla_only_arms.items()
    }
    assert not any(failures.values()), failures
    (override_mod,) = hlo.compiled_modules(override_compiled)
    assert any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(override_mod))

    # Multi-device Explicit mesh preserves both call-scoped XLA choice and shard-local lowering
    # with zero cross-device collectives, and separates Explicit TP contraction reductions outside
    # `rime.xla_passthrough` so `P(None, 'tp') @ P('tp', None)` stays on XLA too (row 20502).
    from jax.sharding import AxisType
    from sharded import collective_axes

    exp_mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 2)), ("data",),
                    axis_types=(AxisType.Explicit,))
    x_exp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                 sharding=NamedSharding(exp_mesh, PartitionSpec("data", None)))
    w_exp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                 sharding=NamedSharding(exp_mesh, PartitionSpec()))
    with generation.assumed("sm103"), jax.set_mesh(exp_mesh):
        exp_compiled = jax.jit(_inner_xla_only).lower(x_exp, w_exp).compile()
    (exp_mod,) = hlo.compiled_modules(exp_compiled)
    assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(exp_mod))
    assert not collective_axes(exp_compiled, exp_mesh), collective_axes(exp_compiled, exp_mesh)


def test_explicit_tp_xla_passthrough_and_gemm_t():
    """Explicit TP contractions (`P(None,'tp') @ P('tp',None)`, `gemm.gemm_t` on `P('tp',None)`, and
    2D `P('fsdp','tp') @ P('tp','fsdp')`) keep local dots in `rime.xla_passthrough` and run
    `jax.lax.psum` outside it (row 20502)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from sharded import collective_axes

    from dew.nn.kernels import gemm
    from dew.telemetry import hlo

    def inner_xla_gemm_t(a, b):
        with kernels.use(grouped_matmul="xla"):
            return gemm.gemm_t(a, b, None, out_dtype=jnp.bfloat16)

    tp_mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 2)), ("tp",),
                   axis_types=(AxisType.Explicit,))
    x_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(tp_mesh, PartitionSpec(None, "tp")))
    w_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(tp_mesh, PartitionSpec("tp", None)))
    lhs_t = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16,
                                 sharding=NamedSharding(tp_mesh, PartitionSpec("tp", None)))
    rep_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                  sharding=NamedSharding(tp_mesh, PartitionSpec()))
    with generation.assumed("sm103"), jax.set_mesh(tp_mesh):
        tp_compiled = jax.jit(_inner_xla_only).lower(x_tp, w_tp).compile()
        tp_grad_compiled = jax.jit(jax.grad(_inner_xla_grad, argnums=(0, 1))).lower(x_tp, w_tp).compile()
        tp_t_compiled = jax.jit(inner_xla_gemm_t).lower(lhs_t, lhs_t).compile()
        onesided_l = jax.jit(_inner_xla_only).lower(x_tp, rep_tp).compile()
        onesided_r = jax.jit(_inner_xla_only).lower(rep_tp, w_tp).compile()
    for compiled in (tp_compiled, tp_grad_compiled, tp_t_compiled, onesided_l, onesided_r):
        (tp_mod,) = hlo.compiled_modules(compiled)
        assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(tp_mod))
    assert collective_axes(tp_compiled, tp_mesh) == {("all-reduce", frozenset({"tp"}))}
    assert collective_axes(tp_t_compiled, tp_mesh) == {("all-reduce", frozenset({"tp"}))}

    ft_mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 4)).reshape(2, 2), ("fsdp", "tp"),
                   axis_types=(AxisType.Explicit, AxisType.Explicit))
    x_ft = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(ft_mesh, PartitionSpec("fsdp", "tp")))
    w_ft = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(ft_mesh, PartitionSpec("tp", "fsdp")))
    x_free_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                     sharding=NamedSharding(tp_mesh, PartitionSpec("tp", None)))
    w_free_tp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                     sharding=NamedSharding(tp_mesh, PartitionSpec(None, "tp")))
    with generation.assumed("sm103"), jax.set_mesh(ft_mesh):
        ft_compiled = jax.jit(_inner_xla_only).lower(x_ft, w_ft).compile()
        ft_grad_compiled = jax.jit(jax.grad(_inner_xla_grad, argnums=(0, 1))).lower(x_ft, w_ft).compile()
        ft_dx_shape, ft_dw_shape = jax.eval_shape(
            jax.grad(_inner_xla_grad, argnums=(0, 1)), x_ft, w_ft)
    with generation.assumed("sm103"), jax.set_mesh(tp_mesh):
        free_compiled = jax.jit(_inner_xla_only).lower(x_free_tp, w_free_tp).compile()
        free_grad_compiled = jax.jit(
            jax.grad(_inner_xla_grad, argnums=(0, 1))
        ).lower(x_free_tp, w_free_tp).compile()
        free_dx_shape, free_dw_shape = jax.eval_shape(
            jax.grad(_inner_xla_grad, argnums=(0, 1)), x_free_tp, w_free_tp)
    for compiled in (ft_compiled, ft_grad_compiled, free_compiled, free_grad_compiled):
        (mod,) = hlo.compiled_modules(compiled)
        assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(mod))
    assert ft_dx_shape.sharding.spec == x_ft.sharding.spec and ft_dw_shape.sharding.spec == w_ft.sharding.spec
    assert free_dx_shape.sharding.spec == x_free_tp.sharding.spec
    assert free_dw_shape.sharding.spec == w_free_tp.sharding.spec


def test_explicit_contraction_alignment_numerics(tmp_path):
    """Non-uniform 4-device Explicit numerical verification of `contracted_placement` and `as_given`
    against unsharded references: reversed compound contracted axes, one-sided and reversed compound
    batched `dot_general`, 2D Explicit `P('fsdp','tp') @ P('tp','fsdp')`, mixed data+FSDP and
    replicated reduced weights, and free-axis collision gradients (rows 20502, F3/F4)."""
    from process_support import fresh

    script = """
import json, jax, jax.numpy as jnp, numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from dew import kernels
from dew.nn import sharding
from dew.nn.kernels import gemm, lowered, xla_products

devs = np.array(jax.devices()[:4])
mesh = Mesh(devs.reshape(2, 2), ("fsdp", "tp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
df_mesh = Mesh(devs.reshape(2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
tp_mesh = Mesh(devs[:2], ("tp",), axis_types=(AxisType.Explicit,))
rng = np.random.default_rng(7)
a2 = jnp.asarray(rng.standard_normal((16, 16), dtype=np.float32), jnp.bfloat16)
b2 = jnp.asarray(rng.standard_normal((16, 16), dtype=np.float32), jnp.bfloat16)
a3 = jnp.asarray(rng.standard_normal((8, 4, 8), dtype=np.float32), jnp.bfloat16)
b3 = jnp.asarray(rng.standard_normal((8, 8, 4), dtype=np.float32), jnp.bfloat16)
put = lambda arr, m, *spec: jax.device_put(arr, NamedSharding(m, PartitionSpec(*spec)))
def fgemm(x, w):
    with kernels.use(grouped_matmul="xla"):
        return gemm.gemm(x, w, out_dtype=jnp.bfloat16)
fgrad = lambda x, w: jax.grad(lambda p, q: jnp.sum(fgemm(p, q).astype(jnp.float32)), (0, 1))(x, w)
def fbatched(x, w):
    with kernels.use(grouped_matmul="xla"):
        return xla_products.xla_contracted_dot(x, w, dimension_numbers=(((2,), (1,)), ((0,), (0,))))
def fred(x, w, dead, force=True):
    def loss(p, q, d):
        gq = sharding.gathered_over(q, PartitionSpec("fsdp", None), "fsdp")
        gd = sharding.gathered_over(d, PartitionSpec("fsdp", None), "fsdp")
        call = lambda: gemm.gemm(p, gq, paired=gd, out_dtype=jnp.bfloat16,
                                 out_dtypes=(jnp.bfloat16, jnp.bfloat16))[0]
        if force:
            with kernels.use(grouped_matmul="xla"):
                return jnp.sum(call().astype(jnp.float32))
        return jnp.sum(call().astype(jnp.float32))
    return jax.grad(loss, (0, 1, 2))(x, w, dead)
def fled(x, w, force=True):
    def loss(p, q):
        gp = sharding.gathered_over(p, PartitionSpec("fsdp", None), "fsdp")
        call = lambda: gemm.gemm(gp, q, out_dtype=jnp.bfloat16)
        if force:
            with kernels.use(grouped_matmul="xla"):
                return jnp.sum(call().astype(jnp.float32))
        return jnp.sum(call().astype(jnp.float32))
    return jax.grad(loss, (0, 1))(x, w)
def fled_paired(x, w0, w1, force=True):
    def loss(p, q0, q1):
        gp = sharding.gathered_over(p, PartitionSpec("fsdp", None), "fsdp")
        call = lambda: gemm.gemm(gp, q0, paired=q1, out_dtype=jnp.bfloat16,
                                 out_dtypes=(jnp.bfloat16, jnp.bfloat16))
        if force:
            with kernels.use(grouped_matmul="xla"):
                y0, y1 = call()
        else:
            y0, y1 = call()
        return jnp.sum(y0.astype(jnp.float32) + y1.astype(jnp.float32))
    return jax.grad(loss, (0, 1, 2))(x, w0, w1)
ref_mm = a2.astype(jnp.float32) @ b2.astype(jnp.float32)
ref_g0, ref_g1 = jax.grad(
    lambda p, q: jnp.sum(p.astype(jnp.float32) @ q.astype(jnp.float32)), (0, 1))(a2, b2)
ref_p0, ref_p1, ref_p2 = jax.grad(
    lambda p, q0, q1: jnp.sum(p.astype(jnp.float32) @ q0.astype(jnp.float32)
                              + p.astype(jnp.float32) @ q1.astype(jnp.float32)),
    (0, 1, 2))(a2, b2, b2.T)
ref_bmm = jax.lax.dot_general(a3.astype(jnp.float32), b3.astype(jnp.float32), (((2,), (1,)), ((0,), (0,))))
with jax.set_mesh(mesh):
    rev_out = jax.jit(fgemm)(put(a2, mesh, None, ("fsdp", "tp")), put(b2, mesh, ("tp", "fsdp"), None))
    ft_out = jax.jit(fgemm)(put(a2, mesh, "fsdp", "tp"), put(b2, mesh, "tp", "fsdp"))
    ft_g0, ft_g1 = jax.jit(fgrad)(put(a2, mesh, "fsdp", "tp"), put(b2, mesh, "tp", "fsdp"))
    b_rev = jax.jit(fbatched)(put(a3, mesh, ("fsdp", "tp"), None, None),
                              put(b3, mesh, ("tp", "fsdp"), None, None))
    red_g0, red_g1, red_gd = jax.jit(fred)(
        put(a2, mesh, "fsdp", None), put(b2, mesh, "fsdp", None), put(b2, mesh, "fsdp", None))
    rep_g0, rep_g1, _ = jax.jit(fred)(
        put(a2, mesh), put(b2, mesh, "fsdp", None), put(b2, mesh, "fsdp", None))
    lhs_g0, lhs_g1 = jax.jit(fled)(put(a2, mesh, "fsdp", None), put(b2, mesh, None, "fsdp"))
    lhs_def_g0, lhs_def_g1 = jax.jit(lambda p, q: fled(p, q, False))(
        put(a2, mesh, "fsdp", None), put(b2, mesh, None, "fsdp"))
    lhs_rep_g0, lhs_rep_g1 = jax.jit(fled)(put(a2, mesh, "fsdp", None), put(b2, mesh))
    lp_g0, lp_g1, lp_g2 = jax.jit(fled_paired)(
        put(a2, mesh, "fsdp", None), put(b2, mesh, None, "fsdp"), put(b2.T, mesh))
    lp_rev_g0, lp_rev_g1, lp_rev_g2 = jax.jit(fled_paired)(
        put(a2, mesh, "fsdp", None), put(b2.T, mesh), put(b2, mesh, None, "fsdp"))
    lp_def_g0, lp_def_g1, lp_def_g2 = jax.jit(lambda p, q0, q1: fled_paired(p, q0, q1, False))(
        put(a2, mesh, "fsdp", None), put(b2, mesh, None, "fsdp"), put(b2.T, mesh))
    lp_fwd_ops = lowered.operations(jax.jit(fled_paired).lower(
        put(a2, mesh, "fsdp", None), put(b2, mesh, None, "fsdp"), put(b2.T, mesh)))
    lp_rev_ops = lowered.operations(jax.jit(fled_paired).lower(
        put(a2, mesh, "fsdp", None), put(b2.T, mesh), put(b2, mesh, None, "fsdp")))
with jax.set_mesh(df_mesh):
    df_g0, df_g1, df_gd = jax.jit(lambda p, q, d: fred(p, q, d, False))(
        put(a2, df_mesh, ("data", "fsdp"), None),
        put(b2, df_mesh, "fsdp", None), put(b2, df_mesh, "fsdp", None))
with jax.set_mesh(tp_mesh):
    b_one = jax.jit(fbatched)(put(a3, tp_mesh, "tp", None, None), put(b3, tp_mesh))
    free_out = jax.jit(fgemm)(put(a2, tp_mesh, "tp", None), put(b2, tp_mesh, None, "tp"))
    free_g0, free_g1 = jax.jit(fgrad)(put(a2, tp_mesh, "tp", None), put(b2, tp_mesh, None, "tp"))
err = lambda x, y: float(np.max(np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32))))
print(json.dumps({
    "errs": {
        "rev": err(rev_out, ref_mm), "ft": err(ft_out, ref_mm),
        "ft0": err(ft_g0, ref_g0), "ft1": err(ft_g1, ref_g1),
        "red0": err(red_g0, ref_g0), "red1": err(red_g1, ref_g1),
        "rep0": err(rep_g0, ref_g0), "rep1": err(rep_g1, ref_g1),
        "lhs0": err(lhs_g0, ref_g0), "lhs1": err(lhs_g1, ref_g1),
        "lhs_def0": err(lhs_def_g0, ref_g0), "lhs_def1": err(lhs_def_g1, ref_g1),
        "lhs_rep0": err(lhs_rep_g0, ref_g0), "lhs_rep1": err(lhs_rep_g1, ref_g1),
        "lp0": err(lp_g0, ref_p0), "lp1": err(lp_g1, ref_p1), "lp2": err(lp_g2, ref_p2),
        "lp_rev0": err(lp_rev_g0, ref_p0), "lp_rev1": err(lp_rev_g1, ref_p2), "lp_rev2": err(lp_rev_g2, ref_p1),
        "lp_def0": err(lp_def_g0, ref_p0), "lp_def1": err(lp_def_g1, ref_p1), "lp_def2": err(lp_def_g2, ref_p2),
        "df0": err(df_g0, ref_g0), "df1": err(df_g1, ref_g1),
        "b_one": err(b_one, ref_bmm), "b_rev": err(b_rev, ref_bmm),
        "free": err(free_out, ref_mm), "free0": err(free_g0, ref_g0), "free1": err(free_g1, ref_g1),
    },
    "dead": [float(np.max(np.abs(np.asarray(red_gd, np.float32)))),
             float(np.max(np.abs(np.asarray(df_gd, np.float32))))],
    "paired_all_reduce": [lp_fwd_ops.count("stablehlo.all_reduce"), lp_rev_ops.count("stablehlo.all_reduce")],
    "specs": [list(g.sharding.spec) for g in (ft_g0, ft_g1, red_g1, red_gd, rep_g1, df_g1,
                                              lhs_g0, lhs_def_g0, lhs_rep_g0, lp_g0, lp_rev_g0, lp_def_g0,
                                              free_g0, free_g1)],
}))
"""
    got = fresh(script, cache_dir=tmp_path / "cache", platforms="cpu",
                variables={"CUDA_VISIBLE_DEVICES": ""},
                flags="--xla_force_host_platform_device_count=4")
    assert all(v < 0.25 for v in got["errs"].values()), got
    assert got["dead"] == [0.0, 0.0], got
    assert got["paired_all_reduce"] == [0, 0], got
    assert got["specs"] == [
        ["fsdp", "tp"], ["tp", "fsdp"], ["fsdp", None], ["fsdp", None],
        ["fsdp", None], ["fsdp", None], ["fsdp", None], ["fsdp", None],
        ["fsdp", None], ["fsdp", None], ["fsdp", None], ["fsdp", None], ["tp", None], [None, "tp"],
    ], got


def test_xla_passthrough_operand_cuda_option_keys_and_traced_norm_eps():
    """Covers rows 20504, 20505, and 20506 (+ F2 parameter barrier):
    - Operand-sharded `compile_only_gpus('sm103')` direct `jax.jit` (with no ambient `assumed()` /
      `compiling_for`) still protects call-scoped XLA ops, while CPU lowering stays composite-free.
    - Effective Stage 5 pass exclusions enter `compiling.option_key`, `options.program_digest`, and
      `CompiledOnce.key` so `options.taking` never replays an unforced `__rime$kernel` executable.
    - Dynamic traced `eps` on `norms.residual_rmsnorm`, `unweighted_rmsnorm`, `stream_rms_normalized`,
      and `gated_rms_normalized` lowers cleanly on CUDA and preserves the `scale` parameter barrier."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.extend.mlir import ir
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import norms
    from dew.nn.kernels import compiling, lowered as lowered_mod, options
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 1)), ("data",))
    whole = NamedSharding(mesh, PartitionSpec())
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=whole)
    s = jax.ShapeDtypeStruct((256,), jnp.float32, sharding=whole)
    eps_sds = jax.ShapeDtypeStruct((), jnp.float32, sharding=whole)

    # Row 20504: target comes strictly from operand sharding; plain CPU lowering stays composite-free.
    (op_mod,) = hlo.compiled_modules(jax.jit(_inner_xla_only).lower(x, x).compile())
    assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(op_mod))
    cpu_x = jax.ShapeDtypeStruct((16, 16), jnp.bfloat16)
    assert "stablehlo.composite" not in lowered_mod.operations(jax.jit(_inner_xla_only).lower(cpu_x, cpu_x))

    # Row 20505: ambient `kernels.use(...="xla")` changes `option_key`, `program_digest`, and
    # `CompiledOnce.key`, and explicit compile-time pass lists keep XLA last-value-wins semantics.
    with compiling_for("sm103", mesh):
        dot_prog = options.program(lambda a, b: a @ b)
        dot_lowered = jax.jit(lambda a, b: a @ b).lower(x, x)
        unforced_key = compiling.option_key(dot_lowered, None)
        unforced_digest = options.program_digest(dot_lowered, None)
        unforced_once = compiling.CompiledOnce.key(dot_lowered, None)
        unforced_exe = dot_prog.compiled(x, x)
        with kernels.use(grouped_matmul="xla"):
            assert compiling.option_key(dot_lowered, None) != unforced_key
            assert options.program_digest(dot_lowered, None) != unforced_digest
            assert compiling.CompiledOnce.key(dot_lowered, None) != unforced_once
            with options.taking({unforced_digest: lambda: unforced_exe}):
                taken_exe = dot_prog.compiled(x, x)
    assert any(op.custom_call_target == "__rime$kernel"
               for op in hlo.instructions(hlo.compiled_modules(unforced_exe)[0]))
    assert not any(op.custom_call_target == "__rime$kernel"
                   for op in hlo.instructions(hlo.compiled_modules(taken_exe)[0]))

    with compiling_for("sm103", mesh), compiling.compiled_once():
        emb_dot = jax.jit(
            lambda a, b: a @ b,
            compiler_options={options.DISABLED_PASSES: options.RIME_FUSION_PASS},
        ).lower(x, x)
        cse_only = compiling.xla_compiled(emb_dot, {options.DISABLED_PASSES: "cse"})
        both_off = compiling.xla_compiled(
            emb_dot, {options.DISABLED_PASSES: f"{options.RIME_FUSION_PASS},cse"})
    assert any(op.custom_call_target == "__rime$kernel"
               for op in hlo.instructions(hlo.compiled_modules(cse_only)[0]))
    assert not any(op.custom_call_target == "__rime$kernel"
                   for op in hlo.instructions(hlo.compiled_modules(both_off)[0]))

    # Row 20506 + F2: traced `eps` across norms lowers cleanly and keeps `scale` on the barrier.
    def gated_xla(a, g, sc, eps):
        return norms.gated_rms_normalized(a, g, sc, eps, jnp.bfloat16, "silu", implementation="xla")

    def stream_xla(a, sc, eps):
        return norms.stream_rms_normalized(a, None, sc, eps, jnp.bfloat16, scale_offset=False,
                                           scale_after_cast=False, fp32_statistics=True,
                                           implementation="xla")

    with compiling_for("sm103", mesh):
        stream_grad_lowered = jax.jit(jax.grad(
            lambda a, sc, e: jnp.sum(stream_xla(a, sc, e)[1].astype(jnp.float32)), argnums=(0, 1)
        )).lower(x, s, eps_sds)
        gated_grad_lowered = jax.jit(jax.grad(
            lambda a, g, sc, e: jnp.sum(gated_xla(a, g, sc, e).astype(jnp.float32)), argnums=(0, 2)
        )).lower(x, x, s, eps_sds)
        norm_compiled = {
            "residual": jax.jit(norms.residual_rmsnorm).lower(x, eps_sds).compile(),
            "unweighted": jax.jit(
                lambda a, e: norms.unweighted_rmsnorm(a, e, implementation="xla")
            ).lower(x, eps_sds).compile(),
            "stream": jax.jit(stream_xla).lower(x, s, eps_sds).compile(),
            "stream_grad": stream_grad_lowered.compile(),
            "gated": jax.jit(gated_xla).lower(x, x, s, eps_sds).compile(),
            "gated_grad": gated_grad_lowered.compile(),
        }
    for name, compiled in norm_compiled.items():
        (nmod,) = hlo.compiled_modules(compiled)
        assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(nmod)), name
    for name, lowered in (("stream_grad", stream_grad_lowered), ("gated_grad", gated_grad_lowered)):
        barrier_shapes: list[set[tuple[int, ...]]] = []

        def _visit(op, out=barrier_shapes):
            if op.name == "stablehlo.optimization_barrier":
                out.append({
                    tuple(ir.RankedTensorType(arg.type).shape)
                    for arg in op.operands if isinstance(arg.type, ir.RankedTensorType)
                })
            return ir.WalkResult.ADVANCE

        lowered.compiler_ir("stablehlo").operation.walk(_visit)
        assert any((256, 256) in shapes and (256,) in shapes for shapes in barrier_shapes), (
            name, barrier_shapes)


def test_compiled_with_ambient_pass_keys_and_compiled_passes():
    """Warm dispatch (`OuterProgram`), `Fetched`, and `compiled_passes` preserve ambient
    `compiled_with` Rime pass exclusions without altering default `execution_context` keys (F6, F7)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.kernels import compiling, options
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 1)), ("data",))
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
    jitted_dot = options.jit(lambda a, b: a @ b)
    fetched_dot = options.Fetched(options.jit(lambda a, b: a @ b))
    no_rime = options.without_pass(None, options.RIME_REWRITER_PASS)
    fusion_only = {options.DISABLED_PASSES: options.RIME_FUSION_PASS}
    fusion_and_cse = {options.DISABLED_PASSES: f"{options.RIME_FUSION_PASS},cse"}
    with compiling_for("sm103", mesh):
        assert len(jitted_dot.execution_context()) == 2
        lowered_dot = jitted_dot.lower(x, x)
        assert compiling.option_key(lowered_dot, None) == ""
        with options.compiled_with(fusion_only):
            ctx_fusion = jitted_dot.execution_context()
            key_fusion = compiling.option_key(lowered_dot, None)
            tgt_fusion = compiling.targeted(lowered_dot, None)
        with options.compiled_with(fusion_and_cse):
            ctx_cse = jitted_dot.execution_context()
            key_cse = compiling.option_key(lowered_dot, None)
            tgt_cse = compiling.targeted(lowered_dot, None)
        assert ctx_fusion != ctx_cse and key_fusion != key_cse
        assert tgt_fusion is not None and tgt_cse is not None
        assert "cse" not in str(tgt_fusion.get(options.DISABLED_PASSES, ""))
        assert "cse" in str(tgt_cse.get(options.DISABLED_PASSES, ""))
        with options.compiled_with(no_rime):
            warm_xla_exe = jitted_dot.executable(x, x)
            xla_ctx = jitted_dot.execution_context()
        warm_rime_exe = jitted_dot.executable(x, x)
        assert xla_ctx != jitted_dot.execution_context()

        batched_dot = options.jit(lambda a, b: a @ b)

        def warm_xla_pass():
            with options.compiled_with(no_rime):
                return batched_dot(x, x)

        xla_pass, rime_pass = options.compiled_passes([warm_xla_pass, lambda: batched_dot(x, x)])
    cpu_a = jnp.ones((8, 8), jnp.bfloat16)
    with options.compiled_with(fusion_only):
        fetched_dot(cpu_a, cpu_a)
    with options.compiled_with(fusion_and_cse):
        fetched_dot(cpu_a, cpu_a)
    fetched_dot(cpu_a, cpu_a)
    assert len(fetched_dot._executables) == 3
    for exe in (warm_xla_exe, xla_pass[0].executable):
        assert not any(op.custom_call_target == "__rime$kernel"
                       for op in hlo.instructions(hlo.compiled_modules(exe)[0]))
    for exe in (warm_rime_exe, rime_pass[0].executable):
        assert any(op.custom_call_target == "__rime$kernel"
                   for op in hlo.instructions(hlo.compiled_modules(exe)[0]))
