"""A run's and a block's kernel choices (`dew.kernels.Kernels`): one field an op, each holding exactly the
kernels that op's selectors serve and a site's own kernels, so a command line offers every kernel and no
other (api03), and a block naming them runs them."""

import dataclasses
import functools
import gc
import threading
import typing
import weakref
from concurrent import futures

import pytest

from dew import kernels
from dew.nn.kernels import generation


def test_the_kernels_type_names_every_choice_with_exactly_its_kernels():
    """The CLI and programmatic overrides must dispatch every selector and site choice."""
    from tools import kernel_choices

    served = kernel_choices.served()
    hints = typing.get_type_hints(kernels.Kernels)
    offered = {field.name: frozenset(value for member in typing.get_args(hints[field.name])
                                     for value in typing.get_args(member))
               for field in dataclasses.fields(kernels.Kernels)}
    assert set(offered) == set(generation.CHOICES) and offered == served
    # A positional call past a retired choice's slot (`gemm_prologue`, the eleventh) fails, never naming the
    # choice after it.
    with pytest.raises(TypeError):
        kernels.Kernels(*[None] * 10, "xla")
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

    from dew.nn.kernels import call_scope, selection

    built: collections.Counter[str] = collections.Counter()
    described = object()

    def holds(case: str) -> bool:
        def build() -> str:
            built[case] += 1
            return case

        return all(call_scope.once_a_call(described, ("described",), build) == case for _ in range(3))

    kernels = (selection.Kernel("first", (selection.Requirement("first takes it", holds,
                                                                row=generation.INHERENT),)),)
    taken = selection.decided(selection.Op(generation.Choice("grouped_matmul"), kernels), "call")
    assert taken.kernel == "first" and built == {"call": 1}, (taken, built)


def test_a_build_that_records_nothing_is_made_once_a_call_under_every_recording_of_it():
    """What a kernel call's making builds that records nothing (a launch's identity) is built once under each
    collection of launches and routes the call opens (`_cache.unrecorded_trace_context`), as each weighing of
    a config opens its own; one that may record is built under each, whose records it is."""
    from dew.nn.kernels import call_scope

    held, built = set(), []

    @call_scope.one_call
    def making(recorded: bool) -> None:
        for _ in range(2):
            with generation.seen(), generation.routes(alone=True):
                call_scope.once_a_call(held, ("described",), lambda: built.append(recorded),
                                       recorded=recorded)

    making(recorded=False)
    assert built == [False]
    making(recorded=True)
    assert built == [False, True, True]


def test_a_selector_asks_each_kernel_once_and_none_past_the_one_taking_the_call():
    """A measured winner can avoid planning every other arm. A rejected one is asked once. A draw asks JAX's
    own program first, which plans nothing, past a generic kernel declared before it (Rime's GEMMs, whose
    requirement plans its launch; row 20727: 46 GEMM plans of a 40-layer start's draw)."""
    import collections

    from dew.nn.kernels import selection

    asked: collections.Counter[str] = collections.Counter()

    @dataclasses.dataclass(frozen=True)
    class Call:
        taking: frozenset[str]
        cell: tuple[str, str] = ("sm80", "forward")

    def kernel(name: str, *, generic: bool = False, portable: bool = False) -> selection.Kernel:
        def holds(case: Call) -> bool:
            asked[name] += 1
            return name in case.taking

        return selection.Kernel(name, (selection.Requirement(f"{name} takes it", holds,
                                                             row=generation.INHERENT),),
                                generic=generic, portable=portable)

    kernels = (kernel("first"), kernel("second"), kernel("third"), kernel("planned", generic=True),
               kernel("portable", generic=True, portable=True))
    choice = generation.Choice("grouped_matmul")
    op = selection.Op(choice, kernels)
    taken = selection.decided(op, Call(frozenset({"second", "third", "portable"})))
    assert (taken.kernel, taken.preferred, taken.refusal) == ("second", "second", None)
    assert asked == {"first": 1, "second": 1}
    asked.clear()
    generic = selection.decided(op, Call(frozenset({"portable"})))
    assert (generic.kernel, generic.preferred) == ("portable", "first")
    assert generic.refusal is not None and generic.refusal.code == "first takes it"
    assert asked == {"first": 1, "second": 1, "third": 1, "planned": 1, "portable": 1}
    asked.clear()
    with generation.drawing():
        drawn = selection.decided(op, Call(frozenset({"planned", "portable"})))
    assert drawn.kernel == "portable" and asked == {"portable": 1}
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


def _asked_kernel(asked: list[str], *needs: tuple[str, bool, str]):
    """An op of one kernel, whose requirements each note in `asked` that they were asked, in order, and hold
    or not as `needs` states them: their code, whether they hold, and their kind."""
    from dew.nn.kernels import selection

    def requirement(code: str, holds: bool, kind: str) -> "selection.Requirement[object]":
        def asks(case: object) -> bool:
            asked.append(code)
            return holds

        return selection.Requirement(code, asks, code, generation.INHERENT, kind)

    return selection.Op(generation.Choice.GEMM_EPILOGUE, (
        selection.Kernel("fused", tuple(requirement(*need) for need in needs), portable=True),))


def test_reading_a_refusal_asks_each_requirement_after_the_first_once_and_lets_the_call_go():
    """A forced kernel's refusals (`KernelRefused.refusals`) are its first, as the call met it, and those of
    the requirements after it, asked as they are first read and never again: none before the first, whose
    launches the call planned already, nor a measured preference, which forcing passes over. Once read, the
    refusal holds the call no longer, nor does one that no requirement follows."""
    from dew.nn.kernels import selection

    class Call:
        pass

    def refused(*needs) -> "tuple[selection.KernelRefused, weakref.ref[Call], list[str]]":
        asked: list[str] = []
        call = Call()
        with pytest.raises(selection.KernelRefused) as raised:
            selection.decided(_asked_kernel(asked, *needs), call, "fused")
        return raised.value.with_traceback(None), weakref.ref(call), asked

    held, first = ("held", True, "capability"), ("first", False, "capability")
    preferred = ("preferred", False, "measured")
    refusal, call, asked = refused(held, first, preferred, ("later", False, "capability"), held)
    assert asked == ["held", "first"]
    for _ in range(2):
        assert [each.code for each in refusal.refusals] == ["first", "later"]
        assert asked == ["held", "first", "later", "held"]
    gc.collect()
    assert call() is None
    last, call, asked = refused(held, first, preferred)
    gc.collect()
    assert call() is None
    assert [each.code for each in last.refusals] == ["first"] and asked == ["held", "first"]


def test_two_threads_read_one_refusal_at_once():
    """Two threads reading a refusal neither has read yet, each held at its later requirement until the other
    asks it too, each get every reason, asked of the refused call's own choices, and build what a call reads
    once (`call_scope.once_a_call`) for themselves, neither reading the other's."""
    from dew.nn.kernels import call_scope, selection

    def held() -> None:
        """What a table holds its builds for."""

    both, turn = threading.Barrier(2), threading.Lock()
    asking: list[int] = []
    built: list[int] = []

    def asks(case: object) -> bool:
        both.wait(20)
        with turn:
            asking.append(threading.get_ident())
            call_scope.once_a_call(held, ("asked",), lambda: built.append(threading.get_ident()))
        return generation.kernel_named(generation.Choice.RMS_NORM) != "xla"

    first = selection.Requirement("first", lambda case: False, "first", generation.INHERENT)
    norm = selection.Requirement("norm", asks, "the refused call's norm", generation.INHERENT)
    op = selection.Op(generation.Choice.GEMM_EPILOGUE, (
        selection.Kernel("fused", (first, norm), portable=True),))
    with generation.chosen(rms_norm="xla"), pytest.raises(selection.KernelRefused) as raised:
        selection.decided(op, "a call", "fused")
    with futures.ThreadPoolExecutor(2) as readers:
        read = [readers.submit(lambda: raised.value.refusals) for _ in range(2)]
        assert [[each.code for each in reader.result(60)] for reader in read] == [["first", "norm"]] * 2
    assert built == asking and len(set(built)) == 2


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
        stored = fused_gemm.StoredConsumer(planned=fused_gemm.StoredLaunch(
            64, jnp.dtype(jnp.bfloat16), lambda: None, lambda: None, lambda: True))
        assert selection.decided(fused_gemm.EPILOGUE, stored).kernel == "fused"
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


def test_an_assumption_that_rimes_plugin_compiles_lowers_none_of_xlas_kernel_languages(monkeypatch):
    """A step planned ahead for Rime's plugin (`assumed(..., rime=True)`) lowers for Rime's composites on its
    generation's GPU, and none of XLA's kernel languages, which an assumption for XLA lowers;
    `args_target_gpu` keeps XLA-only flags off Rime PJRT and FP16 portable attention preserves `own_preset`
    on `rime_cuda`."""
    import jax
    import jax.numpy as jnp

    from dew.nn import attention
    from dew.nn.kernels import compiling, mx_quantize, recurrence_chunk, restarts, routed
    from dew.nn.programs import own_preset

    with generation.assumed("sm100"):
        assert generation.xla_lowers() and generation.lowering_platform() == "cuda"
        assert generation.lowering_capability() == (10, 0)
        assert generation.rime_at_least(8, 9) and generation.cuda_at_least(8, 9)
        assert compiling.args_target_gpu(()) is True
    with generation.assumed("sm100", rime=True):
        assert not generation.xla_lowers() and generation.lowering_platform() == "rime_cuda"
        assert generation.lowering_capability() is None and generation.rime_capability() == (10, 0)
        assert generation.rime_at_least(8, 9) and not generation.cuda_at_least(8, 9)
        assert compiling.args_target_gpu(()) is False
        assert mx_quantize.launched(mx_quantize.QUANTIZE, jax.ShapeDtypeStruct((128, 128), jnp.bfloat16),
                                    transpose=False, tiled=False)
        with jax.default_matmul_precision("highest"):
            fp32_case = recurrence_chunk.PortCase(
                varying=False, dtype=jnp.dtype(jnp.float32), key_width=64, heads=(4, 4, 64))
            assert not recurrence_chunk._port_precision(fp32_case)
        assert routed.routed_kernel(
            jax.ShapeDtypeStruct((64, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((32, 4), jnp.int32),
            jax.ShapeDtypeStruct((32, 4), jnp.float32),
            output=jnp.bfloat16,
        ) == "rime"

    assert "rime_cuda" not in restarts.XLA_GPU_PLATFORMS
    monkeypatch.setattr(jax, "default_backend", lambda: "rime_cuda")
    assert attention._jax_nn_algorithm(jnp.float16, None) == own_preset(jnp.float16)
    rime_b300 = generation.compile_only_gpus("sm103", 1, platform="rime_cuda")[0]
    rime_h100 = generation.compile_only_gpus("sm90", 1, platform="rime_cuda")[0]

    class PeerGpu:
        id = 1
        process_index = 1
        device_kind = rime_h100.device_kind

    monkeypatch.setattr(jax, "devices", lambda *a, **k: [rime_b300, PeerGpu()])
    with jax.default_device(rime_b300), pytest.raises(ValueError):
        generation.gpu_target()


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
    """Call-scoped `kernels.use(...="xla")` inside a traced function expires before compile; marking the
    forced-XLA op `rime_no_fusion` (`xla_passthrough`) keeps it on XLA under both
    `options.program(...).compiled(...)` and direct `jax.jit(...).lower(...).compile()` across `jax.grad`,
    `jax.vmap` (including closed NumPy operands), and static NumPy host scales, while keeping explicit
    `rime.*` composites and unmarked dots on Rime right beside it (an H100's, where Rime takes every
    product) and emitting no composite of its own under Rime PJRT (`rime_cuda`)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import norms
    from dew.nn.kernels import gemm, lowered as lowered_mod, options, xla_products
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 1)), ("data",))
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

    with compiling_for("sm90", mesh):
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
    with generation.assumed("sm90", rime=True):
        rime_pjrt_lowered = jax.jit(_inner_xla_only).lower(x, x)
    assert "stablehlo.composite" not in lowered_mod.operations(rime_pjrt_lowered)
    for compiled in (inner_compiled, direct_compiled):
        (mod,) = hlo.compiled_modules(compiled)
        calls = [op for op in hlo.instructions(mod) if op.custom_call_target == "__rime$kernel"]
        assert len(calls) == 2, calls
        assert not any(op.opcode == "call" for op in hlo.instructions(mod))
    assert not lowered_mod.reached_operations(inner_lowered, lowered_mod.rime_launch)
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
    # the marked local dot so `P(None, 'tp') @ P('tp', None)` stays on XLA too (row 20502).
    from jax.sharding import AxisType
    from sharded import collective_axes

    exp_mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 2)), ("data",),
                    axis_types=(AxisType.Explicit,))
    x_exp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                 sharding=NamedSharding(exp_mesh, PartitionSpec("data", None)))
    w_exp = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                 sharding=NamedSharding(exp_mesh, PartitionSpec()))
    with generation.assumed("sm90"), jax.set_mesh(exp_mesh):
        exp_compiled = jax.jit(_inner_xla_only).lower(x_exp, w_exp).compile()
    (exp_mod,) = hlo.compiled_modules(exp_compiled)
    assert not any(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(exp_mod))
    assert not collective_axes(exp_compiled, exp_mesh), collective_axes(exp_compiled, exp_mesh)


def test_a_forced_xla_call_stays_xlas_on_a_mesh_of_auto_axes():
    """A forced-XLA product over a mesh whose Auto axis splits its rows (`xla_passthrough`'s marker, which
    Shardy and the SPMD partitioner place as any operation): each device's dot, forward and backward, stays
    XLA's, marked `rime_no_fusion`, beside no Rime launch and no collective."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from sharded import collective_axes

    from dew._rime.composites.common import NO_FUSION
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 2)), ("data",), axis_types=(AxisType.Auto,))
    rows = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16,
                                sharding=NamedSharding(mesh, PartitionSpec("data", None)))
    whole = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
    with generation.assumed("sm103"), jax.set_mesh(mesh):
        forward = jax.jit(_inner_xla_only).lower(rows, whole).compile()
        backward = jax.jit(jax.grad(_inner_xla_grad, argnums=0)).lower(rows, whole).compile()
    for compiled in (forward, backward):
        (module,) = hlo.compiled_modules(compiled)
        found = list(hlo.instructions(module))
        assert not any(op.custom_call_target == "__rime$kernel" for op in found)
        products = [op for op in found if op.opcode == "dot" or (op.custom_call_target or "").startswith(
            "__cublas$")]
        assert products and all(dict(op.proto.frontend_attributes.map).get(NO_FUSION) == "1"
                                for op in products), products
        assert not collective_axes(compiled, mesh), collective_axes(compiled, mesh)


def test_a_forced_xla_norm_marks_none_of_the_stream_it_forwards():
    """A forced-XLA pre-norm of a product's stream (`norms.stream_rms_normalized`, `implementation="xla"`,
    no branch: the stream returned as it came), both outputs live, compiled for a B300: the norm's own
    operations carry `rime_no_fusion`, the product before it none, its dot Rime's Stage 5 fusion's to take,
    however the marked lowering returns the stream it forwards."""
    import jax
    import jax.numpy as jnp
    from kernel_compile import lowered_for

    from dew._rime.composites.common import NO_FUSION
    from dew.nn import norms
    from dew.nn.kernels import compiling
    from dew.telemetry import hlo

    def step(x, w, scale):
        return norms.stream_rms_normalized(x @ w, None, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                           scale_after_cast=False, fp32_statistics=True, implementation="xla")

    held = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    with generation.assumed("sm103"):
        compiled = compiling.xla_compiled(
            lowered_for(step, (held, held, jax.ShapeDtypeStruct((256,), jnp.bfloat16)), "sm103"), None)
    (module,) = hlo.compiled_modules(compiled)
    found = list(hlo.instructions(module))
    products = [op for op in found
                if op.opcode == "dot" or (op.custom_call_target or "").startswith("__cublas$")]
    marked = [op for op in found if dict(op.proto.frontend_attributes.map).get(NO_FUSION) == "1"]
    assert products and marked, found
    assert not any(dict(op.proto.frontend_attributes.map).get(NO_FUSION) == "1" for op in products), products


def test_a_forced_xla_grouped_product_stays_marked_through_xlas_ragged_fallback():
    """A call-scoped forced-XLA BF16 grouped product (`gemm` of 256 rows over four 256x256 experts,
    `grouped_matmul="xla"`), forward and backward, compiled for a B300 with XLA's ragged-dot fusion and
    Triton ragged dot off, so its ragged dots expand into loops of dense group dots (`RaggedDotRewriter`):
    every dot or cuBLAS call it leaves, within those loops too, carries `rime_no_fusion`, and Rime's Stage 5
    fusion took none: the module launches no kernel of Rime's."""
    import jax
    import jax.numpy as jnp
    from kernel_compile import lowered_for

    from dew._rime.composites.common import NO_FUSION
    from dew.nn.kernels import compiling
    from dew.nn.kernels.gemm import gemm
    from dew.telemetry import hlo

    def forward(x, w, sizes):
        with generation.chosen(grouped_matmul="xla"):
            return gemm(x, w, sizes, out_dtype=jnp.bfloat16)

    def backward(x, w, sizes):
        return jax.grad(lambda x, w: jnp.sum(forward(x, w, sizes).astype(jnp.float32)), argnums=(0, 1))(x, w)

    held = (jax.ShapeDtypeStruct((256, 256), jnp.bfloat16), jax.ShapeDtypeStruct((4, 256, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((4,), jnp.int32))
    options = {"xla_gpu_experimental_use_ragged_dot_fusion": False,
               "xla_gpu_experimental_triton_ragged_dot": False}
    for fn in (forward, backward):
        with generation.assumed("sm103"):
            compiled = compiling.xla_compiled(lowered_for(fn, held, "sm103"), options)
        (module,) = hlo.compiled_modules(compiled)
        found = list(hlo.instructions(module))
        assert not [op.name for op in found if op.custom_call_target == "__rime$kernel"], fn.__name__
        products = [op for op in found
                    if op.opcode == "dot" or (op.custom_call_target or "").startswith("__cublas$")]
        assert products and all(dict(op.proto.frontend_attributes.map).get(NO_FUSION) == "1"
                                for op in products), [op.name for op in products]


def test_a_rime_launch_chosen_within_a_forced_xla_call_stays_rimes():
    """A forced-XLA norm (`xla_passthrough`'s marker) whose activation chooses Rime's GEMM itself
    (`kernels.use(grouped_matmul="rime")`): the GEMM's launch is marked fusible and stays Rime's, the norm's
    own arithmetic marked around it."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew._rime.composites.common import NO_FUSION
    from dew.nn import norms
    from dew.nn.kernels import gemm
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 1)), ("data",))
    rows = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
    weight = np.eye(256, dtype=np.float32)

    def projected(y):
        # The norm's float32 row, multiplied and summed in bf16 as the GEMM takes it.
        with kernels.use(grouped_matmul="rime"):
            return gemm.gemm(y.astype(jnp.bfloat16), jnp.asarray(weight, jnp.bfloat16),
                             out_dtype=jnp.bfloat16).astype(y.dtype)

    def normed(x):
        return norms.stream_rms_normalized(x, None, jnp.ones((256,), jnp.float32), 1e-6, x.dtype,
                                           scale_offset=False, scale_after_cast=False, fp32_statistics=True,
                                           implementation="xla", activation=projected)[1]

    with compiling_for("sm103", mesh):
        compiled = jax.jit(normed).lower(rows).compile()
    (module,) = hlo.compiled_modules(compiled)
    found = list(hlo.instructions(module))
    launches = [op for op in found if op.custom_call_target == "__rime$kernel"]
    assert launches and not any(dict(op.proto.frontend_attributes.map).get(NO_FUSION) == "1"
                                for op in launches)
    assert any(dict(op.proto.frontend_attributes.map).get(NO_FUSION) == "1" for op in found
               if op.custom_call_target != "__rime$kernel")


def test_explicit_tp_xla_passthrough_and_gemm_t():
    """Explicit TP contractions (`P(None,'tp') @ P('tp',None)`, `gemm.gemm_t` on `P('tp',None)`, and
    2D `P('fsdp','tp') @ P('tp','fsdp')`) keep local dots marked `rime_no_fusion` and run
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


_EXPLICIT_ALIGNMENT_SCRIPT = """
import json, jax, jax.numpy as jnp, numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from dew import kernels
from dew.nn import sharding
from dew.nn.kernels import gemm, lowered, xla_products

devs = np.array(jax.devices()[:4])
m2 = Mesh(devs.reshape(2, 2), ("fsdp", "tp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
df = Mesh(devs.reshape(2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
tp = Mesh(devs[:2], ("tp",), axis_types=(AxisType.Explicit,))
rng = np.random.default_rng(7)
mk = lambda *s: jnp.asarray(rng.integers(-4, 5, size=s) / 4.0, jnp.bfloat16)
a2, b2, dead2, c2 = mk(16, 16), mk(16, 16), mk(16, 16), mk(16, 16)
a3, b3 = mk(8, 4, 8), mk(8, 8, 4)
cot2 = jnp.asarray(rng.integers(-4, 5, size=(16, 16)) / 4.0, jnp.float32)
cot_p0 = jnp.asarray(rng.integers(-4, 5, size=(16, 16)) / 4.0, jnp.float32)
cot_p1 = jnp.asarray(rng.integers(-4, 5, size=(16, 16)) / 4.0, jnp.float32)
put = lambda arr, m, *spec: jax.device_put(arr, NamedSharding(m, PartitionSpec(*spec)))
def fgemm(x, w):
    with kernels.use(grouped_matmul="xla"):
        return gemm.gemm(x, w, out_dtype=jnp.bfloat16)
fgrad = lambda x, w, ct: jax.grad(lambda p, q: jnp.sum(fgemm(p, q).astype(jnp.float32) * ct), (0, 1))(x, w)
def fbatched(x, w):
    with kernels.use(grouped_matmul="xla"):
        return xla_products.xla_contracted_dot(x, w, dimension_numbers=(((2,), (1,)), ((0,), (0,))))
def fred(x, w, dead, ct, force=True):
    def loss(p, q, d):
        gq = sharding.gathered_over(q, PartitionSpec("fsdp", None), "fsdp")
        gd = sharding.gathered_over(d, PartitionSpec("fsdp", None), "fsdp")
        call = lambda: gemm.gemm(p, gq, paired=gd, out_dtype=jnp.bfloat16,
                                 out_dtypes=(jnp.bfloat16, jnp.bfloat16))[0]
        if force:
            with kernels.use(grouped_matmul="xla"):
                return jnp.sum(call().astype(jnp.float32) * ct)
        return jnp.sum(call().astype(jnp.float32) * ct)
    return jax.grad(loss, (0, 1, 2))(x, w, dead)
def fled_paired(x, w0, w1, c0, c1):
    def loss(p, q0, q1):
        gp = sharding.gathered_over(p, PartitionSpec("fsdp", None), "fsdp")
        with kernels.use(grouped_matmul="xla"):
            y0, y1 = gemm.gemm(gp, q0, paired=q1, out_dtype=jnp.bfloat16,
                               out_dtypes=(jnp.bfloat16, jnp.bfloat16))
        return jnp.sum(y0.astype(jnp.float32) * c0 + y1.astype(jnp.float32) * c1)
    return jax.grad(loss, (0, 1, 2))(x, w0, w1)
ref_mm = a2.astype(jnp.float32) @ b2.astype(jnp.float32)
ref_g = jax.grad(lambda p, q: jnp.sum((p.astype(jnp.float32) @ q.astype(jnp.float32)) * cot2), (0, 1))(a2, b2)
ref_p = jax.grad(lambda p, q0, q1: jnp.sum(
    (p.astype(jnp.float32) @ q0.astype(jnp.float32)) * cot_p0
    + (p.astype(jnp.float32) @ q1.astype(jnp.float32)) * cot_p1),
    (0, 1, 2))(a2, b2, c2)
ref_pr = jax.grad(lambda p, q0, q1: jnp.sum(
    (p.astype(jnp.float32) @ q0.astype(jnp.float32)) * cot_p0
    + (p.astype(jnp.float32) @ q1.astype(jnp.float32)) * cot_p1),
    (0, 1, 2))(a2, c2, b2)
ref_bmm = jax.lax.dot_general(a3.astype(jnp.float32), b3.astype(jnp.float32), (((2,), (1,)), ((0,), (0,))))
with jax.set_mesh(m2):
    c2_m2 = put(cot2, m2)
    cp0_m2, cp1_m2 = put(cot_p0, m2), put(cot_p1, m2)
    rev_out = jax.jit(fgemm)(put(a2, m2, None, ("fsdp", "tp")), put(b2, m2, ("tp", "fsdp"), None))
    ft_out = jax.jit(fgemm)(put(a2, m2, "fsdp", "tp"), put(b2, m2, "tp", "fsdp"))
    ft_g = jax.jit(fgrad)(put(a2, m2, "fsdp", "tp"), put(b2, m2, "tp", "fsdp"), c2_m2)
    b_rev = jax.jit(fbatched)(put(a3, m2, ("fsdp", "tp"), None, None),
                              put(b3, m2, ("tp", "fsdp"), None, None))
    red_g = jax.jit(fred)(put(a2, m2, "fsdp", None), put(b2, m2, "fsdp", None),
                          put(dead2, m2, "fsdp", None), c2_m2)
    rep_g = jax.jit(fred)(put(a2, m2), put(b2, m2, "fsdp", None), put(dead2, m2, "fsdp", None), c2_m2)
    lp_g = jax.jit(fled_paired)(put(a2, m2, "fsdp", None), put(b2, m2, None, "fsdp"), put(c2, m2),
                                cp0_m2, cp1_m2)
    lr_g = jax.jit(fled_paired)(put(a2, m2, "fsdp", None), put(c2, m2), put(b2, m2, None, "fsdp"),
                                cp0_m2, cp1_m2)
    lp_ops = lowered.operations(jax.jit(fled_paired).lower(
        put(a2, m2, "fsdp", None), put(b2, m2, None, "fsdp"), put(c2, m2), cp0_m2, cp1_m2))
    lr_ops = lowered.operations(jax.jit(fled_paired).lower(
        put(a2, m2, "fsdp", None), put(c2, m2), put(b2, m2, None, "fsdp"), cp0_m2, cp1_m2))
with jax.set_mesh(df):
    df_g = jax.jit(lambda p, q, d, ct: fred(p, q, d, ct, False))(
        put(a2, df, ("data", "fsdp"), None), put(b2, df, "fsdp", None),
        put(dead2, df, "fsdp", None), put(cot2, df))
with jax.set_mesh(tp):
    b_one = jax.jit(fbatched)(put(a3, tp, "tp", None, None), put(b3, tp))
    free_out = jax.jit(fgemm)(put(a2, tp, "tp", None), put(b2, tp, None, "tp"))
    free_g = jax.jit(fgrad)(put(a2, tp, "tp", None), put(b2, tp, None, "tp"), put(cot2, tp))
err = lambda x, y: float(np.max(np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32))))
print(json.dumps({
    "errs": {
        "rev": err(rev_out, ref_mm), "ft": err(ft_out, ref_mm), "b1": err(b_one, ref_bmm),
        "br": err(b_rev, ref_bmm), "fr": err(free_out, ref_mm),
        "ft0": err(ft_g[0], ref_g[0]), "ft1": err(ft_g[1], ref_g[1]),
        "red0": err(red_g[0], ref_g[0]), "red1": err(red_g[1], ref_g[1]),
        "rep0": err(rep_g[0], ref_g[0]), "rep1": err(rep_g[1], ref_g[1]),
        "df0": err(df_g[0], ref_g[0]), "df1": err(df_g[1], ref_g[1]),
        "fr0": err(free_g[0], ref_g[0]), "fr1": err(free_g[1], ref_g[1]),
        "lp0": err(lp_g[0], ref_p[0]), "lp1": err(lp_g[1], ref_p[1]), "lp2": err(lp_g[2], ref_p[2]),
        "lr0": err(lr_g[0], ref_pr[0]), "lr1": err(lr_g[1], ref_pr[1]), "lr2": err(lr_g[2], ref_pr[2]),
    },
    "dead": [float(np.max(np.abs(np.asarray(red_g[2], np.float32)))),
             float(np.max(np.abs(np.asarray(rep_g[2], np.float32)))),
             float(np.max(np.abs(np.asarray(df_g[2], np.float32))))],
    "paired_ar": [lp_ops.count("stablehlo.all_reduce"), lr_ops.count("stablehlo.all_reduce")],
    "specs": [list(g.sharding.spec) for g in (
        ft_g[0], ft_g[1], red_g[0], red_g[1], red_g[2], rep_g[0], rep_g[1], rep_g[2],
        df_g[0], df_g[1], df_g[2], lp_g[0], lp_g[1], lp_g[2], lr_g[0], lr_g[1], lr_g[2],
        free_g[0], free_g[1])],
}))
"""


def test_explicit_contraction_alignment_numerics(tmp_path):
    """Non-uniform 4-device Explicit numerical verification of `contracted_placement` and `as_given`
    against unsharded references: reversed compound axes, batched dots, 2D Explicit products, mixed
    data+FSDP and replicated reduced weights, paired orders, and free-axis collision gradients."""
    from process_support import fresh

    got = fresh(_EXPLICIT_ALIGNMENT_SCRIPT, cache_dir=tmp_path / "cache", platforms="cpu",
                variables={"CUDA_VISIBLE_DEVICES": ""},
                flags="--xla_force_host_platform_device_count=4")
    assert all(v <= 0.0625 for v in got["errs"].values()), got
    assert got["dead"] == [0.0, 0.0, 0.0], got
    assert got["paired_ar"] == [0, 0], got
    assert got["specs"] == [
        ["fsdp", "tp"], ["tp", "fsdp"], ["fsdp", None], ["fsdp", None], ["fsdp", None],
        [None, None], ["fsdp", None], ["fsdp", None],
        [["data", "fsdp"], None], ["fsdp", None], ["fsdp", None],
        ["fsdp", None], [None, "fsdp"], [None, None], ["fsdp", None], [None, None], [None, "fsdp"],
        ["tp", None], [None, "tp"],
    ], got


def test_explicit_reduced_paired_prologue_grouped_and_vmap_numerics(tmp_path):
    """Covers row 20543 F1-F4 on 8-device 3D Explicit `(fsdp, tp, sp)` and 2-device Explicit `fsdp`:
    paired conflicting partitions (with and without scatter), `Hook(neg)` prologue pullback, reduced
    grouped banks/LHS (including straddling group sizes and compound `tp,fsdp`), and `vmap` pullback."""
    from process_support import fresh

    script = """
import json, jax, jax.numpy as jnp, numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from dew import kernels
from dew.nn import sharding
from dew.nn.kernels import gemm, lowered
from dew.nn.kernels.hooks import Hook

devs = np.array(jax.devices()[:8])
m3 = Mesh(devs.reshape(2, 2, 2), ("fsdp", "tp", "sp"), axis_types=(AxisType.Explicit,) * 3)
m2 = Mesh(devs[:4].reshape(2, 2), ("fsdp", "tp"), axis_types=(AxisType.Explicit,) * 2)
m1 = Mesh(devs[:2], ("fsdp",), axis_types=(AxisType.Explicit,))
rng, bf16, f32 = np.random.default_rng(19), jnp.bfloat16, jnp.float32
mk = lambda *s: jnp.asarray(rng.integers(-4, 5, size=s) / 4.0, bf16)
mkf = lambda *s: jnp.asarray(rng.integers(-4, 5, size=s) / 4.0, f32)
a2, b2, c2 = mk(16, 16), mk(16, 16), mk(16, 16)
bank, bank2, a_bat = mk(2, 16, 16), mk(2, 16, 16), mk(2, 16, 16)
cot2, cot_p0, cot_p1, cot_b = mkf(16, 16), mkf(16, 16), mkf(16, 16), mkf(2, 16, 16)
gs, gs_s = jnp.array([8, 8], jnp.int32), jnp.array([5, 11], jnp.int32)
perm = jnp.arange(15, -1, -1, jnp.int32)
put = lambda arr, m, *spec: jax.device_put(arr, NamedSharding(m, P(*spec)))
err = lambda x, y: float(np.max(np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32))))
J, G, F, rd = jax.jit, jax.grad, lambda a: a.astype(f32), jax.lax.ragged_dot
def f1_fn(p, q0, q1, ct0, ct1):
    gp = sharding.gathered_over(p, P("fsdp", None), "fsdp")
    with kernels.use(grouped_matmul="xla"):
        y0, y1 = gemm.gemm(gp, q0, paired=q1, out_dtype=bf16, out_dtypes=(bf16, bf16))
    return jnp.sum(F(y0) * ct0 + F(y1) * ct1)
def f1_sc(p, w0, w1, sizes, sc, ct0, ct1):
    gp = sharding.gathered_over(p, P("fsdp", None), "fsdp")
    with kernels.use(grouped_matmul="xla"):
        y0, y1 = gemm.gemm(gp, w0, group_sizes=sizes, paired=w1, scatter=sc,
                           out_dtype=bf16, out_dtypes=(bf16, bf16))
    return jnp.sum(F(y0) * ct0 + F(y1) * ct1)
def f2_fn(p, q, ct):
    gp = sharding.gathered_over(p, P("fsdp", None), "fsdp")
    with kernels.use(grouped_matmul="xla", prologue_pullback="xla"):
        return jnp.sum(F(gemm.gemm(gp, q, prologue=Hook(jax.lax.neg), out_dtype=bf16)) * ct)
def f3_bank(p, w, sizes, ct, spec=P(None, "fsdp", None)):
    gw = sharding.gathered_over(w, spec, "fsdp")
    with kernels.use(grouped_matmul="xla"):
        return jnp.sum(F(gemm.gemm(p, gw, group_sizes=sizes, out_dtype=bf16)) * ct)
def f3_lhs(p, w, sizes, ct, spec=P("fsdp", None)):
    gp = sharding.gathered_over(p, spec, "fsdp")
    with kernels.use(grouped_matmul="xla"):
        return jnp.sum(F(gemm.gemm(gp, w, group_sizes=sizes, out_dtype=bf16)) * ct)
def f4_vmap(pb, q, ct):
    gp = sharding.gathered_over(pb, P(None, "fsdp", None), "fsdp")
    with kernels.use(grouped_matmul="xla"):
        return jnp.sum(F(jax.vmap(lambda p: gemm.gemm(p, q, out_dtype=bf16))(gp)) * ct)
r1 = G(lambda p, q0, q1: jnp.sum((F(p) @ F(q0)) * cot_p0 + (F(p) @ F(q1)) * cot_p1), (0, 1, 2))(a2, b2, c2)
r1s = G(lambda p, w0, w1: jnp.sum(rd(F(p), F(w0), gs)[perm] * cot_p0 + rd(F(p), F(w1), gs)[perm] * cot_p1),
        0)(a2, bank, bank2)
r2 = G(lambda p, q: jnp.sum(((-F(p)) @ F(q)) * cot2), (0, 1))(a2, b2)
r3 = G(lambda p, w: jnp.sum(rd(F(p), F(w), gs) * cot2), (0, 1))(a2, bank)
r3s = G(lambda p, w: jnp.sum(rd(F(p), F(w), gs_s) * cot2), (0, 1))(a2, bank)
r4 = G(lambda pb, q: jnp.sum(jax.vmap(lambda p: F(p) @ F(q))(pb) * cot_b), (0, 1))(a_bat, b2)
with jax.set_mesh(m3):
    pa3 = put(a2, m3, "fsdp", None)
    cp0_m3, cp1_m3 = put(cot_p0, m3), put(cot_p1, m3)
    g1 = J(G(f1_fn, (0, 1, 2)))(pa3, put(b2, m3, "tp", "fsdp"), put(c2, m3, "sp", "fsdp"), cp0_m3, cp1_m3)
    g1s = J(G(f1_sc, 0))(pa3, put(bank, m3, None, "tp", "fsdp"),
                         put(bank2, m3, None, "sp", "fsdp"), put(gs, m3), put(perm, m3), cp0_m3, cp1_m3)
with jax.set_mesh(m2):
    c_m2 = put(cot2, m2)
    g3c = J(G(lambda p, w, s, ct: f3_lhs(p, w, s, ct, P(("tp", "fsdp"), None)), (0, 1)))(
        put(a2, m2, ("tp", "fsdp"), None), put(bank, m2, None, None, ("tp", "fsdp")),
        put(gs, m2), c_m2)
    g3tp = J(G(lambda p, w, s, ct: f3_bank(p, w, s, ct, P(None, "fsdp", "tp")), (0, 1)))(
        put(a2, m2, "fsdp", None), put(bank, m2, None, "fsdp", "tp"),
        put(gs_s, m2), c_m2)
with jax.set_mesh(m1):
    pa1, pb1 = put(a2, m1, "fsdp", None), put(bank, m1, None, "fsdp", None)
    c_m1 = put(cot2, m1)
    g2 = J(G(f2_fn, (0, 1)))(pa1, put(b2, m1, None, "fsdp"), c_m1)
    g3b = J(G(f3_bank, (0, 1)))(pa1, pb1, put(gs, m1), c_m1)
    g3bs = J(G(f3_bank, (0, 1)))(pa1, pb1, put(gs_s, m1, "fsdp"), c_m1)
    f3b_ops = lowered.operations(J(G(f3_bank, (0, 1))).lower(pa1, pb1, put(gs_s, m1, "fsdp"), c_m1))
    g3l = J(G(f3_lhs, (0, 1)))(pa1, put(bank, m1, None, None, "fsdp"), put(gs_s, m1, "fsdp"), c_m1)
    pbat, pq = put(a_bat, m1, None, "fsdp", None), put(b2, m1, None, "fsdp")
    cb1 = put(cot_b, m1)
    g4 = J(G(f4_vmap, (0, 1)))(pbat, pq, cb1)
    vmap_ops = lowered.operations(J(G(f4_vmap, (0, 1))).lower(pbat, pq, cb1))
print(json.dumps({
    "errs": {
        "f1_0": err(g1[0], r1[0]), "f1_1": err(g1[1], r1[1]), "f1_2": err(g1[2], r1[2]), "f1s": err(g1s, r1s),
        "f2_0": err(g2[0], r2[0]), "f2_1": err(g2[1], r2[1]),
        "f3b_0": err(g3b[0], r3[0]), "f3b_1": err(g3b[1], r3[1]),
        "f3bs_0": err(g3bs[0], r3s[0]), "f3bs_1": err(g3bs[1], r3s[1]),
        "f3l_0": err(g3l[0], r3s[0]), "f3l_1": err(g3l[1], r3s[1]),
        "f3c_0": err(g3c[0], r3[0]), "f3c_1": err(g3c[1], r3[1]),
        "f3tp_0": err(g3tp[0], r3s[0]), "f3tp_1": err(g3tp[1], r3s[1]),
        "f4_0": err(g4[0], r4[0]), "f4_1": err(g4[1], r4[1]),
    },
    "ars": [f3b_ops.count("stablehlo.all_reduce"), vmap_ops.count("stablehlo.all_reduce")],
    "specs": [list(x.sharding.spec) for x in (
        g1[0], g1[1], g1[2], g1s, g2[0], g2[1], g3b[0], g3b[1], g3bs[0], g3bs[1],
        g3l[0], g3l[1], g3c[0], g3c[1], g3tp[0], g3tp[1], g4[0], g4[1])],
}))
"""
    got = fresh(script, cache_dir=tmp_path / "cache", platforms="cpu",
                variables={"CUDA_VISIBLE_DEVICES": ""},
                flags="--xla_force_host_platform_device_count=8")
    assert all(v <= 0.0625 for v in got["errs"].values()), got
    assert got["ars"] == [0, 0], got
    assert got["specs"] == [
        ["fsdp", None], ["tp", "fsdp"], ["sp", "fsdp"], ["fsdp", None],
        ["fsdp", None], [None, "fsdp"], ["fsdp", None], [None, "fsdp", None],
        ["fsdp", None], [None, "fsdp", None], ["fsdp", None], [None, None, "fsdp"],
        [["tp", "fsdp"], None], [None, None, ["tp", "fsdp"]],
        ["fsdp", None], [None, "fsdp", "tp"], [None, "fsdp", None], [None, "fsdp"],
    ], got


def test_xla_passthrough_operand_cuda_option_keys_and_traced_norm_eps():
    """Covers rows 20504, 20505, and 20506 (+ F2 parameter barrier):
    - Operand-sharded `compile_only_gpus('sm90')` direct `jax.jit` (with no ambient `assumed()` /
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

    mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 1)), ("data",))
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
    with compiling_for("sm90", mesh):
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

    with compiling_for("sm90", mesh), compiling.compiled_once():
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

    with compiling_for("sm90", mesh):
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
    import contextlib

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.kernels import compiling, options
    from dew.telemetry import hlo

    mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 1)), ("data",))
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
    jitted_dot = options.jit(lambda a, b: a @ b)
    fetched_dot = options.Fetched(options.jit(lambda a, b: (a @ b) + (a @ b)))
    no_rime = options.without_pass(None, options.RIME_REWRITER_PASS)
    fusion_only = {options.DISABLED_PASSES: options.RIME_FUSION_PASS}
    fusion_and_cse = {options.DISABLED_PASSES: f"{options.RIME_FUSION_PASS},cse"}
    with compiling_for("sm90", mesh):
        default_ctx = jitted_dot.execution_context()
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
        assert len({default_ctx, ctx_fusion, ctx_cse}) == 3 and key_fusion != key_cse
        assert tgt_fusion is not None and tgt_cse is not None
        def _disabled_passes(opts: dict[str, object]) -> set[str]:
            raw = str(opts.get(options.DISABLED_PASSES, ""))
            return {name.strip() for name in raw.split(",") if name.strip()}

        assert "cse" not in _disabled_passes(tgt_fusion)
        assert "cse" in _disabled_passes(tgt_cse)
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
    fetched_runs: list[jax.stages.Compiled] = []

    @contextlib.contextmanager
    def _record_fetched(_program, executable, _args, _kwargs):
        fetched_runs.append(executable)
        yield

    with options.running(_record_fetched):
        with options.compiled_with(fusion_only):
            out_fusion = fetched_dot(cpu_a, cpu_a)
            fetched_dot(cpu_a, cpu_a)
        with options.compiled_with(fusion_and_cse):
            out_cse = fetched_dot(cpu_a, cpu_a)
            fetched_dot(cpu_a, cpu_a)
        out_default = fetched_dot(cpu_a, cpu_a)
    exe_f1, exe_f2, exe_c1, exe_c2, exe_def = fetched_runs
    assert exe_f1 is exe_f2 and exe_c1 is exe_c2
    assert len({exe_f1, exe_c1, exe_def}) == 3
    def dots_of(exe):
        return sum(op.opcode == "dot" for op in hlo.instructions(hlo.compiled_modules(exe)[0]))
    assert dots_of(exe_f1) == 1 and dots_of(exe_c1) == 2 and dots_of(exe_def) == 1
    expected_sum = (cpu_a @ cpu_a) + (cpu_a @ cpu_a)
    assert np.array_equal(out_fusion, expected_sum) and np.array_equal(out_cse, expected_sum)
    assert np.array_equal(out_default, expected_sum)
    for exe in (warm_xla_exe, xla_pass[0].executable):
        assert not any(op.custom_call_target == "__rime$kernel"
                       for op in hlo.instructions(hlo.compiled_modules(exe)[0]))
    for exe in (warm_rime_exe, rime_pass[0].executable):
        assert any(op.custom_call_target == "__rime$kernel"
                   for op in hlo.instructions(hlo.compiled_modules(exe)[0]))


def test_an_fp32_product_asked_whole_hands_its_declaration_to_the_portable_product_unless_named():
    """An fp32 GEMM (`kernels.gemm.gemm`) at 'highest' traced for an H100, whose Rime kernels multiply fp32
    operands in TF32: its declaration alone refuses them (`product.TF32`, `Product.declared_alone`), so
    unnamed its route hands the call to XLA's product, as a step's routes read a hand-off (by design, no gap),
    and named it raises that refusal."""
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import selection
    from dew.nn.kernels.gemm import gemm

    rows = jax.ShapeDtypeStruct((256, 64), jnp.float32)
    matrix = jax.ShapeDtypeStruct((64, 128), jnp.float32)

    def product(rows, matrix):
        return gemm(rows, matrix, out_dtype=jnp.float32)

    with generation.assumed("sm90"), jax.default_matmul_precision("highest"):
        with generation.routes() as taken:
            jax.eval_shape(product, rows, matrix)
        with generation.chosen(grouped_matmul="rime"), pytest.raises(selection.KernelRefused):
            jax.eval_shape(product, rows, matrix)
    grouped = [(route.kernel, route.refusal) for route in taken
               if route.choice is generation.Choice.GROUPED_MATMUL]
    assert grouped and all(kernel == "xla" and refusal is not None
                           and (refusal.code, refusal.kind) == ("declaration", "handoff")
                           for kernel, refusal in grouped), grouped


@pytest.mark.parametrize("derived", [False, True], ids=["asked", "derived"])
def test_an_fp32_transposed_product_at_highest_hands_off_unnamed_and_refuses_named_asked(derived):
    """An fp32 transposed product (`kernels.gemm.gemm_t`) at 'highest' traced for an H100, a reverse pass's
    (`derived`) or asked for of its own: its declaration alone refuses Rime's TF32 kernels, settled before a
    derivative's hand-off (`grouped_matmul._rime_direction`), so unnamed it hands the call to XLA's product
    on the declaration whatever its role. Named onto Rime, asked for of its own it raises the product's
    refusal, never handed to XLA under the name; a reverse pass's is the ordinary derivative product's."""
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import selection
    from dew.nn.kernels.gemm import gemm_t

    rows = jax.ShapeDtypeStruct((256, 64), jnp.float32)
    cotangent = jax.ShapeDtypeStruct((256, 128), jnp.float32)

    def transposed(rows, cotangent):
        return gemm_t(rows, cotangent, None, out_dtype=jnp.float32, derived=derived)

    def grouped(taken):
        return [(route.kernel, route.refusal) for route in taken
                if route.choice is generation.Choice.GROUPED_MATMUL]

    with generation.assumed("sm90"), jax.default_matmul_precision("highest"):
        with generation.routes() as unnamed:
            jax.eval_shape(transposed, rows, cotangent)
        with generation.chosen(grouped_matmul="rime"):
            if derived:
                with generation.routes() as named:
                    jax.eval_shape(transposed, rows, cotangent)
            else:
                with pytest.raises(selection.KernelRefused) as refused:
                    jax.eval_shape(transposed, rows, cotangent)
    if derived:
        assert grouped(named) and all(kernel == "xla" and refusal is not None
                                      and (refusal.code, refusal.kind) == ("direction", "handoff")
                                      for kernel, refusal in grouped(named)), grouped(named)
    else:
        assert refused.value.first.code == "product", refused.value.first
    assert grouped(unnamed) and all(kernel == "xla" and refusal is not None
                                    and (refusal.code, refusal.kind) == ("declaration", "handoff")
                                    for kernel, refusal in grouped(unnamed)), grouped(unnamed)



@pytest.mark.parametrize("derived", [False, True], ids=["asked", "derived"])
def test_a_row_sharded_transposed_product_named_onto_rime_hands_off_derived_and_refuses_asked(derived):
    """A bf16 transposed product (`kernels.gemm.gemm_t`) of rows an Explicit axis splits over two
    compile-only H100s (`P('data', None)`), named onto Rime, whose kernels see whole arrays alone
    ('placement'): a reverse pass's (`derived`) is the ordinary derivative product's, its route holding the
    hand-off, its declaration asked before it alone; one asked for of its own raises the placement refusal."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import selection
    from dew.nn.kernels.gemm import gemm_t

    mesh = Mesh(np.array(generation.compile_only_gpus("sm90", 2)), ("data",), axis_types=(AxisType.Explicit,))
    split = NamedSharding(mesh, PartitionSpec("data", None))
    rows = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16, sharding=split)
    cotangent = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16, sharding=split)

    def transposed(rows, cotangent):
        return gemm_t(rows, cotangent, None, out_dtype=jnp.bfloat16, derived=derived)

    with (generation.assumed("sm90"), jax.set_mesh(mesh), jax.default_matmul_precision("default"),
          generation.chosen(grouped_matmul="rime")):
        if derived:
            with generation.routes() as taken:
                jax.eval_shape(transposed, rows, cotangent)
        else:
            with pytest.raises(selection.KernelRefused) as refused:
                jax.eval_shape(transposed, rows, cotangent)
    if derived:
        grouped = [(route.kernel, route.refusal) for route in taken
                   if route.choice is generation.Choice.GROUPED_MATMUL]
        assert grouped and all(kernel == "xla" and refusal is not None
                               and (refusal.code, refusal.kind) == ("direction", "handoff")
                               for kernel, refusal in grouped), grouped
    else:
        assert refused.value.first.code == "placement", refused.value.first


def test_a_transposed_product_rime_does_not_take_named_onto_rime_refuses_asked_and_hands_off_derived():
    """A bf16 transposed product (`kernels.gemm.gemm_t`) into fp32 at 'highest' traced for an H100: its sums
    promoted apart (`product.promoted`), which Rime's GEMMs do not take (`grouped_matmul._rime_unfit`). Named
    onto Rime, asked for of its own it is a primal's and raises Rime's refusal; a reverse pass's
    (`derived`) is the ordinary derivative product's, XLA's, its route holding the hand-off."""
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import selection
    from dew.nn.kernels.gemm import gemm_t

    rows = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16)
    cotangent = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)

    def transposed(rows, cotangent, *, derived):
        return gemm_t(rows, cotangent, None, out_dtype=jnp.float32, derived=derived)

    with (generation.assumed("sm90"), jax.default_matmul_precision("highest"),
          generation.chosen(grouped_matmul="rime")):
        with pytest.raises(selection.KernelRefused) as refused:
            jax.eval_shape(functools.partial(transposed, derived=False), rows, cotangent)
        with generation.routes() as taken:
            jax.eval_shape(functools.partial(transposed, derived=True), rows, cotangent)
    assert refused.value.first.code == "rime", refused.value.first
    grouped = [(route.kernel, route.refusal) for route in taken
               if route.choice is generation.Choice.GROUPED_MATMUL]
    assert grouped and all(kernel == "xla" and refusal is not None
                           and (refusal.code, refusal.kind) == ("direction", "handoff")
                           for kernel, refusal in grouped), grouped
