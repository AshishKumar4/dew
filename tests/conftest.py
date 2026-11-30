import dataclasses
import gc
import hashlib
import http.server
import json
import logging
import os
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import timedelta
from pathlib import Path

import lane_environment
import apart_records
import check1_wire
import tier_wire

# The lane's environment, before JAX reads it.
os.environ.update(lane_environment.configured(os.environ))
# Probe: record every step HLO pass before JAX initializes its backend.
_probe_artifacts = os.environ.get("ARMADA_ARTIFACTS", ".")
os.environ.pop("DEW_XLA_CACHE_URL", None)
os.environ["DEW_TEST_NO_CACHE"] = "1"
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + f" --xla_dump_to={_probe_artifacts}/xla"
                           " --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*"
                           " --xla_dump_hlo_module_re=.*step.*").strip()

import hypothesis
import jax
import pytest
import remote_cache
from tool_support import load

from dew._cache import default_compilation_cache_dir, enable_compilation_cache

# The suite's Hypothesis profile (docs/design/testing.md): the same examples on every run, so a red
# reproduces anywhere; no example database; 50 generated examples, each under a soft 2 s deadline. A test
# whose examples compile sizes its own deadline and count from its measured runtime, within a test's 120 s
# with room for generation and shrinking. What Hypothesis stores besides (its constants and character
# caches) goes under the system temp directory, not the checkout.
os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", os.path.join(tempfile.gettempdir(), "hypothesis"))
hypothesis.settings.register_profile("dew", derandomize=True, database=None, deadline=timedelta(seconds=2),
                                     max_examples=50, print_blob=True)
hypothesis.settings.load_profile("dew")

# The suite compiles the same kernels every run, on both lanes, in every xdist
# worker. XLA's persistent cache is keyed by the executable, so a second run
# reuses the first one's compilations. DEW_TEST_NO_CACHE=1 measures the cold
# cost; the numbers in docs/performance.md were taken with it set.
_remote = None
_cached = False
if os.environ.get("DEW_TEST_NO_CACHE"):
    # JAX's own switch, which a run's setup reads too (`dew._cache.persist_compilations`), for this
    # process and the processes its tests start.
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    jax.config.update("jax_enable_compilation_cache", val=False)
else:
    _cache = default_compilation_cache_dir()
    if _cache:
        # A worker that keeps bundles of the shared cache below writes a directory of its own, so the
        # programs a bundle gains are that worker's whole writes, not another's half-written one; with no
        # shared cache the workers share one, each reading what another compiled (2026-11-02: a URL with no
        # token gave 16 workers 16 caches, 33 s a case against 4).
        if os.environ.get("PYTEST_XDIST_WORKER") and remote_cache.requested():
            _cache = os.path.join(_cache, os.environ["PYTEST_XDIST_WORKER"])
        enable_compilation_cache(_cache)
        # The processes its tests start (a checker run as a script, a CLI) compile into the same cache under
        # the same settings, so their programs reach the shared bundles below and their next run is warm
        # (2026-10-29, row 2323: tools/check_native_diffusion.py compiled cold each run, 139.6 s
        # against 43.3 s warm), as JAX's own switch reaches them under DEW_TEST_NO_CACHE.
        for _name in ("jax_compilation_cache_dir", "jax_persistent_cache_min_compile_time_secs",
                      "jax_persistent_cache_min_entry_size_bytes", "jax_persistent_cache_enable_xla_caches"):
            os.environ[_name.upper()] = str(getattr(jax.config, _name))
        _cached = True



def bundle(node) -> str:
    """The shared cache's bundle of `node`'s test file in this execution partition (`remote_cache.bundle`)."""
    return remote_cache.bundle(node.nodeid, node.config.getoption("ci_group", None),
                               os.environ.get("PYTEST_XDIST_WORKER"))


def _marks_named(config) -> bool:
    """Whether the run names its marks (`-m EXPR` or `-mEXPR`, an empty expression among them), on its command
    line, in PYTEST_ADDOPTS or in its configuration's addopts."""
    import shlex

    given = [*config.invocation_params.args, *shlex.split(os.environ.get("PYTEST_ADDOPTS", "")),
             *config.getini("addopts")]
    return any(arg.startswith("-m") and not arg.startswith("--") for arg in given)


def pytest_configure(config):
    """A run that names no marks selects as CI does (tools/armada/session.py's `SELECTION`): the
    network-marked tests, which reach the Hub and a GPU node's memory and run on the network lane (`ci.py
    gpu-lane --network`), set aside, counted as deselected. So a plain `pytest tests/test_x.py`, or an armada
    map of it, grades what CI grades, never a real checkpoint's download on a container's disk (gpt-oss-20b's
    filled one, 2026-10-31). A run that names its marks, an empty expression included, chooses. And a run that
    runs tests installs the shared compilation cache, before its collection restores the first bundle."""
    global _remote
    if not _marks_named(config):
        config.option.markexpr = load("session", "tools/armada").SELECTION[1]
    # On armada, where each task's container starts cold, a cache the tasks share (its bundles keyed by the
    # device, so installing it opens the backend): none for a collection that runs no test.
    if _cached and not config.option.collectonly:
        _remote = remote_cache.install_from_environment()


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    """Compile once before the first test, which fixes the flags set above: XLA parses XLA_FLAGS once, at
    the first compile, not when the backend opens, and a test that edits the variable, such as
    `without_deterministic_ops` or the apply_xla_flags tests, would otherwise hand its flags to the whole
    run whenever it happens to run first: the cuda lane then loses --xla_gpu_deterministic_ops and its
    bitwise checks see two compilations of one forward disagree. Here, not at import, so a process that only
    collects (CI's planner, a job's prepare) opens no backend and starts none of its threads."""
    if not session.config.option.collectonly:
        jax.jit(lambda x: x + 1)(0).block_until_ready()


def pytest_collection_finish(session):
    """The session's tests, of which a compile gate's process of its own runs those of one capability
    (`kernel_compile.compiled_apart`)."""
    apart_records.SESSION[:] = session.items


def pytest_runtest_logreport(report):
    """In a compile gate's process of its own, each test's outcome beside its records
    (`apart_records.reported`)."""
    apart_records.reported(report)


def pytest_collectstart(collector):
    """A module's bundle of the shared cache, restored as it is collected, before its tests run; none for a
    collection that runs no test (`--collect-only`, ci.py's `collect`), which installs no shared cache
    (`pytest_configure`) and compiles nothing a bundle holds (train 459: 6 GB of programs for 140 files none
    of whose tests ran, 735 s of a 54 s collection)."""
    if _remote is not None and isinstance(collector, pytest.Module):
        _remote.opened(bundle(collector))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Each file's programs join its bundle of the shared cache, written back after each run of its tests,
    every program they used so far; where a shared cache is installed, each test's programs compiled from
    its setup on (`remote_cache.RemoteCache.mark`) are counted at its teardown
    (`pytest_runtest_teardown`)."""
    if _remote is not None:
        _remote.opened(bundle(item))
        item.stash[_COMPILE_MARK] = _remote.mark()
    yield
    if _remote is not None and (nextitem is None or bundle(nextitem) != bundle(item)):
        _remote.closed(bundle(item))


_COMPILE_MARK = pytest.StashKey[tuple]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """A test's programs compiled that the shared cache did not hold, from its setup through its teardown, as
    its JUnit property `compiled` (where known): a test that compiled ran cold, its seconds a cold run's,
    which CI's durations record keeps apart (tools/armada/grading.py `compiled_cold`, row 7939). None is
    recorded where no shared cache is installed, so a local run's JUnit is as it was."""
    yield
    if _remote is not None and (mark := item.stash.get(_COMPILE_MARK, None)) is not None:
        compiled = _remote.compiled_since(mark)
        if compiled:
            item.user_properties.append(("compiled", compiled))


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """A sharded test's judge (`check1_wire.POOL`) judges the check-1 sites its map tasks' manifests name from
    their records and runs none of its body (`check1_judge.judged_from_records`): every assertion of the
    body ran in each map task, and a judge draws nothing. A test none of whose map tasks wrote a manifest,
    or one whose sites judge units of their own (`map_judge.sharded`), runs its body."""
    if os.environ.get(check1_wire.POOL):
        import check1_judge

        if check1_judge.judged_from_records(pyfuncitem.nodeid):
            return True
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if item.name != "test_a_run_whose_shapes_plan_their_copies_apart_steps_each_as_its_plan_reads":
        yield
        return
    from test_hr_sgd_dump_probe import arm_dumps

    with arm_dumps(item.module):
        outcome = yield
    if outcome.excinfo is None:
        outcome.force_exception(AssertionError("probe: read the successful SGD arms' pass dumps"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test the gate fails reports its findings as data (`reference_error.Finding`), the JUnit property
    `gate_findings`, a JSON list of each finding's leaf, rule, measure (an infinite one `Infinity`) and
    the phase it failed: what a promotion matches a candidate's failures to its parent's by."""
    outcome = yield
    # A part's test that failed in its prepare before any check-1 site (`compiled_ahead`) computed before its
    # sites, on a device that computes nothing: it is recorded where it did (`truths_ahead.UNPREPARED`, the
    # tier's list of unprepared tests read from these records alone, a ledger row each), and its run runs
    # it unprepared, compiling its sites on its GPU as a test outside a part does, every site judged; in one
    # that prepared any site, a site its prepare did not reach runs unprepared too (`truths_ahead.running`),
    # and one prepared at another commit or for other shapes is a red (`truths_ahead.MissingTruth`).
    # A test its prepare skipped (a cell no GPU of the node runs) computed nothing: its run skips it too.
    if (call.when == "call" and call.excinfo is not None
            and not call.excinfo.errisinstance(pytest.skip.Exception) and tier_wire.preparing()
            and (store := _sites_store(item)) is not None and not any(store.glob("*/site.json"))):
        where = recorded_unprepared(store, item.nodeid, call.excinfo)
        report = outcome.get_result()
        report.outcome, report.longrepr = "skipped", (str(item.path), item.location[1] or 0,
                                                      f"computes before its first check-1 site, at {where}: "
                                                      "its run runs it unprepared")
    elif call.when == "call" and judged_on_zeros(call.excinfo):
        # A check of what its prepared sites and arms gave, each finished: zeros in a prepare, which judges
        # nothing (`judged_on_zeros`); its run judges it, as a flow's cell's (`gpu_flow._deferred`).
        report = outcome.get_result()
        report.outcome, report.longrepr = "skipped", (str(item.path), item.location[1] or 0,
                                                      "checked its prepare's zeros: its run judges it")
    # A map task's sites of this test, written as its manifest once its call is done, whatever it ended in
    # (`map_judge.manifested`): its judge judges the test from them. Only a test that loaded the map judge
    # reached a site.
    judge = sys.modules.get("map_judge")
    if call.when == "call" and judge is not None:
        judge.manifested(item.nodeid)
    # Only a test that loaded the gate can raise its GateFailure: a skip or another failure loads none, so
    # the files whose tests skip are not keyed on the gate's every change in the test cache.
    gate = sys.modules.get("reference_error")
    if call.excinfo is not None and gate is not None and isinstance(call.excinfo.value, gate.GateFailure):
        found = ("gate_findings", json.dumps([{"leaf": finding.leaf, "rule": finding.rule,
                                               "measure": finding.measure, "phase": call.when}
                                              for finding in call.excinfo.value.findings]))
        # This phase's report, and the item's, which its teardown's report copies and the JUnit
        # report reads a test's properties from where only one phase fails.
        outcome.get_result().user_properties.append(found)
        item.user_properties.append(found)
    # A test whose judgement waits on units a later job draws (`map_judge.LaterUnits`, its asks written to
    # `check1_wire.LATER`), the JUnit property `later`: red until that job judges it.
    judge, flow = sys.modules.get("map_judge"), sys.modules.get("gpu_flow")
    raised = None if call.excinfo is None else call.excinfo.value
    if judge is not None and isinstance(raised, judge.LaterUnits):
        outcome.get_result().user_properties.append(("later", True))
        item.user_properties.append(("later", True))
    # A GPU flow's counts (`gpu_flow.REPORTED`), the JUnit property `cells`: a flow none of whose cells ran is
    # unqualified on the GPU it ran for, never green.
    if call.when == "call" and flow is not None and flow.REPORTED:
        counted = ("cells", json.dumps({key: sum(run[key] for run in flow.REPORTED)
                                        for key in ("passed", "failed", "skipped")}
                                       | {"device": flow.REPORTED[-1]["device"]}))
        flow.REPORTED.clear()
        outcome.get_result().user_properties.append(counted)
        item.user_properties.append(counted)
    # The gate's sites this test moved onto YNNPACK's fusions (`reference_error.SWITCHED`), the JUnit property
    # `ynn_switched`, so CI counts them where it reads a test's rows.
    if call.when == "call" and gate is not None and gate.SWITCHED:
        switched = ("ynn_switched", json.dumps(gate.SWITCHED))
        gate.SWITCHED.clear()
        outcome.get_result().user_properties.append(switched)
        item.user_properties.append(switched)
    # What the FP8 sites this test judged below a named arm measured (`fp8_below.BELOW`), the JUnit
    # property `fp8_below`: each form's ratio to that arm and to the dequantized reference, of a pass too.
    fp8 = sys.modules.get("fp8_below")
    if call.when == "call" and fp8 is not None and fp8.BELOW:
        below = ("fp8_below", json.dumps(fp8.BELOW))
        fp8.BELOW.clear()
        outcome.get_result().user_properties.append(below)
        item.user_properties.append(below)
    # A test of a process that computes as a user's does (`lane_environment.USERS_ARITHMETIC`, set for
    # tests/test_users_process.py's children) reports the arithmetic it ran in, the JUnit property
    # `users_arithmetic`: whether its programs trace wide, its default matmul precision and its devices.
    precision = sys.modules.get("dew.nn.precision")
    users = os.environ.get(lane_environment.USERS_ARITHMETIC) == "1"
    if call.when == "call" and users and precision is not None:
        import jax

        computed = ("users_arithmetic", json.dumps({
            "wide_cpu_arithmetic": precision.wide_cpu_arithmetic(),
            "matmul_precision": jax.config.jax_default_matmul_precision, "devices": jax.device_count()}))
        outcome.get_result().user_properties.append(computed)
        item.user_properties.append(computed)


def pytest_sessionfinish(session, exitstatus):
    if _remote is not None:
        _remote.drain()


UNPREPARED_RUN = pytest.StashKey[list]()
"""This run's tests run unprepared (`compiled_ahead`, `truths_ahead.UNPREPARED`): their records, in the
order they ran."""


AT_RUN_SITES = pytest.StashKey[list]()
"""This run's tests whose sites' programs their prepare left to the run to compile on its GPU
(`truths_ahead.AT_RUN`): their records, in the order they ran."""


def pytest_terminal_summary(terminalreporter):
    if _remote is not None:
        terminalreporter.write_line(_remote.summary())
    # Each test run unprepared, with every reason it gave, where and why (`truths_ahead.reasoned`).
    for record in terminalreporter.config.stash.get(UNPREPARED_RUN, []):
        terminalreporter.write_line(f"unprepared, its sites compiled on its GPU: {record['test']}")
        for reason in record["reasons"]:
            terminalreporter.write_line(f"  at {reason['where']}: {reason['error']}")
    # Each test whose programs its run compiled on its GPU as its prepare declared (`truths_ahead.AT_RUN`).
    for record in terminalreporter.config.stash.get(AT_RUN_SITES, []):
        for reason in record["reasons"]:
            terminalreporter.write_line(f"compiled at run on its GPU: {record['test']}: {reason['error']}")


def pytest_runtest_setup(item):
    marker = item.get_closest_marker("mesh")
    needed = marker.kwargs.get("devices", lane_environment.MESH_DEVICES) if marker else 0
    if jax.device_count() < needed:
        pytest.skip(f"needs a {needed}-device mesh; this run has "
                    f"{jax.device_count()} {jax.default_backend()} device(s)")
    # A GPU tier runs and prepares a file's gpu-marked tests alone (`tier_wire.GPU_TIER`); the file's other
    # tests are other lanes'. Skipped at setup, not deselected, so a file's split cuts and keys stay as
    # they are.
    if os.environ.get(tier_wire.GPU_TIER) == "1" and item.get_closest_marker("gpu") is None:
        pytest.skip("the GPU tier runs gpu-marked tests alone")
    users = os.environ.get(lane_environment.USERS_ARITHMETIC) == "1"
    if item.get_closest_marker("gpu") and users != bool(item.get_closest_marker("users_process")):
        # A GPU test runs in the process of its variant alone (tests/model_flows.py): XLA parses a process's
        # flags once, so a user's runs in the process the tier starts computing as a user's does, and every
        # other in the lane's; both select a file's tests alike, so the tier cuts its groups alike.
        pytest.skip("runs in the lane's process" if users else "runs in a process that computes as a user's "
                    f"does ({lane_environment.USERS_ARITHMETIC}=1)")
    # A GPU part's prepare, on its node's CPU (tests/model_flows.py), skips what the part's run skips on its
    # GPU, a test marked for another backend (a TPU's, the CPU lane's): a flow prepares there, and every other
    # test of the part's files compiles its check-1 sites' programs (`compiled_ahead`), the run running each
    # of them on its GPU; one that prepares none runs in the run. Prepared where its run skips it, a test
    # computed there and was filed unprepared (row 10169's cells, the TPU's ways of test_algebra_scaled).
    here = "gpu" if tier_wire.preparing() else jax.default_backend()
    for backend, device in (("gpu", "a cuda device"), ("tpu", "a tpu"), ("cpu", "the CPU lane")):
        marker = item.get_closest_marker(backend)
        if marker and here != backend:
            pytest.skip(marker.kwargs.get("reason", f"runs on {device}"))
    # A behavioral GPU test with no check-1 site, its programs compiled where its run reaches them (a training
    # run, a save across two meshes: values its own steps compute steer what it compiles next), declares so
    # (`compiles_at_run`, its reason): its part's prepare, whose device computes nothing, has nothing of it to
    # compile ahead and skips it, where its first computation was filed as a check-1 site's prepare missed
    # (rows 8310, 8097); its run runs it as any test's.
    if tier_wire.preparing() and (declared := item.get_closest_marker("compiles_at_run")) is not None:
        pytest.skip(f"compiles at run: {declared.kwargs['reason']}")


def judged_on_zeros(excinfo) -> bool:
    """Whether a test's failure (`excinfo`, None where it passed) is a check of what its GPU tier part's
    prepare gave in place of every site and arm it began, each finished (`CompiledTruths.judged_its_zeros`,
    a flow's cell's rule too): the zeros a prepared arm gives in a prepare (`reference_error.ahead_arm`),
    which judges nothing, its run judging it (rows 10169 on: a cell asserting a product's value failed its
    file's prepare). A failure before any site or arm is none (`pytest_runtest_makereport`'s unprepared), nor
    a skip, which fails nothing."""
    if excinfo is None or not tier_wire.preparing() or excinfo.errisinstance(pytest.skip.Exception):
        return False
    import store_wire

    store = store_wire.COMPILED.get()
    return store is not None and store.judged_its_zeros(excinfo.value)


def recorded_unprepared(store: Path, test: str, excinfo) -> str:
    """A test's failure in its prepare (`excinfo`) recorded unprepared in its `store`
    (`truths_ahead.unprepared`), and where it stood: the Check 1 site the failure escaped its identity
    (`truths_ahead.stopped_in`, the innermost site's), its line's text alone where it escaped none."""
    from truths_ahead import UNPREPARED, stopped_in, unprepared

    frames = [(str(entry.path), entry.lineno + 1) for entry in reversed(excinfo.traceback)]
    unprepared(store, test, frames, excinfo.exconly().splitlines()[0][:400], site=stopped_in(excinfo.value))
    return json.loads((store / UNPREPARED).read_text())["where"]


def _sites_store(item) -> Path | None:
    """A test's directory of its GPU tier part's store of programs compiled ahead (`compiled_ahead`), by its
    node id; None for a flow's (which opens its own), or outside a part with a store."""
    if item.get_closest_marker("prepares") is not None or tier_wire.TRUTHS not in os.environ:
        return None
    digest = hashlib.sha256(item.nodeid.encode()).hexdigest()[:24]
    return Path(os.environ[tier_wire.TRUTHS]) / "sites" / digest


def _named_records(request, directory: Path) -> None:
    """A store's records of what its test's run compiled on its GPU, into this run's summary: as its prepare
    declared (`truths_ahead.AT_RUN`), and unprepared, a site its prepare did not reach or an arm no statement
    names (`truths_ahead.UNPREPARED`, `truths_ahead.running`)."""
    from truths_ahead import AT_RUN, UNPREPARED

    for name, key in ((AT_RUN, AT_RUN_SITES), (UNPREPARED, UNPREPARED_RUN)):
        if (directory / name).exists():
            request.config.stash.setdefault(key, []).append(json.loads((directory / name).read_text()))


@pytest.fixture
def scanned_stacks():
    """The test's decoders scanning their stacks (`generation.chosen(layer_scan="scanned")`) for the whole
    test: a test of the scanned path while it is no default (row 4074)."""
    from dew.nn.kernels import generation

    with generation.chosen(layer_scan="scanned"):
        yield


@pytest.fixture
def stack_scan(request):
    """How the test's decoders compile their stacks (`generation.Choice.LAYER_SCAN`), its parameter:
    "scanned" or "plain", in effect for the whole test."""
    from dew.nn.kernels import generation

    with generation.chosen(layer_scan=request.param):
        yield request.param


@pytest.fixture(autouse=True)
def compiled_ahead(request):
    """A GPU tier part's test's check-1 sites on the part's store of programs compiled ahead
    (tests/truths_ahead.py, its own directory of the part's, `DEW_TIER_TRUTHS`), a gpu-marked test's, the
    only kind the part runs (`tier_wire.GPU_TIER`), but a flow's, which opens its own
    (tests/model_flows.py): its prepare, on the node's CPU, compiles each site's truths and arms for the
    node's GPU with that GPU's compile-only device this process's default, on which nothing computes, so a
    test computing more than its draws before its sites fails there (bible §8: no dense math on a node's
    CPU), recorded where (`truths_ahead.UNPREPARED`), and files its programs' needs under the part's unit
    (`tier_wire.unit_needs`), by which the lane sizes its worker; its run reads them, tracing, lowering and
    compiling none, and runs a test so recorded unprepared, every site judged, named in its summary. Outside
    a part with a store, nothing."""
    if tier_wire.preparing() and tier_wire.past_cap():
        # Past its prepare's cap (tests/tier_wire.py's `PREPARE_BY`), any test (a flow's, which opens its own
        # store, too): named unprepared where its prepare's records are read, its run compiling it on its GPU;
        # the programs prepared before it kept.
        from truths_ahead import UNPREPARED, reasoned

        digest = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:24]
        reasoned(Path(os.environ[tier_wire.TRUTHS]) / "capped" / digest / UNPREPARED, request.node.nodeid,
                 tier_wire.CAPPED, tier_wire.capped("the test"))
        pytest.skip(tier_wire.capped("the test"))
    store = _sites_store(request.node)
    if store is None:
        if tier_wire.TRUTHS in os.environ and not tier_wire.preparing():
            # A flow's run, which opens its own stores (tests/model_flows.py): each it read named as a
            # test's own is.
            import truths_ahead

            first = len(truths_ahead.READ)
            yield
            for directory in dict.fromkeys(truths_ahead.READ[first:]):
                _named_records(request, directory)
            return
        # Outside a part's store the gate's modules stay unloaded (a test outside the gate loads none).
        yield
        return
    import model_flows
    from tier_wire import DEFERRED
    from truths_ahead import UNPREPARED, compiled_truths, reasoned

    if not tier_wire.preparing():
        record = store / UNPREPARED
        if record.exists():
            # Its prepare computed before its first site: it runs unprepared, named in the run's summary.
            request.config.stash.setdefault(UNPREPARED_RUN, []).append(json.loads(record.read_text()))
            yield
            return
        with compiled_truths(store, prepare=False, stamp=model_flows.stamp()):
            yield
        # A flow's cells its prepare deferred (`gpu_flow.run_cells`) ran unprepared beside its served ones,
        # each named.
        if (store / DEFERRED).exists():
            deferred = json.loads((store / DEFERRED).read_text())
            for reason in deferred["reasons"]:
                reasoned(record, deferred["test"], reason["where"], reason["error"], reason.get("cell"))
        _named_records(request, store)
        return

    from truths_ahead import prepared

    with prepared(store, stamp=model_flows.stamp(), target=model_flows.node_target()):
        yield


@pytest.fixture(autouse=True)
def exact_oracle():
    """Each template derivation's greedy extraction held to the exact optimum (`dew._cache.Passes.checked`):
    a declaration greedy prices dearer is refused (`dew.algebra.extract.Dearer`) until it is extracted
    exactly (`dew.algebra.derive.Reduction.exact`)."""
    from dew._cache import ALGEBRA

    with ALGEBRA(dataclasses.replace(ALGEBRA.value, checked=True)):
        yield


@pytest.fixture(autouse=True)
def own_settings(monkeypatch, tmp_path_factory, request):
    """Each test's own rung records, data cache, Hub answers and, reaching no network, Hub cache
    (`lane_environment.per_test_settings`)."""
    lane_environment.per_test_settings(monkeypatch, tmp_path_factory.mktemp,
                                       network=request.node.get_closest_marker("network") is not None)


MAPPINGS = Path("/proc/self/maps")
"""This process's memory mappings, a line each, where Linux lists them."""
MAPPINGS_BUDGET = (int(Path("/proc/sys/vm/max_map_count").read_text()) // 2
                   if Path("/proc/sys/vm/max_map_count").exists() else None)
"""The mappings past which a test's end releases the compiled executables (`released_past_budget`): half
the kernel's limit, leaving the next test the other half to compile in; None where no limit is listed."""
STATM = Path("/proc/self/statm")
"""This process's memory pages, resident second, where Linux lists them."""
RSS_BUDGET = 4 * 1024 ** 3
"""The resident bytes past which a test's end releases the compiled executables (`released_past_budget`):
under half of armada's 10 GiB container, so no file accumulates executables to an OOM kill
(test_capability_matrix.py peaked at 4.6 GB without per-test release; test_attention_algebra.py and
test_contracts_attention.py hit 10 GiB)."""


def release() -> None:
    """Release every compiled executable JAX holds, and the code XLA mapped for it, the float64 terms
    walk's traces and compiled runs among them (`float64_terms.released`, where a test loaded the walk),
    and those Dew's own programs keep past jit's caches (`dew.nn.kernels.options.release`, where a test
    loaded the kernels: importing them here would make every file's run execute the kernel toolkit's
    modules, each file's cache key then moving with every edit to them; trains 1107 and 1108 kept 0 of
    4,324 rows so)."""
    if (terms := sys.modules.get("float64_terms")) is not None:
        terms.released()
    if (options := sys.modules.get("dew.nn.kernels.options")) is not None:
        options.release()
    jax.clear_caches()
    gc.collect()


@pytest.fixture(autouse=True, scope="module")
def release_compilations():
    """Each test file's compiled executables are released when it ends.

    XLA:CPU maps every executable's code into the process, and JAX keeps an
    executable for as long as its jit cache does. A run that goes on through
    many files reached 65,391 mappings, past the 65,530 a Linux kernel allows
    by default, and the next compile failed with "Failed to materialize
    symbols". Ubuntu 24.04 allows 1,048,576, so GitHub's runners never saw
    it; Debian and most kernels do.
    """
    yield
    release()


@pytest.fixture(autouse=True)
def released_past_budget():
    """A test that leaves the process past `RSS_BUDGET` resident bytes or `MAPPINGS_BUDGET` mappings
    releases compiled executables as it ends, so no file compiles its way to an OOM kill or the mapping
    limit: test_serving.py alone reached 64,581 of armada's 65,530 mappings and failed its next compile
    ("LLVM compilation error: Cannot allocate memory"); held to the budget it peaked at 32,683 and passed.
    Reading `/proc/self/statm` takes microseconds and `/proc/self/maps` a few milliseconds at the budget."""
    yield
    if STATM.exists() and int(STATM.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") > RSS_BUDGET:
        release()
        return
    if MAPPINGS_BUDGET is not None:
        with MAPPINGS.open("rb") as mapped:
            if sum(1 for _ in mapped) > MAPPINGS_BUDGET:
                release()


@pytest.fixture
def unqualified(monkeypatch):
    """A test of the gate itself, whose sites are its subjects and declare the counts it tests them at: no
    qualification run sizes them (`check1_wire.QUALIFY`). Its file asks for it
    (`pytestmark = pytest.mark.usefixtures("unqualified")`)."""
    from check1_wire import QUALIFY

    monkeypatch.delenv(QUALIFY, raising=False)


@pytest.fixture
def interpreted_as_an_a100():
    """An interpreted call in a CPU process states the GPU it emulates (`generation.assumed`): the
    Pallas-Triton mainloop's tiles and their costs are an A100's, its target's facts, where a CPU has none.
    Its files ask for it (`pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")`)."""
    from generation_support import interprets

    from dew.nn.kernels import generation

    if not interprets():
        yield
        return
    with generation.assumed("sm80"):
        yield


@pytest.fixture
def without_deterministic_ops(monkeypatch):
    """The cuda lane runs the whole suite under --xla_gpu_deterministic_ops,
    under which Dew's fused kernels take their ordered schedules (a
    FlashAttention backward's atomic sum is refused there). XLA read the
    variable at the compile above, so taking the flag back out of the
    environment leaves this executable's reductions as they are and lets a
    test run the default schedules a user's process runs."""
    flags = os.environ.get("XLA_FLAGS", "")
    monkeypatch.setenv("XLA_FLAGS", lane_environment.without_deterministic_ops(flags))


@pytest.fixture
def with_deterministic_ops(monkeypatch):
    """--xla_gpu_deterministic_ops set for the test, whatever the lane's flags: a test of a kernel's
    deterministic schedule, which Dew's kernels choose from the flag as they trace (on a CPU lane too,
    which sets no flag of its own)."""
    flags, deterministic = os.environ.get("XLA_FLAGS", ""), lane_environment.DETERMINISTIC_OPS
    monkeypatch.setenv("XLA_FLAGS", lane_environment.xla_flags.overridden(flags, deterministic))


@pytest.fixture
def caplog(caplog):
    """Capture Dew's logger as well as the application's root logger. Dew's records reach the
    capture once, through a handler of their own that does not pass them on to the root, whether
    or not the run's setup configured the logger (`dew._logging.configure`), which then leaves it."""
    logger = logging.getLogger("dew")
    propagated = logger.propagate
    logger.addHandler(caplog.handler)
    logger.propagate = False
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)
        logger.propagate = propagated


@pytest.fixture
def rng():
    return jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def lint():
    """tools/lint_slop.py, as the lint tests read it."""

    return load("lint_slop")


KEPT = 3
"""The requests the cache Worker's stand-in (`cache_worker`) serves on a connection before it closes it,
saying nothing, as a server ends a connection kept idle."""


class WorkerRequests(list):
    """The cache Worker stand-in's requests, each its path, and the client port of each connection they came
    on (`connections`)."""

    def __init__(self):
        super().__init__()
        self.connections: set[int] = set()
        # The writes the Worker answers 503, as an unavailable one does: each to a path holding one of these.
        self.refusing: set[str] = set()
        # The writes the Worker holds unanswered that long, as a stalled one does: path part to seconds.
        self.stalling: dict[str, float] = {}


@pytest.fixture
def cache_worker():
    """The dew-xla-cache Worker's protocol over a dict: GET, PUT, a listing two keys a page, a 404 on
    a miss, a 401 without the token, Cloudflare's 403 for urllib's own User-Agent, which never
    reaches the Worker, and the Worker's 413 for a body outside its contract's bounds
    (tools/armada/r2.json), over HTTP/1.1, a connection carrying several requests as a server keeps it
    alive, and closed after its `KEPT` requests without a word, as a server ends an idle one. Each
    request's path is kept, and each connection's client port (`seen.connections`)."""
    stored, seen = {}, WorkerRequests()
    contract = Path(__file__).resolve().parents[1] / "tools" / "armada" / "r2.json"
    bounds = json.loads(contract.read_text())

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _answer(self, status: int, body: bytes = b"", close: bool = False,
                    etag: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if etag is not None:
                self.send_header("ETag", f'"{etag}"')
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.served = getattr(self, "served", 0) + 1
            if self.served >= KEPT:
                self.close_connection = True

        def _authorized(self):
            seen.append(self.path)
            seen.connections.add(self.client_address[1])
            if self.headers.get("User-Agent", "").startswith("Python-urllib"):
                self._answer(403)
                return False
            if self.headers.get("Authorization") == "Bearer token":
                return True
            self._answer(401)
            return False

        def do_GET(self):
            if not self._authorized():
                return
            url = urllib.parse.urlparse(self.path)
            if url.path == "/":
                query = urllib.parse.parse_qs(url.query)
                prefix, start = "/" + query["list"][0], int(query.get("cursor", ["0"])[0])
                keys = sorted(key[len(prefix):] for key in stored if key.startswith(prefix))
                cursor = str(start + 2) if start + 2 < len(keys) else None
                self._answer(200, json.dumps({"keys": keys[start:start + 2], "cursor": cursor}).encode())
                return
            value = stored.get(self.path)
            if value is None:
                self._answer(404)
            else:
                self._answer(200, value, etag=hashlib.md5(value).hexdigest())

        def do_PUT(self):
            if not self._authorized():
                return
            if any(part in self.path for part in seen.refusing):
                self._answer(503, close=True)
                return
            for part, seconds in seen.stalling.items():
                if part in self.path:
                    time.sleep(seconds)
            if not bounds["min_bytes"] <= int(self.headers["Content-Length"]) <= bounds["max_bytes"]:
                self._answer(413, close=True)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            # The Worker's preconditions, R2's ETag the MD5 of the object: If-Match an object of that ETag,
            # If-None-Match `*` no object; a failed one is a 412 and writes nothing.
            held = stored.get(self.path)
            etag = None if held is None else hashlib.md5(held).hexdigest()
            match, none = self.headers.get("If-Match"), self.headers.get("If-None-Match")
            if (match is not None and match.strip('"') != etag) or (none == "*" and held is not None):
                self._answer(412)
                return
            stored[self.path] = body
            self._answer(204, etag=hashlib.md5(body).hexdigest())

        def do_DELETE(self):
            if not self._authorized():
                return
            stored.pop(self.path, None)
            self._answer(204)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", stored, seen
    server.shutdown()


@pytest.fixture
def libtpu_shared(monkeypatch):
    """libtpu loaded in this process beside another's: its lock file holds one process's libtpu at a time,
    so two test workers compiling for a TPU at once failed the second's load (ABORTED, /tmp/libtpu_lockfile).
    A compile-only TPU needs no device a lock guards, so each loads with libtpu's own allowance and takes no
    lock file."""
    monkeypatch.setenv("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
