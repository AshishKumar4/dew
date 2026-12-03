"""The GPU tier's model flows as a CPU reads them (tests/model_flows.py, row 5461): each flow's model
builds at its widths, its Dew arm takes the routes it is for as each GPU generation's target chooses them,
its reference arm the reference path alone, and its truth computes in float64; and check 1's truths
computed by programs compiled ahead (`truths_ahead.compiled_truths`) judge as the truths a site computes
itself, a missing or stale program refused."""

import contextlib
import dataclasses
import json
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import model_flows
import numpy as np
import pytest
import tier_wire
from generation_support import node_topology
from reference_error import assert_as_exact
from truths_ahead import compiled_truths

from dew.nn.kernels import generation
from dew.parity import FEWEST_SEEDS


def _routes(program, *, reference: bool = False) -> list:
    """The routes `program` (of the flow's `programs_of`) takes traced for this process's assumed target, as
    the reference arm's where `reference` (`model_flows.reference_kernels`)."""
    flat, shapes = program
    with generation.routes() as found:
        if reference:
            with generation.chosen(**model_flows.reference_kernels()):
                jax.jit(flat).trace(*shapes)
        else:
            jax.jit(flat).trace(*shapes)
    return found


@pytest.mark.parametrize("target", ["sm80", "sm90"])
@pytest.mark.parametrize("name", [flow.name for flow in model_flows.FLOWS])
def test_a_flows_model_takes_the_routes_it_is_for_on_each_gpu(name, target, monkeypatch):
    """The flow's training step and decode loop traced as `target`'s GPU chooses (`generation.assumed`) and
    held as its prepare holds them: every route the flow is for that a native kernel claims there
    (`model_flows.claimed`, read from the routes) taken off the reference path or by the kernel it names
    (`model_flows.held_routes`); its reference arm on the reference path alone
    (`model_flows.held_reference`)."""
    flow = model_flows.flow_named(name)
    monkeypatch.setenv("XLA_FLAGS", model_flows.flow_flags(flow))
    programs = model_flows.programs_of(flow)
    with generation.assumed(target), jax.default_matmul_precision(flow.precision):
        dew = {kind: _routes(programs[f"{kind} dew"]) for kind in flow.kinds}
        reference = [route for kind in flow.kinds
                     for route in _routes(programs[f"{kind} reference"], reference=True)]
        model_flows.held_routes(flow, dew, target)
        model_flows.held_reference(flow, reference)


@pytest.fixture
def store():
    """A tier's store for one test, removed as the test ends: a flow's store holds every draw's float64
    gradients, about 2 GB a flow, which a file's tests would otherwise all keep to its session's end
    (`tmp_path`), past a CPU task's disk (the candidate's whole CPU suite at 173b183813a)."""
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.mark.parametrize("name", [flow.name for flow in model_flows.FLOWS])
def test_a_flows_truth_computes_in_float64(name, store, monkeypatch):
    """The flow's truths prepared on a CPU as its node prepares them (`model_flows.judge`, here compiled for
    this CPU, a node's for its GPU): each program's first draw's truth held to float64 (check 1's
    `_of_float64`, a narrow one refused) and every program its sites' truths and terms take compiled into the
    store, at the fewest seeds check 1 takes (`parity.FEWEST_SEEDS`)."""
    named = model_flows.flow_named(name)
    flow = dataclasses.replace(named, seeds=dict.fromkeys(named.kinds, FEWEST_SEEDS))
    monkeypatch.setenv(tier_wire.TRUTHS, str(store))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    for kind in flow.kinds:
        model_flows.judge(flow, {}, kind)


def test_a_packed_flows_exact_banks_are_its_banks_values():
    """A packed flow's truths read each bank's exact matrix from its bits (`model_flows.exact_banks`, by
    integer arithmetic and casts, its products in the truth's float64): each value its bfloat16 decode (code
    times block scale over 2^8, exact) times its factor (2^8 times its expert's scale), multiplied on the
    host in float64, where their product is exact, bit for bit."""
    from flax.traverse_util import flatten_dict

    from dew.algebra.bits import NVFP4_OWED
    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION

    flow = next(flow for flow in model_flows.FLOWS if isinstance(flow, model_flows.Flow) and flow.packed)
    drawn = flow.taken(flow.model.init(jax.random.key(0), *flow.initialized()))
    banks = {path: leaf for path, leaf in flatten_dict(
        dict(drawn[QUANTIZATION]), is_leaf=lambda _, leaf: isinstance(leaf, NvFp4)).items()
        if isinstance(leaf, NvFp4)}

    def widened(leaf):
        # As check 1 widens a draw's floats for its truth.
        return jnp.asarray(leaf, jnp.float64) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf

    with jax.enable_x64(new_val=True):
        exact = flatten_dict(model_flows.exact_banks(jax.tree.map(widened, drawn))[QUANTIZATION])
        assert exact.keys() == banks.keys()
        for path, matrix in exact.items():
            bank = banks[path]
            want = (np.asarray(bank.decoded(), np.float64) * NVFP4_OWED
                    * np.asarray(bank.scale, np.float64)[..., None, None])
            assert matrix.dtype == jnp.float64
            np.testing.assert_array_equal(np.asarray(matrix), want)


@pytest.mark.parametrize("kind", model_flows.flow_named("dense fp32").kinds)
def test_a_parts_prepare_compiles_a_flows_programs_and_its_truths_programs_for_its_nodes_gpu(kind, store,
                                                                                          monkeypatch):
    """A GPU part's prepare as its node's CPU runs it (`DEW_TIER_PREPARE=1`): a flow prepared in a process
    of its own (`model_flows.prepared_apart`) over the node's serialized topology (here a compile-only
    A100's, serialized as a host serializes its own), its Dew and reference programs compiled for that GPU
    and its truths' programs compiled into the tier's store, and what it took reported. The dense fp32
    decoder's flow, the cheapest of two kinds to prepare: with the selective scan's this test took 120 s on
    CI at main 4f7110c66 and 117 s at 84cba23c0, against a 120 s group target (row 9709); prepared apart
    on armada, the dense fp32 flow took 77 s and the selective scan's 152. Each of the flow's programs is a
    prepare of its own (`model_flows.prepare`; train 1543's review, F1: its decode loop's went unchecked)."""


    topology = node_topology(store / "topology.bin")
    monkeypatch.setenv(model_flows.TOPOLOGY, str(topology))
    monkeypatch.setenv(tier_wire.TRUTHS, str(store / "tier"))
    monkeypatch.setenv(tier_wire.UNIT, "a dense decoder's unit")
    flow = model_flows.flow_named("dense fp32")
    # A prepare's flag set for the prepare alone: left set, the suite reads this test's failed assertions
    # below as a prepare's and reports them skipped (tests/conftest.py's report hook; a review of 353a09053).
    with monkeypatch.context() as preparing:
        preparing.setenv(tier_wire.PREPARE, "1")
        took = model_flows.prepared_apart(flow, kind)
    assert not tier_wire.preparing()
    store = model_flows.store_of(flow, kind)
    assert took is not None and took["written_bytes"] > 0 and took["seconds"] > 0
    assert (store / "dew.programs").is_file() and (store / "reference.programs").is_file()
    assert (store.parent / model_flows.PARAMS).is_file()
    assert len(list((store / "truths").iterdir())) == 1
    # Its programs' needs in the allocator's admission terms (`dew.training.memory.admitted`), filed under
    # the unit the tier sizes a worker for.
    [needs] = (store.parent.parent / "needs").iterdir()
    filed = json.loads(needs.read_text())
    stated = json.loads((store / model_flows.NEED).read_text())["programs"]
    assert (filed["unit"], filed["programs"]) == ("a dense decoder's unit", stated)
    # Each of its own programs filed under its flow's and its own name (`train dew`), each truth under its
    # site's (row 13580; train 1355's review, F2).
    from dew.training.ahead import AheadPrograms

    named = {f"{flow.name}: {name}" for arm in ("dew", "reference")
             for name, program in AheadPrograms.load(store / f"{arm}.programs").programs.items()
             if program.memory is not None}
    # Its arms first (`admitted_needs`), then its truths, whose site labels carry the flow's name too.
    labels = [program["label"] for program in stated]
    assert named and set(labels[:len(named)]) == named, labels
    assert all(": truth " in label or ": terms " in label for label in labels[len(named):]), labels


def _site(salt: int = 5461):
    """A bf16 product against its fp32 reference, by seed (of the stream `salt` names): a check-1 site small
    enough to prepare, then judge."""
    def draw(seed):
        rng = np.random.default_rng([salt, seed])
        return (rng.standard_normal((16, 32)).astype(np.float32),
                rng.standard_normal((32, 8)).astype(np.float32))

    def dew(a, b):
        return jnp.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)

    def reference(a, b):
        narrow = (operand.astype(jnp.bfloat16).astype(operand.dtype) for operand in (a, b))
        return jnp.dot(*narrow)

    return dew, reference, draw


def test_a_truth_run_as_given_computes_in_no_prepare_and_is_held_to_float64_in_its_run(tmp_path):
    """A site whose float64 truth the gate runs as given (`as_given`: host work, NumPy, torch) has nothing
    computed of it in its prepare, on no device: a GPU part's prepare computes no dense math on its node's
    CPU (bible section 8), and on its default device, a compile-only GPU, the truth's eager operations
    raised "'Executable' object has no attribute 'local_devices'" (row 4881's class); its run holds it to
    float64 on its first draw (`_of_float64`), a float32 truth refused there."""
    from arm_forms import as_given
    from reference_error import NarrowTruth

    dew, reference, draw = _site()
    called = []

    def truth(a, b):
        called.append(None)
        return reference(a, b)

    with compiled_truths(tmp_path, prepare=True, stamp="a"):
        assert_as_exact(dew, reference, draw, "a product of a given truth", seeds=8, truth_fn=as_given(truth))
    assert not called
    with compiled_truths(tmp_path, prepare=False, stamp="a"):
        assert_as_exact(dew, reference, draw, "a product of a given truth", seeds=8, truth_fn=as_given(truth))
    assert called

    def narrow(a, b):
        return np.asarray(reference(a, b), np.float32)

    for prepare in (True, False):
        with (compiled_truths(tmp_path / "narrow", prepare=prepare, stamp="a"),
              contextlib.nullcontext() if prepare else pytest.raises(NarrowTruth)):
            assert_as_exact(dew, reference, draw, "a product of a narrow truth", seeds=8,
                            truth_fn=as_given(narrow))


CHILD_ARM = """
import json
import jax
import numpy as np
from reference_error import ahead_arm
from test_model_flows import CHILD_TRACED, child_scaled
from truths_ahead import of_the_parent

a = np.arange(6, dtype=np.float32)
with of_the_parent():
    made = ahead_arm(jax.jit(child_scaled), "a child's product")(a, a)
print(json.dumps({"traced": len(CHILD_TRACED), "made": np.asarray(made).tolist()}))
"""
"""A child process's site-free arm (`test_a_child_process_prepares_and_runs_from_its_tests_store`), a function
of this module, which its statement names (`truths_ahead.arm_role`)."""

CHILD_TRACED: list[None] = []
"""Each trace of `child_scaled` in its process."""


def child_scaled(a, b):
    """A child process's arm (`CHILD_ARM`), its traces counted."""
    CHILD_TRACED.append(None)
    return a * b + 1.0


