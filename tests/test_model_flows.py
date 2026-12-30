"""The GPU tier's model flows as a CPU reads them (tests/model_flows.py, row 5461): each flow's model
builds at its widths, its Dew arm takes the routes it is for as each GPU generation's target chooses them,
its reference arm the reference path alone, and its truth computes in float64; and check 1's truths
computed by programs compiled ahead (`truths_ahead.compiled_truths`) judge as the truths a site computes
itself, a missing or stale program refused."""


import contextlib
import json
import tempfile
from collections import Counter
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


@pytest.fixture
def store():
    """A tier's store for one test, removed as the test ends: a flow's store holds every draw's float64
    gradients, about 2 GB a flow, which a file's tests would otherwise all keep to its session's end
    (`tmp_path`), past a CPU task's disk (the candidate's whole CPU suite at 173b183813a)."""
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


def test_a_packed_flows_exact_banks_are_its_banks_values():
    """A packed flow's truths read each bank's exact matrix from its bits (`model_flows.exact_banks`, each
    code's value selected by its nibble, its products in the truth's float64): each value its bfloat16 decode
    (code times block scale over 2^8, exact) times its factor (2^8 times its expert's scale), multiplied on
    the host in float64, where their product is exact, bit for bit; and a float64 truth's, no narrower
    result feeding them (`_of_float64`: the decode's float32 multiply of a subnormal code's value fed them,
    refused as a narrow truth in a packed flow's prepare)."""
    from flax.traverse_util import flatten_dict
    from reference_error import _of_float64

    from dew.nn.kernels.bits import NVFP4_OWED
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

        def matrices(taken):
            return model_flows.exact_banks(taken)[QUANTIZATION]

        wide = jax.tree.map(widened, drawn)
        _of_float64("a packed flow's exact banks", jax.jit(matrices), (drawn,), matrices(wide))


def test_the_flows_prepares_hold_every_program_once_each_in_one_variants_process():
    """`model_flows.prepares`: every flow's every kind in exactly one process, each its test's own id, each
    process of one variant under one set of flags (XLA reads a process's flags once), and a heavy flow's
    kinds (`Flow.apart`) each alone."""
    prepares = model_flows.prepares()
    held = sorted(program for prepare in prepares for program in prepare.programs)
    assert held == sorted((flow.name, kind) for flow in model_flows.FLOWS for kind in flow.kinds)
    assert len({prepare.name for prepare in prepares}) == len(prepares)
    for prepare in prepares:
        flows = [model_flows.flow_named(name) for name, _ in prepare.programs]
        assert len({(flow.lane, model_flows.flow_flags(flow)) for flow in flows}) == 1, prepare.name
        assert len(prepare.programs) == 1 or not any(flow.apart for flow in flows), prepare.name


def test_a_parts_prepare_compiles_a_flows_programs_and_its_truths_programs_for_its_nodes_gpu(store,
                                                                                          monkeypatch):
    """A GPU part's prepare as its node's CPU runs it (`DEW_TIER_PREPARE=1`): a flow's kinds prepared one
    after another in a process of their own (`model_flows.prepared_apart`) over the node's serialized
    topology (here a compile-only A100's, serialized as a host serializes its own), each kind's Dew and
    reference programs compiled for that GPU and its truths' programs compiled into the tier's store, and
    what each took reported. The dense fp32 decoder's flow, the cheapest to prepare. Each of
    the flow's programs is a prepare of its own (`model_flows.prepare`: a decode loop's once went
    unchecked), its needs filed after the one before it."""

    from truths_ahead import SITE

    from dew.telemetry.instrumentation import CompiledMemory
    from dew.telemetry.room import admission
    from dew.training.ahead import AheadPrograms

    def accounting(programs):
        return Counter((p["label"], p["resident"], p["beside"], p["temporaries"]) for p in programs)

    topology = node_topology(store / "topology.bin")
    monkeypatch.setenv(model_flows.TOPOLOGY, str(topology))
    monkeypatch.setenv(tier_wire.TRUTHS, str(store / "tier"))
    monkeypatch.setenv(tier_wire.UNIT, "a dense decoder's unit")
    flow = model_flows.flow_named("dense fp32")
    # A prepare's flag set for the prepare alone: left set, the suite reads this test's failed assertions
    # below as a prepare's and reports them skipped (tests/conftest.py's report hook; a review of 353a09053).
    with monkeypatch.context() as preparing:
        preparing.setenv(tier_wire.PREPARE, "1")
        took = model_flows.prepared_apart(model_flows.prepare_named(flow.name))
    assert not tier_wire.preparing()
    assert set(took) == {f"{flow.name} ({kind})" for kind in flow.kinds}
    # Its programs' needs in the allocator's admission terms (`dew.training.memory.admitted`), filed under
    # the unit the tier sizes a worker for, each kind's after the one before it.
    [needs] = (store / "tier" / "needs").iterdir()
    filed = json.loads(needs.read_text())
    assert filed["unit"] == "a dense decoder's unit"
    stated = []
    for kind in flow.kinds:
        measured, kept = took[f"{flow.name} ({kind})"], model_flows.store_of(flow, kind)
        assert measured is not None and measured["written_bytes"] > 0 and measured["seconds"] > 0, kind
        assert (kept / "dew.programs").is_file() and (kept / "reference.programs").is_file()
        assert (kept.parent / model_flows.PARAMS).is_file()
        assert len(list((kept / "truths").iterdir())) == 1
        programs = json.loads((kept / model_flows.NEED).read_text())["programs"]
        # Rebuild the allocator inputs from the saved executables and
        # truth records, preserving duplicate programs without imposing an order.
        arms = [(f"{flow.name}: {name}", program.memory)
                for arm in ("dew", "reference")
                for name, program in AheadPrograms.load(kept / f"{arm}.programs").programs.items()
                if program.memory is not None]
        held = max(memory.argument for _, memory in arms)
        expected = Counter((label, *admission(memory)) for label, memory in arms)
        [site] = (kept / "truths").glob(f"*/{SITE}")
        truth = json.loads(site.read_text())
        assert truth["memory"]
        expected.update((f"{truth['label']}: {name}", *admission(CompiledMemory(**memory), held))
                        for name, memory in truth["memory"].items())
        assert accounting(programs) == expected
        stated.extend(programs)
    assert accounting(filed["programs"]) == accounting(stated)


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


def stated(tmp_path, monkeypatch, launches):
    """A flow stated `launches` (`kernel_compile.fused_products`) of its training step on an sm103."""
    import fused_launches
    import kernel_compile

    table = fused_launches.table([("sm103", {"a flow": {"train": launches}})])
    (tmp_path / "fused.json").write_text(json.dumps(table))
    monkeypatch.setattr(kernel_compile, "FUSED", tmp_path / "fused.json")


def test_a_launch_that_loses_one_of_the_parts_it_does_fails_its_flow(tmp_path, monkeypatch):
    """A B300's routed experts trained: their down projection's derivative reads the tokens' cotangent through
    its combine's table. With the combine kept out of that product's call, and nothing else changed, the
    launches Rime's plans call fused are all still there, and the flow fails for the one that reads less
    (row 21170). A launch that reads more than is stated of it has lost nothing."""
    import kernel_compile

    from dew.nn import moe
    from dew.nn.kernels.combined import Combined

    shape = jax.ShapeDtypeStruct
    layer = moe.ExpertMLP(8, 512, 256, dtype=jnp.bfloat16)
    operands = shape((512, 256), jnp.bfloat16), shape((512, 2), jnp.float32), shape((512, 2), jnp.int32)
    variables = jax.eval_shape(layer.init, jax.random.key(0), *operands)

    def compiled():
        def loss(variables, *given):
            y = layer.apply(variables, *given)
            assert isinstance(y, jax.Array)
            return jnp.sum(y.astype(jnp.float32) ** 2)

        jax.clear_caches()  # A trace kept from the last compile would hold the call as it was then.
        return kernel_compile.lowered_for(jax.grad(loss, argnums=(0, 1, 2)), (variables, *operands),
                                          "sm103").compile()

    whole = compiled()
    with monkeypatch.context() as apart:
        apart.setattr(moe, "_sums_after", lambda scatter, refused: isinstance(scatter, Combined))
        lost = compiled()
    fused, left = map(kernel_compile.fused_products, (whole, lost))
    assert left and all(fused[site] >= launches for site, launches in left.items())
    stated(tmp_path, monkeypatch, fused)
    kernel_compile.held_fusions("a flow", "train", whole, "sm103")
    with pytest.raises(AssertionError):
        kernel_compile.held_fusions("a flow", "train", lost, "sm103")
    read_less = {site: {arrays.partition(" ")[2]: count for arrays, count in launches.items()}
                 for site, launches in fused.items()}
    stated(tmp_path, monkeypatch, read_less)
    kernel_compile.held_fusions("a flow", "train", whole, "sm103")


def test_a_product_whose_fusion_is_lost_fails_its_flow(tmp_path, monkeypatch):
    """Two blocks' MLPs' gradient compiled for a B300, some products of each launched fused, and with either's
    products XLA's own. A flow stated the launches of one takes the program that fuses both's and refuses the
    one that fuses the other's alone, as many of the same module's name: a site is all of its traced name, a
    module in one of its own name told from it, and one named as a loop's scope is. A GPU it states nothing of
    is refused."""
    import flax.linen as nn
    import kernel_compile

    from dew.nn.kernels import generation
    from dew.nn.mlp import GatedMLP

    class Block(nn.Module):
        plain: bool

        @nn.compact
        def __call__(self, x):
            with generation.chosen(**({"grouped_matmul": "xla"} if self.plain else {})):
                return GatedMLP(hidden_features=1024, out_features=512, dtype=jnp.bfloat16, name="mlp")(x)

    class Pair(nn.Module):
        plain: str | None

        @nn.compact
        def __call__(self, x):
            return Block(self.plain == "body", name="body")(Block(self.plain == "mlp", name="mlp")(x))

    def compiled(plain):
        pair, x = Pair(plain), jax.ShapeDtypeStruct((512, 512), jnp.bfloat16)

        def loss(variables, x):
            y = pair.apply(variables, x)
            assert isinstance(y, jax.Array)
            return jnp.sum(y.astype(jnp.float32) ** 2)

        variables = jax.eval_shape(pair.init, jax.random.key(0), x)
        gradients = jax.grad(loss, argnums=(0, 1))
        return kernel_compile.lowered_for(gradients, (variables, x), "sm103").compile()

    fuses_first, fuses_second = compiled("body"), compiled("mlp")
    first, second = map(kernel_compile.fused_products, (fuses_first, fuses_second))
    # As many launches of the same work, each program's at sites the other has none at.
    assert first and first.keys().isdisjoint(second)
    assert sum(first.values(), Counter()) == sum(second.values(), Counter())
    stated(tmp_path, monkeypatch, first)
    for program in (compiled(None), fuses_first):
        kernel_compile.held_fusions("a flow", "train", program, "sm103")
    for program, target in ((fuses_second, "sm103"), (fuses_first, "sm89")):  # the last a GPU not stated
        with pytest.raises(AssertionError):
            kernel_compile.held_fusions("a flow", "train", program, target)


def test_a_truth_that_sizes_its_own_rows_is_prepared_whole_and_runs_from_its_store(tmp_path):
    """A site whose truth sizes its own rows (`reference_error.SizedTruth`) prepares that truth's program with
    the values it reads beside the truth, its walk, and its terms of them, and runs from those, nothing
    unprepared: rows that cancel behind a further product, which no traced terms size, are on par by the
    truth's own, and a term dropped from them is refused."""
    from gate_cases import cancelling, cancelling_draw
    from reference_error import GateFailure, SizedTruth
    from truths_ahead import UNPREPARED

    mix = np.random.default_rng(21439).standard_normal((4, 4)).astype(np.float32)

    def mixed(arm):
        return lambda x, w: {"rows": arm(x, w)["rows"] @ mix}

    def sized(walked, beside, x, w):
        sizes = jnp.sqrt(jnp.square(beside) @ jnp.square(w)).at[:8].multiply(jnp.sqrt(2.0))
        return {"rows": jnp.sqrt(jnp.square(sizes) @ jnp.square(mix))}

    reference = mixed(cancelling(split=False))
    truth = SizedTruth(lambda x, w: (reference(x, w), x), sized)
    for leak in (False, True):
        store = tmp_path / str(leak)
        for prepare in (True, False):
            refused = pytest.raises(GateFailure) if leak and not prepare else contextlib.nullcontext()
            with compiled_truths(store, prepare=prepare, stamp="a"), refused:
                assert_as_exact(mixed(cancelling(split=True, leak=leak)), reference, cancelling_draw,
                                "rows a truth sizes itself", seeds=16, truth_fn=truth)
        assert not (store / UNPREPARED).exists()


def test_a_truth_run_as_given_computes_in_no_prepare_and_is_held_to_float64_in_its_run(tmp_path):
    """A site whose float64 truth the gate runs as given (`as_given`: host work, NumPy, torch) has nothing
    computed of it in its prepare, on no device: a GPU part's prepare computes no dense math on its node's
    CPU (testing.md, GPU landing), and on its default device, a compile-only GPU, the truth's eager operations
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
