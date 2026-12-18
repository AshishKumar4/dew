"""Stage 1 canonicalization, post-transform RegionArena IR, Slice #1 PTX/CUBIN zero-spill audit,
and content-addressed XLA FFI ABI proof tests."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import pickle
import sys
from pathlib import Path

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from process_support import ProcessGroup, coordinator_port, fresh, fresh_environment, output, owned
from rime_abi_helpers import (
    assert_gemm_leaf_check1,
    compile_and_verify_single_bundle,
    make_repeated_gemm_chain,
    persistent_cache_consumer_script,
    persistent_cache_producer_script,
    run_raw_export_sidecar_roundtrip,
    save_ab_inputs,
)

from dew import _rime, _stated
from dew._cache import uncached
from dew.training import ahead

_M, _K, _N = 48, 64, 32

_PERSISTENT_CACHE_PRODUCER = persistent_cache_producer_script(
    platform="cpu",
    include_schedule_key=True,
)
_PERSISTENT_CACHE_HIT_CONSUMER = persistent_cache_consumer_script(
    platform="cpu",
    hidden_dists=("nvidia-cuda-nvcc", "nvidia-cuda-nvcc-cu12", "jax-cuda12-pjrt"),
    check_ahead_bundle=True,
)

_PERSISTENT_CACHE_FAIL_CONSUMER = """
import json, sys
import jax, jax.numpy as jnp, numpy as np
from dew import _rime

jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

class _CompilerForbiddenError(BaseException):
    pass

compile_attempts = 0

def _forbid(*_args, **_kwargs):
    global compile_attempts
    compile_attempts += 1
    raise _CompilerForbiddenError("compiler invoked in compiler-free persistent-cache consumer")

_rime.resolve_cuda_tools = _forbid
_rime.assemble_and_inspect = _forbid
assert _rime.image_registry_count() == 0

target_sm = sys.argv[1]
a = jnp.asarray(np.load(sys.argv[2]), dtype=jnp.bfloat16)
b = jnp.asarray(np.load(sys.argv[3]), dtype=jnp.bfloat16)

@jax.jit
def fn(x, y):
    return _rime.gemm_bf16_leaf(x, y, target_sm=target_sm, platform="cpu")

_rime.reset_ffi_probe()
failed = False
err_msg = ""
try:
    _ = fn(a, b).block_until_ready()
except Exception as exc:
    failed = True
    err_msg = f"{type(exc).__name__}: {exc}"
print(json.dumps({
    "failed": failed,
    "err": err_msg,
    "compile_attempts": compile_attempts,
    "execute_calls": _rime.ffi_probe_snapshot()["execute_calls"],
}))
"""

_RAW_EXPORT_CONSUMER = """
import json, sys
from pathlib import Path
import jax, jax.export, jax.numpy as jnp, numpy as np
from dew import _rime

def _forbid(*_args, **_kwargs):
    raise AssertionError("compiler invoked in compiler-free raw jax.export consumer")

_rime.resolve_cuda_tools = _forbid
_rime.assemble_and_inspect = _forbid
assert _rime.image_registry_count() == 0

exported_bytes = Path(sys.argv[1]).read_bytes()
bundle_bytes = Path(sys.argv[2]).read_bytes()
a_npy = Path(sys.argv[3])
b_npy = Path(sys.argv[4])
out_npy = Path(sys.argv[5])

_rime.registered()
installed = _rime.install_kernel_bundle(bundle_bytes)
assert installed == 1
exported = jax.export.deserialize(exported_bytes)
a = jnp.asarray(np.load(a_npy), dtype=jnp.bfloat16)
b = jnp.asarray(np.load(b_npy), dtype=jnp.bfloat16)
res = np.asarray(jax.jit(exported.call)(a, b), dtype=np.float32)
np.save(out_npy, res)
print(json.dumps({"shape": list(res.shape), "registry": _rime.image_registry_count()}))
"""

_CONCURRENT_TWO_RANK_PRODUCER = """
import json, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from dew import _rime
from dew.training import ahead

rank = int(sys.argv[1])
coordinator = sys.argv[2]
bundle_file = Path(sys.argv[3])
scratch_dir = Path(sys.argv[4])
scratch_dir.mkdir(parents=True, exist_ok=True)
m, k, n = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])

jax.distributed.initialize(
    coordinator_address=coordinator,
    num_processes=2,
    process_id=rank,
    initialization_timeout=60,
)
assert jax.process_count() == 2 and jax.process_index() == rank
assert len(jax.local_devices()) == 1 and len(jax.devices()) == 2

ptxas_path, _ = _rime.resolve_cuda_tools()
compiled_img = _rime.compile_gemm_bf16_leaf(
    "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(scratch_dir), with_sass=False
)
mesh = Mesh(np.array(jax.devices()), ("rank",))

@jax.jit
def distributed_row_parallel_gemm(a, b):
    def _rank_step(a_local, b_local):
        partial = _rime.gemm_bf16_leaf(
            a_local, b_local, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img
        )
        return jax.lax.psum(partial, "rank")

    return jax.shard_map(
        _rank_step,
        mesh=mesh,
        in_specs=(P(None, "rank"), P("rank", None)),
        out_specs=P(),
    )(a, b)

compiled_dist = distributed_row_parallel_gemm.lower(
    jax.ShapeDtypeStruct((m, k), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, "rank"))),
    jax.ShapeDtypeStruct((k, n), jnp.bfloat16, sharding=NamedSharding(mesh, P("rank", None))),
).compile()
if rank == 0:
    bundle_file.write_bytes(ahead.filed(ahead.Executable.of(compiled_dist)))
print(json.dumps({"rank": rank, "digest": compiled_img.image_digest}))
"""

_CONCURRENT_TWO_RANK_WORKER = """
import json, pickle, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from dew import _rime

def _forbid(*_args, **_kwargs):
    raise AssertionError("compiler invoked in compiler-free distributed rank")

_rime.resolve_cuda_tools = _forbid
_rime.assemble_and_inspect = _forbid

rank = int(sys.argv[1])
coordinator = sys.argv[2]
bundle_file = Path(sys.argv[3])
a_file = Path(sys.argv[4])
b_file = Path(sys.argv[5])
out_npy = Path(sys.argv[6])
report_json = Path(sys.argv[7])

jax.distributed.initialize(
    coordinator_address=coordinator,
    num_processes=2,
    process_id=rank,
    initialization_timeout=60,
)
assert jax.process_count() == 2 and jax.process_index() == rank
assert len(jax.local_devices()) == 1 and len(jax.devices()) == 2
assert _rime.image_registry_count() == 0

pkg = pickle.loads(bundle_file.read_bytes())
loaded = pkg.loaded(jax.devices())
assert _rime.image_registry_count() == 1

mesh = Mesh(np.array(jax.devices()), ("rank",))
local_dev = jax.local_devices()[0]
a_full = np.load(a_file)
b_full = np.load(b_file)
k_half = a_full.shape[1] // 2
a_local = jnp.asarray(a_full[:, rank * k_half : (rank + 1) * k_half], dtype=jnp.bfloat16)
b_local = jnp.asarray(b_full[rank * k_half : (rank + 1) * k_half, :], dtype=jnp.bfloat16)
a_sharded = jax.make_array_from_single_device_arrays(
    a_full.shape, NamedSharding(mesh, P(None, "rank")), [jax.device_put(a_local, local_dev)]
)
b_sharded = jax.make_array_from_single_device_arrays(
    b_full.shape, NamedSharding(mesh, P("rank", None)), [jax.device_put(b_local, local_dev)]
)
out = loaded(a_sharded, b_sharded)
out_local = np.asarray(out.addressable_shards[0].data, dtype=np.float32)
np.save(out_npy, out_local)
report_json.write_text(json.dumps({
    "rank": rank,
    "process_count": jax.process_count(),
    "global_devices": len(jax.devices()),
    "shape": list(out_local.shape),
    "registry": _rime.image_registry_count(),
}))
"""


def _build_python_cyclic_ladder(k: int, *, flip_arm_at: int | None = None) -> dict[str, object]:
    """Constructs `k` ordered diamonds with distinct arm labels closed into ONE cyclic SCC
    (`3k + 1` dict vertices, `4k + 1` edges, `2^k` root-return paths)."""
    spine: list[dict[str, object]] = [{"spine": i} for i in range(k + 1)]
    for i in range(k):
        left_tag, right_tag = ("R", "L") if flip_arm_at == i else ("L", "R")
        left = {"arm": f"{left_tag}:{i}", "next": spine[i + 1]}
        right = {"arm": f"{right_tag}:{i}", "next": spine[i + 1]}
        spine[i]["arms"] = [left, right]
    spine[k]["back"] = spine[0]
    return spine[0]


def test_canon_cyclic_ladder_deep_chain_and_value_sharing() -> None:
    prev_bytes = 0
    for k in (10, 50, 200):
        ladder = _build_python_cyclic_ladder(k)
        digest, stats = _stated.stated_with_stats(ladder, "cyclic ladder")
        assert digest.startswith(f"canon:v{_rime.CANON_VERSION}:")
        assert stats["cyclic_nodes"] > 0
        if prev_bytes > 0:
            assert stats["encoded_bytes"] < prev_bytes * 8, (prev_bytes, stats)
        prev_bytes = stats["encoded_bytes"]

    d_base = _stated.stated(_build_python_cyclic_ladder(64), "ladder base")
    d_flip = _stated.stated(_build_python_cyclic_ladder(64, flip_arm_at=37), "ladder flip")
    assert d_base != d_flip

    chain: list[object] = [0]
    for i in range(1, 3_000):
        chain = [i, chain]
    chain_digest, chain_stats = _stated.stated_with_stats(chain, "deep chain")
    assert chain_digest.startswith(f"canon:v{_rime.CANON_VERSION}:")
    assert chain_stats["cyclic_nodes"] == 0
    assert chain_stats["acyclic_nodes"] >= 3_000

    big: object = "leaf"
    for i in range(100):
        big = (i, big, big)
    big_digest, big_stats = _stated.stated_with_stats(big, "big diamond")
    assert big_digest.startswith(f"canon:v{_rime.CANON_VERSION}:")
    assert big_stats["nodes_visited"] < 1_000

    shared_small: object = "leaf"
    for i in range(6):
        shared_small = (i, shared_small, shared_small)

    def _expanded(depth: int) -> object:
        if depth == 0:
            return "leaf"
        return (depth - 1, _expanded(depth - 1), _expanded(depth - 1))

    assert _stated.stated(shared_small, "shared") == _stated.stated(_expanded(6), "expanded")
    assert _stated.stated({"a": 1, "b": 2}, "m1") != _stated.stated({"b": 2, "a": 1}, "m2")

    @dataclasses.dataclass(frozen=True)
    class _SampleRecord:
        alpha: int
        beta: str

    r1 = _SampleRecord(1, "x")
    with pytest.raises(_stated.Unestablished):
        _stated.stated(r1, "local record")

    sentinel = object()
    with pytest.raises(_stated.Unestablished):
        _stated.stated(sentinel, "opaque object")
    override_digest = _stated.stated(sentinel, "known sentinel", known={id(sentinel): ["known", 42]})
    assert isinstance(override_digest, str) and override_digest.startswith(
        f"canon:v{_rime.CANON_VERSION}:"
    )


def test_post_transform_region_arena_capture() -> None:
    scale_a = np.asarray(2.0, dtype=np.float32)
    scale_b = np.asarray(3.0, dtype=np.float32)

    def _make_fn(scale: np.ndarray):
        def _step(carry, x):
            y = carry + x * scale.astype(x.dtype)
            return y, y

        def _body(x):
            _, ys = jax.lax.scan(_step, jnp.zeros_like(x[0]), x)
            return ys

        return _body

    sample = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16)
    closed_a = jax.make_jaxpr(_make_fn(scale_a))(sample)
    closed_b = jax.make_jaxpr(_make_fn(scale_b))(sample)
    closed_a2 = jax.make_jaxpr(_make_fn(scale_a))(sample)

    cap_a = _rime.capture_closed_jaxpr(closed_a, numerics_policy="default", unsized_mesh=True)
    cap_a2 = _rime.capture_closed_jaxpr(closed_a2, numerics_policy="default", unsized_mesh=True)
    cap_b = _rime.capture_closed_jaxpr(closed_b, numerics_policy="default", unsized_mesh=True)
    cap_acc = _rime.capture_closed_jaxpr(closed_a, numerics_policy="accurate", unsized_mesh=True)

    assert cap_a.portable and cap_b.portable
    assert cap_a.semantic_key == cap_a2.semantic_key
    assert cap_a.semantic_key != cap_b.semantic_key
    assert cap_a.semantic_key != cap_acc.semantic_key
    # Replay boundary table is retained 1-to-1 with Rust RegionArena boundaries.
    assert len(cap_a.replay_boundaries) == cap_a.builder.boundary_count()
    assert len(cap_a.replay_boundaries) >= 1
    assert any(eqn.primitive.name == "scan" for eqn in cap_a.replay_boundaries)

    # Context-qualified subregion DAG memoization: depth-20 diamond of nested jit subregions
    # (2^20 = 1,048,576 paths, only 21 unique subregions) encodes in O(V + E).
    depth = 20
    layer_fn = jax.jit(lambda x: x + jnp.bfloat16(1.0))
    for _ in range(depth):
        prev = layer_fn
        layer_fn = jax.jit(lambda x, f=prev: f(x) + f(x))
    closed_diamond = jax.make_jaxpr(layer_fn)(jax.ShapeDtypeStruct((4,), jnp.bfloat16))
    cap_diamond = _rime.capture_closed_jaxpr(closed_diamond)
    assert cap_diamond.builder.region_count() <= depth + 3, cap_diamond.builder.region_count()
    assert len(cap_diamond.replay_boundaries) == cap_diamond.builder.boundary_count()

    # Distinct same-type opaque parameters never collide and mark the capture nonportable.
    def _make_cb(bias: float):
        return lambda x: x + np.asarray(bias, dtype=np.float32)

    cb1 = _make_cb(1.0)
    cb2 = _make_cb(2.0)
    spec_cb = jax.ShapeDtypeStruct((4,), jnp.float32)
    c_cb1 = jax.make_jaxpr(lambda x: jax.pure_callback(cb1, spec_cb, x))(spec_cb)
    c_cb2 = jax.make_jaxpr(lambda x: jax.pure_callback(cb2, spec_cb, x))(spec_cb)
    cap_cb1 = _rime.capture_closed_jaxpr(c_cb1)
    cap_cb2 = _rime.capture_closed_jaxpr(c_cb2)
    assert not cap_cb1.portable and not cap_cb2.portable
    assert cap_cb1.semantic_key != cap_cb2.semantic_key
    assert cb1 in cap_cb1.opaque_params and cb2 in cap_cb2.opaque_params

    devices = jax.devices("cpu")
    m1 = Mesh(np.array(devices[:1]), ("data",), axis_types=(AxisType.Explicit,))
    s1 = NamedSharding(m1, P("data", None))
    aval_m1 = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16, sharding=s1)
    c_m1 = jax.make_jaxpr(lambda x: x + jnp.bfloat16(1.0))(aval_m1)
    cap_unsized = _rime.capture_closed_jaxpr(c_m1, unsized_mesh=True)
    cap_sized = _rime.capture_closed_jaxpr(c_m1, unsized_mesh=False)
    assert cap_unsized.semantic_key != cap_sized.semantic_key


def test_region_capture_partial_and_unknown_jax_opaque() -> None:
    """`jax.tree_util.Partial` with extra attributes preserves func/args/keywords and attributes;
    dataclass subclasses of `Partial` and arbitrary JAX-namespace objects stay nonportable."""
    import operator

    spec_cb = jax.ShapeDtypeStruct((4,), jnp.float32)
    p_add1 = jax.tree_util.Partial(operator.add, 1)
    p_add1.__dict__["label"] = "offset"
    p_add1_same = jax.tree_util.Partial(operator.add, 1)
    p_add1_same.__dict__["label"] = "offset"
    p_add2 = jax.tree_util.Partial(operator.add, 2)
    p_add2.__dict__["label"] = "offset"
    p_add1_other = jax.tree_util.Partial(operator.add, 1)
    p_add1_other.__dict__["label"] = "other"

    def _four_cb(x):
        return (
            jax.pure_callback(p_add1, spec_cb, x)
            + jax.pure_callback(p_add1_same, spec_cb, x)
            + jax.pure_callback(p_add2, spec_cb, x)
            + jax.pure_callback(p_add1_other, spec_cb, x)
        )

    closed_four = jax.make_jaxpr(_four_cb)(spec_cb)
    cap_four = _rime.capture_closed_jaxpr(closed_four)
    assert not cap_four.portable
    # Only `operator.add` is opaque; all four Partials share that single opaque leaf.
    assert cap_four.opaque_params == (operator.add,)

    # Compare structural root digests for all four callback params inside ONE session
    # (sharing one session nonce and one `operator.add` slot) to prove bound args and `.label`
    # themselves distinguish them.
    cb_eqns = [eqn for eqn in closed_four.jaxpr.eqns if eqn.primitive.name == "pure_callback"]
    assert len(cb_eqns) == 4
    enc = _rime._RegionEncoder()
    roots = [enc._need_param_root(eqn.params["callback"]) for eqn in cb_eqns]
    enc._drain_param_worklist()
    digests, _ = enc._param_session.finalize_many_digest_bytes(roots)
    d_1, d_1_same, d_2, d_lbl = digests
    assert d_1 == d_1_same
    assert d_1 != d_2
    assert d_1 != d_lbl
    assert d_2 != d_lbl

    # Dataclass subclass of `jax.tree_util.Partial` must NEVER collapse to its dataclass fields.
    @dataclasses.dataclass(init=False, eq=False)
    class _OffsetPartial(jax.tree_util.Partial):
        label: str = "offset"

    sub1 = _OffsetPartial(operator.add, 1)
    sub2 = _OffsetPartial(operator.add, 2)
    closed_sub = jax.make_jaxpr(
        lambda x: jax.pure_callback(sub1, spec_cb, x) + jax.pure_callback(sub2, spec_cb, x)
    )(spec_cb)
    cap_sub = _rime.capture_closed_jaxpr(closed_sub)
    assert not cap_sub.portable
    assert sub1 in cap_sub.opaque_params and sub2 in cap_sub.opaque_params
    sub_eqns = [eqn for eqn in closed_sub.jaxpr.eqns if eqn.primitive.name == "pure_callback"]
    enc_sub = _rime._RegionEncoder()
    sub_roots = [enc_sub._need_param_root(eqn.params["callback"]) for eqn in sub_eqns]
    enc_sub._drain_param_worklist()
    sub_digests, _ = enc_sub._param_session.finalize_many_digest_bytes(sub_roots)
    assert sub_digests[0] != sub_digests[1]

    class _PseudoJaxNative:
        __module__ = "jax._src.synthetic_native"

        def __init__(self, label: str) -> None:
            self.label = label

    n1 = _PseudoJaxNative("same")
    n2 = _PseudoJaxNative("same")
    cap_n = _capture_single_param("opaque_native", (n1, n2))
    assert not cap_n.portable
    assert n1 in cap_n.opaque_params and n2 in cap_n.opaque_params
    enc_n = _rime._RegionEncoder()
    n_roots = [enc_n._need_param_root(n1), enc_n._need_param_root(n2)]
    enc_n._drain_param_worklist()
    n_digests, _ = enc_n._param_session.finalize_many_digest_bytes(n_roots)
    assert n_digests[0] != n_digests[1]


def test_region_capture_typed_float_and_complex_nan_bits() -> None:
    """`TypedFloat` and `TypedComplex` literals preserve exact NaN sign/payload bits in canonical
    byte order while matching identical bits across captures."""
    from jax._src import flattree as jax_flattree, literals as jax_literals

    pos_nan = math.copysign(math.nan, 1.0)
    neg_nan = math.copysign(math.nan, -1.0)

    def _scan_with_typed_nan(scalar_lit: jax_literals.TypedFloat):
        def _body(carry, x):
            return carry + jax.lax.bitcast_convert_type(scalar_lit, jnp.uint32), x

        return jax.make_jaxpr(
            lambda carry, xs: jax.lax.scan(_body, carry, xs)
        )(jnp.zeros((), jnp.uint32), jnp.zeros((2,), jnp.float32))

    tf_pos_a = jax_literals.TypedFloat(pos_nan, np.dtype("float32"))
    tf_pos_b = jax_literals.TypedFloat(pos_nan, np.dtype("float32"))
    tf_neg = jax_literals.TypedFloat(neg_nan, np.dtype("float32"))
    cap_scan_pos_a = _rime.capture_closed_jaxpr(_scan_with_typed_nan(tf_pos_a))
    cap_scan_pos_b = _rime.capture_closed_jaxpr(_scan_with_typed_nan(tf_pos_b))
    cap_scan_neg = _rime.capture_closed_jaxpr(_scan_with_typed_nan(tf_neg))
    assert cap_scan_pos_a.portable and cap_scan_pos_b.portable and cap_scan_neg.portable
    assert cap_scan_pos_a.semantic_key == cap_scan_pos_b.semantic_key
    assert cap_scan_pos_a.semantic_key != cap_scan_neg.semantic_key

    cap_ft_pos_a = _capture_single_param("ft_typed_float", jax_flattree.FTStatic(tf_pos_a))
    cap_ft_pos_b = _capture_single_param("ft_typed_float", jax_flattree.FTStatic(tf_pos_b))
    cap_ft_neg = _capture_single_param("ft_typed_float", jax_flattree.FTStatic(tf_neg))
    assert cap_ft_pos_a.portable and cap_ft_pos_b.portable and cap_ft_neg.portable
    assert cap_ft_pos_a.semantic_key == cap_ft_pos_b.semantic_key
    assert cap_ft_pos_a.semantic_key != cap_ft_neg.semantic_key

    tc_pos_re = jax_literals.TypedComplex(complex(pos_nan, 0.0), np.dtype("complex64"))
    tc_neg_re = jax_literals.TypedComplex(complex(neg_nan, 0.0), np.dtype("complex64"))
    tc_pos_im = jax_literals.TypedComplex(complex(0.0, pos_nan), np.dtype("complex64"))
    tc_neg_im = jax_literals.TypedComplex(complex(0.0, neg_nan), np.dtype("complex64"))
    cap_tc_pr_a = _capture_single_param("typed_complex", tc_pos_re)
    cap_tc_pr_b = _capture_single_param(
        "typed_complex", jax_literals.TypedComplex(complex(pos_nan, 0.0), np.dtype("complex64"))
    )
    cap_tc_nr = _capture_single_param("typed_complex", tc_neg_re)
    cap_tc_pi = _capture_single_param("typed_complex", tc_pos_im)
    cap_tc_ni = _capture_single_param("typed_complex", tc_neg_im)
    assert all(c.portable for c in (cap_tc_pr_a, cap_tc_pr_b, cap_tc_nr, cap_tc_pi, cap_tc_ni))
    assert cap_tc_pr_a.semantic_key == cap_tc_pr_b.semantic_key
    assert cap_tc_pr_a.semantic_key != cap_tc_nr.semantic_key
    assert cap_tc_pi.semantic_key != cap_tc_ni.semantic_key


def test_region_aval_placement_and_typed_axes() -> None:
    """Full aval placement identity (`layout`, `memory_space`, `PartitionSpec.(unreduced/reduced)`,
    `manual_axis_type`) and injective typed mesh axes (`1` vs `'1'` vs `True`) never collide."""
    from jax.experimental.layout import Layout
    from jax.extend import core as jcore
    from jax.sharding import AbstractMesh

    m2 = AbstractMesh(
        (1, 1, 1),
        ("data", "x", "m"),
        axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Manual),
    )
    base_aval = ShapedArray((4, 8), jnp.bfloat16, sharding=NamedSharding(m2, P("data", None)))

    def _capture_aval(aval: ShapedArray) -> str:
        v_in = jcore.Var(aval)
        jpr = jcore.Jaxpr([], [v_in], [v_in], [])
        return _rime.capture_closed_jaxpr(jpr).semantic_key

    k_base = _capture_aval(base_aval)
    k_host = _capture_aval(base_aval.update(memory_space=jax.memory.Space.Host))
    k_lay01 = _capture_aval(base_aval.update(layout=Layout((0, 1))))
    k_lay10 = _capture_aval(base_aval.update(layout=Layout((1, 0))))
    k_lay_tiled = _capture_aval(base_aval.update(layout=Layout((0, 1), tiling=((8, 128),))))
    k_lay_auto = _capture_aval(base_aval.update(layout=Layout.AUTO))
    assert k_lay_auto == k_base
    k_spec_unred = _capture_aval(
        base_aval.update(sharding=NamedSharding(m2, P("data", None, unreduced={"x"})))
    )
    k_spec_red = _capture_aval(
        base_aval.update(sharding=NamedSharding(m2, P("data", None, reduced={"x"})))
    )
    k_mat_var = _capture_aval(
        base_aval.update(manual_axis_type=jax.sharding.ManualAxisType(varying=frozenset({"m"})))
    )
    k_mat_unred = _capture_aval(
        base_aval.update(manual_axis_type=jax.sharding.ManualAxisType(unreduced=frozenset({"m"})))
    )
    k_mat_red = _capture_aval(
        base_aval.update(manual_axis_type=jax.sharding.ManualAxisType(reduced=frozenset({"m"})))
    )
    assert len({
        k_base, k_host, k_lay01, k_lay10, k_lay_tiled,
        k_spec_unred, k_spec_red, k_mat_var, k_mat_unred, k_mat_red,
    }) == 10

    typed_mesh_int_str = AbstractMesh((1, 1), (1, "1"))
    k_axis_int = _capture_aval(base_aval.update(sharding=NamedSharding(typed_mesh_int_str, P(1))))
    k_axis_str = _capture_aval(base_aval.update(sharding=NamedSharding(typed_mesh_int_str, P("1"))))
    assert k_axis_int != k_axis_str

    bool_axis = True
    typed_mesh_bool_str = AbstractMesh((1, 1), (bool_axis, "True"))
    k_axis_bool = _capture_aval(base_aval.update(sharding=NamedSharding(typed_mesh_bool_str, P(bool_axis))))
    k_axis_bstr = _capture_aval(base_aval.update(sharding=NamedSharding(typed_mesh_bool_str, P("True"))))
    assert k_axis_bool != k_axis_bstr

    typed_mesh_bytes_str = AbstractMesh((1, 1), (b"1", "1"))
    k_axis_bytes = _capture_aval(base_aval.update(sharding=NamedSharding(typed_mesh_bytes_str, P(b"1"))))
    k_axis_sbytes = _capture_aval(base_aval.update(sharding=NamedSharding(typed_mesh_bytes_str, P("1"))))
    assert k_axis_bytes != k_axis_sbytes


def _capture_single_param(prim_name: str, param_value) -> _rime.CapturedRegion:
    from jax.extend import core as jcore

    base_aval = ShapedArray((4, 8), jnp.bfloat16)
    v_in = jcore.Var(base_aval)
    v_out = jcore.Var(base_aval)
    eqn = jcore.new_jaxpr_eqn(
        [v_in], [v_out], jcore.Primitive(prim_name), {"meta": param_value}, jcore.no_effects
    )
    return _rime.capture_closed_jaxpr(jcore.Jaxpr([], [v_in], [v_out], [eqn]))


def test_region_capture_param_dag_and_nested_frozenset_diamond() -> None:
    """Equation parameters use ONE CanonSession DAG/SCC codec: depth-60 tuple diamond, self-ref
    cycles, N=1000 bulk params, and d=40 nested frozenset diamond stay strictly linear in BOTH
    Python visits and Rust arena visits (zero mini-encoder re-traversal)."""
    from jax.extend import core as jcore

    base_aval = ShapedArray((4, 8), jnp.bfloat16)
    dummy_prim = jcore.Primitive("rime_test_param_dag")

    _cap = functools.partial(_capture_single_param, "rime_test_param_dag")

    diamond_a: object = ("leaf_a",)
    diamond_b: object = ("leaf_b",)
    for _ in range(60):
        diamond_a = (diamond_a, diamond_a)
        diamond_b = (diamond_b, diamond_b)
    cap_da1 = _cap(diamond_a)
    cap_da2 = _cap(diamond_a)
    cap_db = _cap(diamond_b)
    assert cap_da1.portable and cap_db.portable
    assert cap_da1.semantic_key == cap_da2.semantic_key and cap_da1.semantic_key != cap_db.semantic_key

    # Nested immutable frozenset diamond: S[0] = frozenset(), S[i+1] = frozenset(((0, S[i]), (1, S[i]))).
    # 3 new objects/level, 2^40 expanded leaves — BOTH Python visits AND Rust visits stay strictly O(d)
    # and reversed element construction order yields the exact same semantic key.
    depth = 40
    set_fwd: frozenset[object] = frozenset()
    set_rev: frozenset[object] = frozenset()
    for _ in range(depth):
        set_fwd = frozenset(((0, set_fwd), (1, set_fwd)))
        set_rev = frozenset(((1, set_rev), (0, set_rev)))
    cap_sf = _cap(set_fwd)
    cap_sr = _cap(set_rev)
    assert cap_sf.portable and cap_sr.portable
    assert cap_sf.semantic_key == cap_sr.semantic_key
    assert cap_sf.python_objects_visited <= 6 * depth, cap_sf.python_objects_visited
    assert cap_sf.param_canon_stats["nodes_visited"] <= 8 * depth, cap_sf.param_canon_stats
    assert cap_sf.param_canon_stats["sort_comparisons"] > 0, cap_sf.param_canon_stats

    # Pre-trace `_stated.stated` deliberately preserves observed Python set iteration order
    # (for policies doing `next(iter(names))`), while typed IR unordered sets in
    # `capture_closed_jaxpr` are canonicalized order-invariantly.
    collide_a = 1
    collide_b = 1 + ((1 << 61) - 1)
    assert collide_a != collide_b and hash(collide_a) == hash(collide_b)
    set_ab = {collide_a, collide_b}
    set_ba = {collide_b, collide_a}
    assert set_ab == set_ba and list(set_ab) != list(set_ba)
    assert _stated.stated(set_ab, "pretrace_set") != _stated.stated(set_ba, "pretrace_set")
    assert _cap(frozenset(set_ab)).semantic_key == _cap(frozenset(set_ba)).semantic_key

    cyc_a: list[object] = ["head"]
    cyc_a.append(cyc_a)
    cyc_b: list[object] = ["tail"]
    cyc_b.append(cyc_b)
    cyc_dict: dict[str, object] = {"tag": "ring"}
    cyc_dict["self"] = cyc_dict
    cap_ca1 = _cap(cyc_a)
    cap_ca2 = _cap(cyc_a)
    cap_cb = _cap(cyc_b)
    cap_cd = _cap(cyc_dict)
    assert cap_ca1.portable and cap_cb.portable and cap_cd.portable
    assert cap_ca1.semantic_key == cap_ca2.semantic_key
    assert len({cap_ca1.semantic_key, cap_cb.semantic_key, cap_cd.semantic_key}) == 3

    n_tiny = 1000
    v_cur = jcore.Var(base_aval)
    v_start = v_cur
    many_eqns = []
    shared_tag = ("shared_param_leaf",)
    for idx in range(n_tiny):
        v_nxt = jcore.Var(base_aval)
        many_eqns.append(
            jcore.new_jaxpr_eqn([v_cur], [v_nxt], dummy_prim, {"meta": (idx, shared_tag)}, jcore.no_effects)
        )
        v_cur = v_nxt
    cap_many = _rime.capture_closed_jaxpr(jcore.Jaxpr([], [v_start], [v_cur], many_eqns))
    assert cap_many.portable
    assert cap_many.param_canon_stats["nodes_visited"] <= 6 * n_tiny, cap_many.param_canon_stats
    assert cap_many.param_canon_stats["edges_visited"] <= 6 * n_tiny, cap_many.param_canon_stats
    assert cap_many.param_canon_stats["encoded_bytes"] < 512 * n_tiny, cap_many.param_canon_stats


def test_region_capture_overlapping_ring_and_cayley4_topology() -> None:
    """Overlapping N=256 cyclic multi-root ring stays O(N), and 4-list Cayley A vs B distinguishes
    exact cyclic topology while staying allocation-order invariant in `_stated` and `capture_closed_jaxpr`."""
    from jax.extend import core as jcore

    base_aval = ShapedArray((4, 8), jnp.bfloat16)
    dummy_prim = jcore.Primitive("rime_test_param_cyclic")

    n_ring = 256
    ring_nodes: list[list[object]] = [["anchor"] if i == 0 else [] for i in range(n_ring)]
    for i in range(n_ring):
        ring_nodes[i].append(ring_nodes[(i + 1) % n_ring])
    vr_cur = jcore.Var(base_aval)
    vr_start = vr_cur
    ring_eqns = []
    for i in range(n_ring):
        vr_nxt = jcore.Var(base_aval)
        ring_eqns.append(
            jcore.new_jaxpr_eqn([vr_cur], [vr_nxt], dummy_prim, {"entry": ring_nodes[i]}, jcore.no_effects)
        )
        vr_cur = vr_nxt
    cap_ring = _rime.capture_closed_jaxpr(jcore.Jaxpr([], [vr_start], [vr_cur], ring_eqns))
    assert cap_ring.portable
    assert cap_ring.param_canon_stats["nodes_visited"] < 16 * n_ring, cap_ring.param_canon_stats
    assert cap_ring.param_canon_stats["edges_visited"] < 16 * n_ring, cap_ring.param_canon_stats
    assert cap_ring.param_canon_stats["encoded_bytes"] < 1024 * n_ring, cap_ring.param_canon_stats
    ring_eqns_swapped = list(ring_eqns)
    ring_eqns_swapped[0] = jcore.new_jaxpr_eqn(
        ring_eqns[0].invars, ring_eqns[0].outvars, dummy_prim, {"entry": ring_nodes[1]}, jcore.no_effects
    )
    cap_ring_swapped = _rime.capture_closed_jaxpr(
        jcore.Jaxpr([], [vr_start], [vr_cur], ring_eqns_swapped)
    )
    assert cap_ring.semantic_key != cap_ring_swapped.semantic_key

    def _make_cayley4(step2: int, alloc_order: tuple[int, ...]) -> list[object]:
        slots: list[list[object]] = [[] for _ in range(4)]
        for idx in alloc_order:
            slots[idx] = []
        for i in range(4):
            slots[i].extend([slots[(i + 1) % 4], slots[(i + step2) % 4]])
        return slots[0]

    a_fwd = _make_cayley4(2, (0, 1, 2, 3))
    a_perm = _make_cayley4(2, (3, 1, 0, 2))
    b_fwd = _make_cayley4(3, (0, 1, 2, 3))
    b_perm = _make_cayley4(3, (2, 0, 3, 1))
    assert a_fwd[1] is a_fwd[0][0] and b_fwd[1] is not b_fwd[0][0]

    assert _stated.stated(a_fwd, "cayley") == _stated.stated(a_perm, "cayley")
    assert _stated.stated(b_fwd, "cayley") == _stated.stated(b_perm, "cayley")
    assert _stated.stated(a_fwd, "cayley") != _stated.stated(b_fwd, "cayley")

    cap_af = _capture_single_param("rime_test_param_cyclic", a_fwd)
    cap_ap = _capture_single_param("rime_test_param_cyclic", a_perm)
    cap_bf = _capture_single_param("rime_test_param_cyclic", b_fwd)
    cap_bp = _capture_single_param("rime_test_param_cyclic", b_perm)
    assert cap_af.semantic_key == cap_ap.semantic_key
    assert cap_bf.semantic_key == cap_bp.semantic_key
    assert cap_af.semantic_key != cap_bf.semantic_key


def test_region_capture_unordered_cyclic_key_portability() -> None:
    """Unordered maps with cyclic frozen-dataclass keys separate portably via acyclic label fields
    regardless of insertion order; ambiguous cyclic keys, nested unordered cyclic frozensets, and
    equal acyclic (`nan`) keys with cyclic values refuse portable keying; N distinct string keys
    sharing one degree-N cyclic list scale linearly (`O(V + E)` via memoized discriminators)."""
    _capture_with_param = functools.partial(_capture_single_param, "rime_test_param_cyclic_map")

    @dataclasses.dataclass(frozen=True)
    class _LabeledCyclicKey:
        label: str
        cyc: list[object] = dataclasses.field(compare=False, hash=False)

    @dataclasses.dataclass(frozen=True, eq=False)
    class _DeepCyclicKey:
        cyc: list[object] = dataclasses.field(compare=False, hash=False)

    cyc_k1: list[object] = []
    cyc_k1.append(cyc_k1)
    cyc_k2: list[object] = []
    cyc_k2.append(cyc_k2)
    ka = _LabeledCyclicKey("a", cyc_k1)
    kb = _LabeledCyclicKey("b", cyc_k2)
    cap_dc1 = _capture_with_param({ka: 0, kb: 0})
    cap_dc2 = _capture_with_param({kb: 0, ka: 0})
    assert cap_dc1.portable and cap_dc2.portable
    assert cap_dc1.param_canon_stats["unordered_cyclic_tie"] == 0
    assert cap_dc1.semantic_key == cap_dc2.semantic_key

    deep_a: list[object] = ["a"]
    deep_a.append(deep_a)
    deep_b: list[object] = ["b"]
    deep_b.append(deep_b)
    dk_a, dk_b = _DeepCyclicKey(deep_a), _DeepCyclicKey(deep_b)
    tie_map = {dk_a: 0, dk_b: 0}
    assert len(tie_map) == 2
    cap_tie = _capture_with_param(tie_map)
    assert cap_tie.param_canon_stats["unordered_cyclic_tie"] == 1
    assert not cap_tie.portable

    # Nested unordered cyclic frozensets `{0, K_a}` vs `{0, K_b}` normalize order-independently
    # and refuse portable keying rather than letting raw set order pick DFS ordinals.
    fa, fb = frozenset({0, dk_a}), frozenset({0, dk_b})
    nested_map = {fa: 0, fb: 0}
    assert len(nested_map) == 2
    cap_nested = _capture_with_param(nested_map)
    assert cap_nested.param_canon_stats["unordered_cyclic_tie"] == 1
    assert not cap_nested.portable

    # Two distinct `float('nan')` keys (identical acyclic digest) paired with 1-hop-tied cyclic
    # values MUST also refuse portable keying.
    val_a: list[object] = []
    val_a.append(["a", val_a])
    val_b: list[object] = []
    val_b.append(["b", val_b])
    nan_map = {float("nan"): val_a, float("nan"): val_b}
    assert len(nan_map) == 2
    cap_nan = _capture_with_param(nan_map)
    assert cap_nan.param_canon_stats["unordered_cyclic_tie"] == 1
    assert not cap_nan.portable

    # Linearity: N distinct string keys sharing one degree-N cyclic list must visit O(N) edges.
    n_keys = 500
    shared_cyc: list[object] = [0] * n_keys
    shared_cyc.insert(0, shared_cyc)
    cap_shared = _capture_with_param({f"k{i}": shared_cyc for i in range(n_keys)})
    assert cap_shared.portable
    assert cap_shared.param_canon_stats["unordered_cyclic_tie"] == 0
    assert cap_shared.param_canon_stats["edges_visited"] < 20 * n_keys, cap_shared.param_canon_stats


def _assert_slice1_nvdisasm_and_keys(ptxas_path, tmp_path, fp: dict, ver: tuple[int, int, int]) -> None:
    import importlib.util

    from dew._rime import capture as _rime_capture

    # CUDA 12 `nvidia.cuda_nvcc` ships no sibling `nvdisasm` yet must discover `nvdisasm` via
    # `dew._devices.nvdisasm()` and assemble `sm_103a` on CUDA 12.9+ without hardcoded gates.
    if importlib.util.find_spec("nvidia.cuda_nvcc") is not None:
        cu12_ptxas, cu12_nvdisasm = _rime.resolve_cuda_tools(
            preferred_package="nvidia.cuda_nvcc", include_nvdisasm=True
        )
        assert cu12_nvdisasm is not None and cu12_nvdisasm.is_file()
        cu12_img = _rime.compile_gemm_bf16_leaf(
            "sm_103a", ptxas_path=str(cu12_ptxas), scratch_dir=str(tmp_path), with_sass=True
        )
        assert cu12_img.sass is not None and not cu12_img.sass.has_spills

    # Explicit `ptxas` without a sibling `nvdisasm` still resolves `nvdisasm` via `_devices` when
    # auditing SASS, skips `nvdisasm` completely when keying or compiling with `with_sass=False`,
    # and fails loudly when `with_sass=True` cannot resolve or probe `nvdisasm`.
    iso_bin = tmp_path / "isolated_bin"
    iso_bin.mkdir()
    iso_ptxas = iso_bin / "ptxas"
    iso_ptxas.symlink_to(ptxas_path)
    iso_tc = _rime.resolve_cuda_toolchain(
        ptxas_path=str(iso_ptxas), require_compiler=True, need_nvdisasm=True
    )
    assert iso_tc.nvdisasm is not None and iso_tc.nvdisasm.is_file()
    iso_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(iso_ptxas), scratch_dir=str(tmp_path), with_sass=True
    )
    assert iso_img.sass is not None and not iso_img.sass.has_spills

    class _ProbeFailedError(RuntimeError):
        pass

    def _broken_nvdisasm():
        raise _ProbeFailedError

    plain_tc = _rime.resolve_cuda_toolchain(
        ptxas_path=str(iso_ptxas), require_compiler=True, nvdisasm_resolver=_broken_nvdisasm
    )
    assert plain_tc.ptxas == iso_ptxas.resolve() and plain_tc.nvdisasm is None
    plain_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a",
        ptxas_path=str(iso_ptxas),
        scratch_dir=str(tmp_path),
        with_sass=False,
        nvdisasm_resolver=_broken_nvdisasm,
    )
    assert plain_img.sass is None and plain_img.image_digest == iso_img.image_digest
    with pytest.raises(_ProbeFailedError):
        _rime.compile_gemm_bf16_leaf(
            "sm_90a",
            ptxas_path=str(iso_ptxas),
            scratch_dir=str(tmp_path),
            with_sass=True,
            nvdisasm_resolver=_broken_nvdisasm,
        )

    with pytest.raises(FileNotFoundError):
        _rime.compile_gemm_bf16_leaf(
            "sm_90a",
            ptxas_path=str(iso_ptxas),
            scratch_dir=str(tmp_path),
            with_sass=True,
            nvdisasm_resolver=lambda: None,
        )

    # Rust exports one canonical `CANON_NODE_KINDS` table consumed by both Python encoders via `NODE_KINDS`.
    assert set(_rime.CANON_NODE_KINDS.values()) == set(range(len(_rime.CANON_NODE_KINDS)))
    assert _rime.CANON_NODE_KINDS["NULL"] == _stated._NK.NULL == _rime_capture.NODE_KINDS.NULL
    assert _rime.CANON_NODE_KINDS["PARTIAL"] == _stated._NK.PARTIAL == _rime_capture.NODE_KINDS.PARTIAL
    assert _rime.CANON_NODE_KINDS["UNORDERED_MAP"] == _rime_capture.NODE_KINDS.UNORDERED_MAP

    sem = _rime.blake3_domain_bytes("sem", b"gemm")
    facts = _rime.blake3_domain_bytes("facts", b"sm_90a")
    sched_a = _rime.blake3_domain_bytes("sched", b"tile=16")
    sched_b = _rime.blake3_domain_bytes("sched", b"tile=32")
    opts = _rime.blake3_domain_bytes("opts", b"-O3")
    rk_a = _rime.derive_target_artifact_key(
        sem, "sm_90a", facts, sched_a, opts, 1, 1, 1, ver, fp["build_id"], fp["binary_blake3"], ["-O3"]
    )
    rk_b = _rime.derive_target_artifact_key(
        sem, "sm_90a", facts, sched_b, opts, 1, 1, 1, ver, fp["build_id"], fp["binary_blake3"], ["-O3"]
    )
    assert rk_a != rk_b


def test_slice1_ptx_assembly_and_cubin_zero_spill_sm90a_sm100a_sm103a(tmp_path) -> None:
    # Verify TensorView + GemmLaunchPlan mechanically derive layouts (major-to-minor), dims, and grid.
    plan_nn = _rime.GemmLaunchPlan.derive(
        (_M, _K),
        (_K, _N),
        dtype="bfloat16",
        transpose_a=False,
        transpose_b=False,
        accumulate_inplace=False,
        target_sm="sm_90a",
    )
    assert plan_nn.output_dims == ("M", "N")
    assert plan_nn.operand_dims == (("M", "K"), ("K", "N"))
    assert plan_nn.input_layouts == ((0, 1), (0, 1))
    assert plan_nn.output_layout == (0, 1)
    assert plan_nn.operand_views[0].xla_minor_to_major() == (1, 0)
    assert plan_nn.grid == (2, 3, 1)

    plan_tn = _rime.GemmLaunchPlan.derive(
        (_M, _K),
        (_K, _N),
        dtype="bfloat16",
        transpose_a=True,
        transpose_b=False,
        accumulate_inplace=True,
        target_sm="sm_90a",
    )
    assert plan_tn.input_layouts == ((1, 0), (0, 1), (0, 1))
    assert plan_tn.output_layout == (0, 1)
    assert plan_tn.input_output_aliases == {2: 0}
    assert plan_tn.operand_views[0].leading_dim() == _M

    # 64-bit K >= 2^32 fits in a single-block grid, and large M/N map onto legal CUDA grid-stride
    # bounds (grid.x <= 2^31 - 1, grid.y <= 65_535) rather than exceeding device grid limits.
    plan_large_k = _rime.GemmLaunchPlan.derive(
        (1, 1 << 32),
        (1 << 32, 1),
        dtype="bfloat16",
        transpose_a=False,
        transpose_b=False,
        accumulate_inplace=False,
        target_sm="sm_90a",
    )
    assert plan_large_k.grid == (1, 1, 1)
    plan_large_n = _rime.GemmLaunchPlan.derive(
        (1, 16),
        (16, (1 << 32) * _rime.GEMM_LEAF_TILE),
        dtype="bfloat16",
        transpose_a=False,
        transpose_b=False,
        accumulate_inplace=False,
        target_sm="sm_90a",
    )
    assert plan_large_n.grid == (_rime.CUDA_MAX_GRID_X, 1, 1)
    plan_skinny_m = _rime.GemmLaunchPlan.derive(
        (1_048_561, 1),
        (1, 1),
        dtype="bfloat16",
        transpose_a=False,
        transpose_b=False,
        accumulate_inplace=False,
        target_sm="sm_90a",
    )
    assert plan_skinny_m.grid == (1, _rime.CUDA_MAX_GRID_Y, 1)

    ptxas_path, nvdisasm_path = _rime.resolve_cuda_tools(include_nvdisasm=True)
    assert nvdisasm_path is not None and nvdisasm_path.is_file()
    fp = _rime.probe_ptxas_binary(str(ptxas_path), ["--gpu-name", "sm_90a", "-O3"])
    ver = fp["version"]
    assert ver >= (12, 0, 0)

    targets = ["sm_90a", "sm_100a"]
    if ver >= (12, 9, 0):
        targets.append("sm_103a")

    digests: dict[str, str] = {}
    for target in targets:
        assembled = _rime.compile_gemm_bf16_leaf(
            target,
            ptxas_path=str(ptxas_path),
            scratch_dir=str(tmp_path),
            with_sass=True,
        )
        assert assembled.cubin[:4] == b"\x7fELF"
        assert len(assembled.kernels) == 1
        primary = assembled.kernels[0]
        assert primary.name == _rime.GEMM_BF16_LEAF_SYMBOL
        assert primary.registers > 0
        assert primary.frame_bytes == 0, f"{target} spilled frame bytes: {primary}"
        assert primary.max_threads == (16, 16, 1)
        assert assembled.notes == (), f"{target} emitted ptxas notes: {assembled.notes}"
        assert assembled.sass is not None, f"{target} with_sass=True returned unaudited sass=None"
        assert not assembled.sass.has_spills, f"{target} SASS spilled: {assembled.sass}"
        assert assembled.sass.local_loads == 0 and assembled.sass.local_stores == 0
        print(
            f"[RECEIPT] target={target} cubin_bytes={len(assembled.cubin)} "
            f"regs={primary.registers} frame={primary.frame_bytes} "
            f"sass_spills={assembled.sass.has_spills} "
            f"digest={assembled.image_digest[:16]}"
        )
        digests[target] = assembled.image_digest

    assert len(set(digests.values())) == len(targets)
    _assert_slice1_nvdisasm_and_keys(ptxas_path, tmp_path, fp, ver)


def test_abi_proof_multi_site_dedup_and_hlo_manifest(tmp_path, monkeypatch) -> None:
    ptxas_path, _ = _rime.resolve_cuda_tools()
    img_a = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    cubin_size = len(img_a.cubin)
    assert cubin_size > 1_000

    n_sites = 32
    multi_site_gemm = make_repeated_gemm_chain(
        n_sites, target_sm="sm_90a", platform="cpu", compiled_image=img_a
    )

    shape_a = jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16)
    shape_b = jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16)
    lowered = multi_site_gemm.lower(shape_a, shape_b)
    stats = _rime.lowered_artifact_stats(lowered, forbidden=(str(tmp_path), str(ptxas_path)))
    assert not stats.contains_forbidden_substrings
    assert stats.ir_bytes < n_sites * cubin_size // 4
    assert stats.image_digests == (img_a.image_digest,)

    _, exec_pkg, bundle_digests = compile_and_verify_single_bundle(
        lowered, img_a.image_digest, monkeypatch, uncached
    )
    print(
        f"[RECEIPT] cpu_32site ir_bytes={stats.ir_bytes} cubin_bytes={cubin_size} "
        f"bundle_bytes={len(exec_pkg.kernel_bundle)} multiplicity={len(bundle_digests)}"
    )

    # Dew's live `compiling.xla_compiled(lowered, None)` seam records the authoritative
    # lowering-time manifest in `_requirements(lowered)` so `ahead.Executable.of` exports the
    # exact multiplicity-1 bundle directly.
    from dew.nn.kernels.templates import compiling

    with uncached():
        compiled_live = compiling.xla_compiled(lowered, None)
    exec_from_live = ahead.Executable.of(compiled_live)
    assert exec_from_live.kernel_bundle is not None
    _, live_digests = _rime.inspect_kernel_bundle(exec_from_live.kernel_bundle)
    assert live_digests == [img_a.image_digest]

    # Adversarial non-Rime constant containing target name + valid DWLD launch descriptor bytes
    # must NEVER trigger bundle emission or false-positive failure (typed custom-call walk only).
    valid_desc_hex = _rime.encode_launch_descriptor(
        img_a.image_digest,
        img_a.recipe_key,
        "sm_90a",
        _rime.GEMM_BF16_LEAF_SYMBOL,
        (1, 1, 1),
        (16, 16, 1),
        (0, 0, 0),
        _rime.GEMM_LEAF_SMEM_BYTES,
        0,
        2,
        1,
    )
    poison_payload = (
        _rime.CUDA_TARGET_NAME.encode()
        + b":"
        + _rime.CPU_ABI_TARGET_NAME.encode()
        + b":"
        + valid_desc_hex.encode()
        + bytes.fromhex(valid_desc_hex)
    )
    poison_arr = np.frombuffer(poison_payload, dtype=np.uint8).copy()

    @jax.jit
    def non_rime_with_poison_const(x: jax.Array) -> jax.Array:
        return x + jnp.asarray(poison_arr, dtype=jnp.uint8)

    with uncached():
        poison_compiled = non_rime_with_poison_const.lower(
            jax.ShapeDtypeStruct(poison_arr.shape, jnp.uint8)
        ).compile()
    assert _rime.bundle_for_compiled(poison_compiled) is None
    assert ahead.Executable.of(poison_compiled).kernel_bundle is None
    poison_exported = jax.export.export(non_rime_with_poison_const)(
        jax.ShapeDtypeStruct(poison_arr.shape, jnp.uint8)
    )
    assert _rime.bundle_for_exported(poison_exported) is None


def test_preassembly_schedule_keys_and_unified_cuda_toolchain(tmp_path, monkeypatch) -> None:
    """Preassembly lookup keys incorporate PTX content + unified `CudaToolchain` identity across
    explicit `ptxas_path`/`DEW_PTXAS`, `cuda12` vs `cuda13`, truly compiler-free runtime-only hosts
    (no assembler dist metadata), and `DEW_RIME_TOOLCHAIN` override."""
    import importlib.metadata

    base_ptx = _rime.emit_gemm_bf16_leaf("sm_90a")
    k_default = _rime.gemm_bf16_leaf_schedule_key("sm_90a")
    k_changed_ptx = _rime.gemm_bf16_leaf_schedule_key("sm_90a", ptx_source=base_ptx + "\n// changed\n")
    assert k_default != k_changed_ptx

    fake_ptxas_a = tmp_path / "ptxas_a"
    fake_ptxas_b = tmp_path / "ptxas_b"
    fake_ptxas_a.write_bytes(b"assembler-binary-a")
    fake_ptxas_b.write_bytes(b"assembler-binary-b")
    tc_a = _rime.resolve_cuda_toolchain(ptxas_path=str(fake_ptxas_a), require_compiler=True)
    tc_b = _rime.resolve_cuda_toolchain(ptxas_path=str(fake_ptxas_b), require_compiler=True)
    assert tc_a.ptxas == fake_ptxas_a.resolve() and tc_b.ptxas == fake_ptxas_b.resolve()
    k_asm_a = _rime.gemm_bf16_leaf_schedule_key("sm_90a", ptxas_path=str(fake_ptxas_a))
    k_asm_b = _rime.gemm_bf16_leaf_schedule_key("sm_90a", ptxas_path=str(fake_ptxas_b))

    with monkeypatch.context() as patched:
        from dew import _devices

        patched.setattr(_devices, "nvdisasm", lambda: (_ for _ in ()).throw(RuntimeError("broken nvdisasm")))
        patched.setenv("DEW_PTXAS", str(fake_ptxas_a))
        tc_env_a = _rime.resolve_cuda_toolchain(ptxas_path=None, require_compiler=True)
        k_env_a = _rime.gemm_bf16_leaf_schedule_key("sm_90a")
        k_explicit_broken = _rime.gemm_bf16_leaf_schedule_key("sm_90a", ptxas_path=str(fake_ptxas_a))
    assert tc_env_a == tc_a and k_env_a == k_asm_a and k_explicit_broken == k_asm_a
    assert len({k_default, k_asm_a, k_asm_b}) == 3

    # Truly compiler-free runtime-only hosts (zero assembler metadata): cuda13 -> cu13 pinned producer,
    # cuda12 -> cu12 pinned producer, DEW_RIME_TOOLCHAIN -> explicit producer without ptxas on disk.
    def _mock_dists(present: dict[str, str]):
        def _ver(name: str) -> str:
            if name in present:
                return present[name]
            raise importlib.metadata.PackageNotFoundError(name)

        return _ver

    with monkeypatch.context() as patched:
        patched.delenv("DEW_PTXAS", raising=False)
        patched.delenv("DEW_RIME_TOOLCHAIN", raising=False)
        patched.setattr(importlib.metadata, "version", _mock_dists({"jax-cuda13-pjrt": "0.12.2.post23"}))
        tc_rt13 = _rime.resolve_cuda_toolchain(require_compiler=False)
        patched.setattr(importlib.metadata, "version", _mock_dists({"jax-cuda12-pjrt": "0.12.2.post23"}))
        tc_rt12 = _rime.resolve_cuda_toolchain(require_compiler=False)
        patched.setenv("DEW_RIME_TOOLCHAIN", tc_a.identity)
        tc_decl = _rime.resolve_cuda_toolchain(require_compiler=False)
    assert tc_rt13.identity == "dist:nvidia-cuda-nvcc==13.4.92"
    assert tc_rt12.identity == "dist:nvidia-cuda-nvcc-cu12==12.9.86"
    assert tc_decl.identity == tc_a.identity and tc_decl.ptxas is None
    assert _rime.gemm_bf16_leaf_schedule_key(
        "sm_90a", toolchain_identity=tc_rt12.identity
    ) != _rime.gemm_bf16_leaf_schedule_key("sm_90a", toolchain_identity=tc_rt13.identity)


def _restore_persistent_cache(prev_loc: tuple[str, str | None] | None) -> None:
    if prev_loc is None:
        _rime.set_persistent_cache_dir(None)
    else:
        _rime.set_persistent_cache_dir(prev_loc[0], prev_loc[1])


def _assert_cache_boundary_and_symbol_refusal(tmp_path: Path, img_a: _rime.CompiledKernelImage) -> None:
    not_a_dir = tmp_path / "occupied_file_not_dir"
    not_a_dir.write_bytes(b"occupied")
    prev_loc = _rime.persistent_cache_location()
    try:
        _rime.set_persistent_cache_dir(str(not_a_dir))
        with pytest.raises(ValueError):
            _rime.install_verified_image(
                img_a.cubin,
                img_a.recipe_key,
                "sm_90a",
                _rime.GEMM_BF16_LEAF_SYMBOL,
                _rime.GEMM_LEAF_SMEM_BYTES,
                img_a.kernels[0].registers,
                img_a.kernels[0].frame_bytes,
            )

        linked_outside = tmp_path / "linked_outside_imgs"
        linked_outside.mkdir()
        cache_base = tmp_path / "cache_boundary_base"
        cache_base.mkdir()
        linked_subdir = cache_base / "rime_images"
        linked_subdir.symlink_to(linked_outside)
        _rime.set_persistent_cache_dir(str(linked_subdir))
        assert _rime.persistent_cache_location() == (str(linked_subdir), None)
        prev_jax_cache = jax.config.jax_compilation_cache_dir
        try:
            jax.config.update("jax_compilation_cache_dir", str(cache_base))
            _rime.sync_persistent_cache_dir()
            assert _rime.persistent_cache_location() == (str(cache_base), "rime_images")
            with pytest.raises(ValueError):
                _rime.install_verified_image(
                    img_a.cubin,
                    img_a.recipe_key,
                    "sm_90a",
                    _rime.GEMM_BF16_LEAF_SYMBOL,
                    _rime.GEMM_LEAF_SMEM_BYTES,
                    img_a.kernels[0].registers,
                    img_a.kernels[0].frame_bytes,
                )
        finally:
            jax.config.update("jax_compilation_cache_dir", prev_jax_cache)
    finally:
        _restore_persistent_cache(prev_loc)

    # Real CUBIN claiming a wrong/legacy entry symbol is rejected at install time.
    with pytest.raises(ValueError):
        _rime.install_verified_image(
            img_a.cubin,
            img_a.recipe_key,
            "sm_90a",
            "rime_gemm_bf16_leaf",
            _rime.GEMM_LEAF_SMEM_BYTES,
            img_a.kernels[0].registers,
            img_a.kernels[0].frame_bytes,
        )

def _assert_shared_cubin_multi_record_cache(
    linked_cubin: bytes, tmp_path: Path
) -> tuple[str, str, bytes]:
    """Two exported kernels and two recipes sharing ONE CUBIN deduplicate `.rimecubin` on disk
    and in `KernelBundle` while preserving every schedule's exact symbol and recipe on cold reopen."""
    shared_cache = tmp_path / "shared_cubin_cache"
    prev_loc = _rime.persistent_cache_location()
    try:
        _rime.set_persistent_cache_dir(str(shared_cache), "rime_images")
        recipe_a1, recipe_b, recipe_a2 = "22" * 32, "44" * 32, "55" * 32
        sched_a1, sched_b, sched_a2 = "a1" * 32, "b1" * 32, "a2" * 32
        id_a1 = _rime.install_verified_image(
            linked_cubin, recipe_a1, "sm_90a", "rime_entry_kernel_", 0, 16, 0
        )
        id_b = _rime.install_verified_image(
            linked_cubin, recipe_b, "sm_90a", "rime_second_kernel_", 0, 16, 0
        )
        id_a2 = _rime.install_verified_image(
            linked_cubin, recipe_a2, "sm_90a", "rime_entry_kernel_", 0, 16, 0
        )
        assert len({id_a1, id_b, id_a2}) == 3
        _rime.install_schedule_ref(sched_a1, id_a1)
        _rime.install_schedule_ref(sched_b, id_b)
        _rime.install_schedule_ref(sched_a2, id_a2)

        img_dir = shared_cache / "rime_images"
        assert len(list(img_dir.glob("*.rimecubin"))) == 1
        assert len(list(img_dir.glob("*.rimekb"))) == 3
        assert len(list(img_dir.glob("*.rimeref"))) == 3

        shared_bundle = _rime.export_kernel_bundle([id_a1, id_b, id_a2])
        assert len(shared_bundle) < len(linked_cubin) * 2
        _rime.clear_image_registry()
        refs = _rime.install_bundle_refs(shared_bundle)
        assert {(r.image_digest, r.entry_symbol, r.recipe_key) for r in refs} == {
            (id_a1, "rime_entry_kernel_", recipe_a1),
            (id_b, "rime_second_kernel_", recipe_b),
            (id_a2, "rime_entry_kernel_", recipe_a2),
        }

        _rime.clear_image_registry()
        cold_a1 = _rime.lookup_schedule_ref_verified(sched_a1)
        cold_b = _rime.lookup_schedule_ref_verified(sched_b)
        cold_a2 = _rime.lookup_schedule_ref_verified(sched_a2)
        assert cold_a1 is not None and cold_b is not None and cold_a2 is not None
        assert (cold_a1["entry_symbol"], cold_a1["recipe_key"]) == ("rime_entry_kernel_", recipe_a1)
        assert (cold_b["entry_symbol"], cold_b["recipe_key"]) == ("rime_second_kernel_", recipe_b)
        assert (cold_a2["entry_symbol"], cold_a2["recipe_key"]) == ("rime_entry_kernel_", recipe_a2)
        assert cold_a1["cubin_digest"] == cold_b["cubin_digest"] == cold_a2["cubin_digest"]

        linked_bundle = _rime.export_kernel_bundle([id_a1])
        assert _rime.install_kernel_bundle(linked_bundle) == 1
        return recipe_a1, id_a1, linked_bundle
    finally:
        _restore_persistent_cache(prev_loc)


def _assert_multi_function_cubin_entry_verification(tmp_path: Path) -> None:
    """Real ptxas multi-function CUBINs (both whole-program ET_EXEC and separate-compilation
    `.text.<callee>` layouts): accept exported kernel entries (`STO_CUDA_ENTRY`), deduplicate shared
    CUBINs across distinct launch records, and reject device-only callees and unlinked ET_REL."""
    ptxas_path, _ = _rime.resolve_cuda_tools()
    multi_ptx = """.version 8.0
.target sm_90a
.address_size 64
.visible .func (.param .u32 ret_val) rime_device_callee (.param .u32 x) {
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .param .u32 p_sub;
    .param .u32 p_res;
    ld.param.u32 %r0, [x];
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra L_base;
    sub.u32 %r1, %r0, 1;
    st.param.u32 [p_sub], %r1;
    call.uni (p_res), rime_device_callee, (p_sub);
    ld.param.u32 %r2, [p_res];
    add.u32 %r3, %r2, 1;
    st.param.u32 [ret_val], %r3;
    ret;
L_base:
    st.param.u32 [ret_val], 0;
    ret;
}
.visible .entry rime_entry_kernel_ (.param .u64 out_ptr, .param .u32 n_in) {
    .reg .u64 %rd0;
    .reg .u32 %r<2>;
    .param .u32 p_in;
    .param .u32 p_out;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r1, [n_in];
    st.param.u32 [p_in], %r1;
    call.uni (p_out), rime_device_callee, (p_in);
    ld.param.u32 %r0, [p_out];
    st.global.u32 [%rd0], %r0;
    ret;
}
.visible .entry rime_second_kernel_ (.param .u64 out_ptr, .param .u32 n_in) {
    .reg .u64 %rd0;
    .reg .u32 %r0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [n_in];
    add.u32 %r0, %r0, 7;
    st.global.u32 [%rd0], %r0;
    ret;
}
"""
    linked_cubin = _rime.assemble_and_inspect(
        multi_ptx, "sm_90a", str(ptxas_path), str(tmp_path), []
    )["cubin"]
    linked_callee = "$rime_entry_kernel_$rime_device_callee"
    linked_by_name = {k["name"]: k for k in _rime.inspect_cubin_bytes(linked_cubin)["kernels"]}
    assert linked_by_name["rime_entry_kernel_"]["is_kernel_entry"] is True
    assert linked_by_name["rime_second_kernel_"]["is_kernel_entry"] is True
    assert linked_by_name[linked_callee]["is_kernel_entry"] is False

    recipe_a1, id_a1, linked_bundle = _assert_shared_cubin_multi_record_cache(linked_cubin, tmp_path)

    with pytest.raises(ValueError):
        _rime.install_verified_image(
            linked_cubin, recipe_a1, "sm_90a", linked_callee, 0, 16, 0
        )
    old_field = len("rime_entry_kernel_").to_bytes(8, "little") + b"rime_entry_kernel_"
    new_field = len(linked_callee).to_bytes(8, "little") + linked_callee.encode("ascii")
    assert old_field in linked_bundle
    with pytest.raises(ValueError):
        _rime.install_kernel_bundle(linked_bundle.replace(old_field, new_field, 1))
    # Recompute the launch-record digest for the device-only callee so framing and digests pass
    # and restore must reject specifically for missing STO_CUDA_ENTRY.
    old_id_bytes = bytes.fromhex(id_a1)
    rec_off = linked_bundle.index(old_id_bytes)
    new_meta = linked_bundle[rec_off + 32 :].replace(old_field, new_field, 1)
    callee_id_bytes = bytes.fromhex(_rime.blake3_domain_bytes("dew.rime.launch_record.v1", new_meta))
    callee_bundle = linked_bundle[:rec_off] + callee_id_bytes + new_meta
    with pytest.raises(ValueError):
        _rime.install_kernel_bundle(callee_bundle)
    with pytest.raises(ValueError):
        _rime.install_bundle_refs(callee_bundle)

    reloc_cubin = _rime.assemble_and_inspect(
        multi_ptx, "sm_90a", str(ptxas_path), str(tmp_path), ["--compile-only"]
    )["cubin"]
    reloc_by_name = {k["name"]: k for k in _rime.inspect_cubin_bytes(reloc_cubin)["kernels"]}
    assert reloc_by_name["rime_entry_kernel_"]["is_kernel_entry"] is True
    assert reloc_by_name["rime_device_callee"]["is_kernel_entry"] is False
    for sym in ("rime_entry_kernel_", "rime_device_callee"):
        with pytest.raises(ValueError):
            _rime.install_verified_image(reloc_cubin, "33" * 32, "sm_90a", sym, 0, 16, 0)

    # Truncated v3 bundles claiming impossible cubin/entry counts fail before allocating memory.
    for bad_wire in (
        b"RIMEKB01" + (3).to_bytes(4, "little") + (0xFFFFFFFF).to_bytes(4, "little"),
        b"RIMEKB01" + (3).to_bytes(4, "little") + (0).to_bytes(4, "little") + (0xFFFFFFFF).to_bytes(4, "little"),
    ):
        with pytest.raises(ValueError):
            _rime.install_kernel_bundle(bad_wire)
        with pytest.raises(ValueError):
            _rime.inspect_kernel_bundle(bad_wire)
        with pytest.raises(ValueError):
            _rime.inspect_kernel_bundle_entries(bad_wire)


def _assert_bundle_and_legacy_abi_refusal(
    exec_pkg: ahead.Executable, img_a: _rime.CompiledKernelImage
) -> None:
    assert exec_pkg.kernel_bundle is not None
    tampered = bytearray(exec_pkg.kernel_bundle)
    tampered[-1] ^= 0x01
    with pytest.raises(ValueError):
        _rime.install_kernel_bundle(bytes(tampered))

    # Legacy v1 & v2 bundles must be rejected on both install_bundle_refs and restore,
    # and a legacy-symbol KernelImageRef must be rejected on explicit gemm_bf16_leaf(compiled_image=...).
    v1_bundle = bytearray(exec_pkg.kernel_bundle)
    v1_bundle[8:12] = (1).to_bytes(4, "little")
    v2_bundle = bytearray(exec_pkg.kernel_bundle)
    v2_bundle[8:12] = (2).to_bytes(4, "little")
    for legacy_raw in (bytes(v1_bundle), bytes(v2_bundle)):
        with pytest.raises(ValueError):
            _rime.install_bundle_refs(legacy_raw)
    v1_pkg = dataclasses.replace(exec_pkg, kernel_bundle=bytes(v1_bundle))
    legacy_ref = dataclasses.replace(img_a.ref, entry_symbol="rime_gemm_bf16_leaf")
    with pytest.raises(ValueError):
        _rime.gemm_bf16_leaf(
            jnp.zeros((_M, _K), dtype=jnp.bfloat16),
            jnp.zeros((_K, _N), dtype=jnp.bfloat16),
            target_sm="sm_90a",
            platform="cpu",
            compiled_image=legacy_ref,
        )

    tampered_pkg = dataclasses.replace(exec_pkg, kernel_bundle=bytes(tampered))
    missing_pkg = dataclasses.replace(exec_pkg, kernel_bundle=None)
    prev_cache_loc = _rime.persistent_cache_location()
    try:
        _rime.set_persistent_cache_dir(None)
        for bad_pkg, err_types in (
            (v1_pkg, ValueError),
            (tampered_pkg, ValueError),
            (missing_pkg, (ValueError, RuntimeError)),
        ):
            _rime.clear_image_registry()
            _rime.reset_ffi_probe()
            with pytest.raises(err_types):
                bad_pkg.loaded(jax.devices("cpu")[:1])
            assert _rime.ffi_probe_snapshot()["execute_calls"] == 0
    finally:
        _restore_persistent_cache(prev_cache_loc)


def test_abi_proof_bundle_tampering_and_idempotent_install(tmp_path) -> None:
    ptxas_path, _ = _rime.resolve_cuda_tools()
    img_a = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    img_b = _rime.compile_gemm_bf16_leaf(
        "sm_100a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    assert img_a.image_digest != img_b.image_digest
    _assert_cache_boundary_and_symbol_refusal(tmp_path, img_a)
    _assert_multi_function_cubin_entry_verification(tmp_path)

    valid_desc_hex = _rime.encode_launch_descriptor(
        img_a.image_digest,
        img_a.recipe_key,
        "sm_90a",
        _rime.GEMM_BF16_LEAF_SYMBOL,
        (1, 1, 1),
        (16, 16, 1),
        (0, 0, 0),
        _rime.GEMM_LEAF_SMEM_BYTES,
        0,
        2,
        1,
    )
    corrupt_desc = bytearray(bytes.fromhex(valid_desc_hex))
    corrupt_desc[-1] ^= 0x01
    with pytest.raises(ValueError):
        _rime.decode_launch_descriptor(bytes(corrupt_desc))

    # 2D BF16 GEMM leaf must reject grid.z > 1 before launch (avoids duplicate-tile races).
    with pytest.raises(ValueError):
        _rime.encode_launch_descriptor(
            img_a.image_digest,
            img_a.recipe_key,
            "sm_90a",
            _rime.GEMM_BF16_LEAF_SYMBOL,
            (1, 1, 2),
            (16, 16, 1),
            (0, 0, 0),
            _rime.GEMM_LEAF_SMEM_BYTES,
            0,
            2,
            1,
        )

    # PTX ISA §4.4 permits leading `%` and places no upper limit on entry symbol length.
    for ptx_sym in ("%entry", f"rime_{'k' * 1500}"):
        sym_hex = _rime.encode_launch_descriptor(
            img_a.image_digest,
            img_a.recipe_key,
            "sm_90a",
            ptx_sym,
            (1, 1, 1),
            (16, 16, 1),
            (0, 0, 0),
            _rime.GEMM_LEAF_SMEM_BYTES,
            0,
            2,
            1,
        )
        decoded_sym = _rime.decode_launch_descriptor(bytes.fromhex(sym_hex))
        assert decoded_sym["entry_symbol"] == ptx_sym

    @jax.jit
    def single_site_gemm(a: jax.Array, b: jax.Array) -> jax.Array:
        return _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=img_a)

    with uncached():
        compiled = single_site_gemm.lower(
            jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16),
            jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16),
        ).compile()
    exec_pkg = ahead.Executable.of(compiled)
    _assert_bundle_and_legacy_abi_refusal(exec_pkg, img_a)

    _rime.clear_image_registry()
    exec_pkg.loaded(jax.devices("cpu")[:1])
    assert _rime.has_verified_image(img_a.image_digest)
    assert not _rime.has_verified_image(img_b.image_digest)
    rng = np.random.default_rng(13)
    a_b = jnp.asarray(rng.standard_normal((_M, _K)), dtype=jnp.bfloat16)
    b_b = jnp.asarray(rng.standard_normal((_K, _N)), dtype=jnp.bfloat16)
    out_b = jax.jit(
        lambda x, y: _rime.gemm_bf16_leaf(x, y, target_sm="sm_100a", platform="cpu", compiled_image=img_b)
    )(a_b, b_b)
    assert out_b.shape == (_M, _N)
    assert _rime.has_verified_image(img_b.image_digest)
    assert _rime.image_registry_count() == 2


def test_abi_proof_donate_transpose_repeated_and_fresh_rank_ahead(tmp_path) -> None:
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    n_sites = 8
    donated_chain = make_repeated_gemm_chain(
        n_sites, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img
    )

    with uncached():
        compiled = donated_chain.lower(
            jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16),
            jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16),
        ).compile()
    wire = ahead.filed(ahead.Executable.of(compiled))
    reloaded_pkg: ahead.Executable = pickle.loads(wire)
    _rime.clear_image_registry()
    assert _rime.image_registry_count() == 0
    _rime.reset_ffi_probe()

    fresh_compiled = reloaded_pkg.loaded(jax.devices("cpu")[:1])
    assert _rime.image_registry_count() == 1

    rng = np.random.default_rng(7)
    a_np = jnp.asarray(
        rng.standard_normal((_M, _K), dtype=np.float32) + np.linspace(-0.5, 0.5, _M * _K).reshape(_M, _K),
        dtype=jnp.bfloat16,
    )
    b_np = jnp.asarray(
        rng.standard_normal((_K, _N), dtype=np.float32) + np.linspace(0.25, -0.75, _K * _N).reshape(_K, _N),
        dtype=jnp.bfloat16,
    )
    out1 = fresh_compiled(a_np, b_np)
    out2 = fresh_compiled(a_np, b_np)
    snap = _rime.ffi_probe_snapshot()
    print(f"[RECEIPT] cpu_abi_probe={snap}")
    assert out1.shape == (_M, _N)
    assert snap["donated_alias_verified_calls"] >= 2 * (n_sites - 1)
    assert np.array_equal(np.asarray(out1), np.asarray(out2))

    assert_gemm_leaf_check1(
        _M,
        _K,
        _N,
        target_sm="sm_90a",
        platform="cpu",
        compiled_image=compiled_img,
        label_prefix="rime_slice1_gemm",
    )


def test_compiler_free_persistent_cache_hit_and_tamper(tmp_path) -> None:
    """Proves ordinary-jit XLA persistent-cache HIT on a truly compiler-free consumer (assembler
    dist metadata AND package specs absent, `compiled.as_text()` absent) plus pre-launch refusal
    on tampered or missing cached blobs/refs."""
    a_file, b_file, _, _ = save_ab_inputs(tmp_path, _M, _K, _N, seed=41)
    pcache = tmp_path / "xla_pcache"
    prod_out = tmp_path / "prod_out.npy"
    hit_out = tmp_path / "hit_out.npy"
    prod_res = fresh(
        _PERSISTENT_CACHE_PRODUCER,
        "sm_90a",
        str(prod_out),
        str(a_file),
        str(b_file),
        str(tmp_path),
        platforms="cpu",
        cache_dir=pcache,
    )
    hit_res = fresh(
        _PERSISTENT_CACHE_HIT_CONSUMER,
        "sm_90a",
        str(a_file),
        str(b_file),
        str(hit_out),
        platforms="cpu",
        cache_dir=pcache,
    )
    print(f"[RECEIPT] persistent_cache_hit={hit_res}")
    assert hit_res["cache_hits"] >= 1, f"expected confirmed JAX persistent-cache HIT, got {hit_res}"
    assert hit_res["digest"] == prod_res["digest"] and hit_res["registry"] == 1
    assert hit_res["shape"] == [_M, _N]
    assert np.array_equal(np.load(hit_out), np.load(prod_out))

    cached_img_file = pcache / "rime_images" / f"{prod_res['digest']}.rimekb"
    sched_ref_file = pcache / "rime_images" / f"{prod_res['schedule_key']}.rimeref"
    cubin_files = list((pcache / "rime_images").glob("*.rimecubin"))
    assert len(cubin_files) == 1 and cached_img_file.is_file() and sched_ref_file.is_file()
    cached_cubin_file = cubin_files[0]
    orig_cubin_bytes = cached_cubin_file.read_bytes()
    tampered_cubin = bytearray(orig_cubin_bytes)
    tampered_cubin[-1] ^= 0x01
    cached_cubin_file.write_bytes(bytes(tampered_cubin))
    tamper_cubin_res = fresh(
        _PERSISTENT_CACHE_FAIL_CONSUMER,
        "sm_90a",
        str(a_file),
        str(b_file),
        platforms="cpu",
        cache_dir=pcache,
    )
    assert tamper_cubin_res["failed"] is True and tamper_cubin_res["execute_calls"] == 0
    assert tamper_cubin_res["compile_attempts"] == 0
    cached_cubin_file.write_bytes(orig_cubin_bytes)
    orig_cached_bytes = cached_img_file.read_bytes()
    tampered_cached = bytearray(orig_cached_bytes)
    tampered_cached[-1] ^= 0x01
    cached_img_file.write_bytes(bytes(tampered_cached))
    tamper_res = fresh(
        _PERSISTENT_CACHE_FAIL_CONSUMER,
        "sm_90a",
        str(a_file),
        str(b_file),
        platforms="cpu",
        cache_dir=pcache,
    )
    assert tamper_res["failed"] is True and tamper_res["execute_calls"] == 0, tamper_res
    assert tamper_res["compile_attempts"] == 0, tamper_res
    cached_img_file.unlink()
    missing_res = fresh(
        _PERSISTENT_CACHE_FAIL_CONSUMER,
        "sm_90a",
        str(a_file),
        str(b_file),
        platforms="cpu",
        cache_dir=pcache,
    )
    assert missing_res["failed"] is True and missing_res["execute_calls"] == 0, missing_res
    assert missing_res["compile_attempts"] == 0, missing_res
    cached_img_file.write_bytes(orig_cached_bytes)
    bad_ref = bytearray(sched_ref_file.read_bytes())
    bad_ref[-1] ^= 0x01
    sched_ref_file.write_bytes(bytes(bad_ref))
    tamper_ref_res = fresh(
        _PERSISTENT_CACHE_FAIL_CONSUMER,
        "sm_90a",
        str(a_file),
        str(b_file),
        platforms="cpu",
        cache_dir=pcache,
    )
    assert tamper_ref_res["failed"] is True and tamper_ref_res["execute_calls"] == 0, tamper_ref_res
    assert tamper_ref_res["compile_attempts"] == 0, tamper_ref_res


def test_persistent_cache_dir_switch_write_through(tmp_path) -> None:
    """Switching `jax_compilation_cache_dir` A -> B within one process writes through the reused
    image + schedule ref into B so a truly compiler-free fresh consumer pointed ONLY at B hits."""
    a_file, b_file, _, _ = save_ab_inputs(tmp_path, _M, _K, _N, seed=42)
    switch_a = tmp_path / "xla_switch_a"
    switch_b = tmp_path / "xla_switch_b"
    switch_out_a = tmp_path / "switch_a_out.npy"
    switch_out_b = tmp_path / "switch_b_out.npy"
    switch_producer = """
import json, sys
import jax, jax.numpy as jnp, numpy as np
from jax.experimental.compilation_cache import compilation_cache
from dew import _rime

jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
dir_a, dir_b, target_sm, a_npy, b_npy, out_a, scratch = sys.argv[1:8]

@jax.jit
def fn(a, b):
    return _rime.gemm_bf16_leaf(a, b, target_sm=target_sm, platform="cpu", scratch_dir=scratch)

a = jax.block_until_ready(jnp.asarray(np.load(a_npy), dtype=jnp.bfloat16))
b = jax.block_until_ready(jnp.asarray(np.load(b_npy), dtype=jnp.bfloat16))
jax.config.update("jax_compilation_cache_dir", dir_a)
compilation_cache.reset_cache()
res_a = np.asarray(fn.lower(a, b).compile()(a, b).block_until_ready(), dtype=np.float32)
np.save(out_a, res_a)
jax.config.update("jax_compilation_cache_dir", dir_b)
compilation_cache.reset_cache()
jax.clear_caches()
_ = fn.lower(a, b).compile()(a, b).block_until_ready()
entry = _rime.lookup_schedule_ref_verified(_rime.gemm_bf16_leaf_schedule_key(target_sm))
assert entry is not None
print(json.dumps({"ok": True, "digest": entry["image_digest"]}))
"""
    sw_prod = fresh(
        switch_producer,
        str(switch_a),
        str(switch_b),
        "sm_90a",
        str(a_file),
        str(b_file),
        str(switch_out_a),
        str(tmp_path),
        platforms="cpu",
        cache_dir=switch_a,
    )
    assert sw_prod["ok"] is True
    hit_b = fresh(
        _PERSISTENT_CACHE_HIT_CONSUMER,
        "sm_90a",
        str(a_file),
        str(b_file),
        str(switch_out_b),
        platforms="cpu",
        cache_dir=switch_b,
    )
    assert hit_b["cache_hits"] >= 1 and hit_b["digest"] == sw_prod["digest"], hit_b
    assert np.array_equal(np.load(switch_out_b), np.load(switch_out_a))


def test_compiler_free_raw_jax_export(tmp_path) -> None:
    """Proves explicit sidecar raw `jax.export.export(...).serialize()` + atomic `KernelBundle`
    reload in a compiler-free fresh process."""
    a_file, b_file, a_np, b_np = save_ab_inputs(tmp_path, _M, _K, _N, seed=43)

    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    def _export_fn(a: jax.Array, b: jax.Array) -> jax.Array:
        return _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img)

    expected = np.asarray(
        jax.jit(_export_fn)(jnp.asarray(a_np, dtype=jnp.bfloat16), jnp.asarray(b_np, dtype=jnp.bfloat16)),
        dtype=np.float32,
    )
    exported = jax.export.export(
        jax.jit(_export_fn),
        disabled_checks=(jax.export.DisabledSafetyCheck.custom_call(_rime.CPU_ABI_TARGET_NAME),),
    )(
        jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16),
        jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16),
    )
    exported_bytes = exported.serialize()
    export_bundle = _rime.bundle_for_exported(exported_bytes)
    assert export_bundle is not None
    _, export_digests = _rime.inspect_kernel_bundle(export_bundle)
    assert export_digests == [compiled_img.image_digest]

    raw_res, exp_out_file = run_raw_export_sidecar_roundtrip(
        tmp_path,
        prefix="raw",
        fresh_runner=fresh,
        consumer_script=_RAW_EXPORT_CONSUMER,
        exported_bytes=exported_bytes,
        export_bundle=export_bundle,
        a_file=a_file,
        b_file=b_file,
        platforms="cpu",
    )
    print(f"[RECEIPT] raw_jax_export={raw_res}")
    assert raw_res["shape"] == [_M, _N] and raw_res["registry"] == 1
    assert np.array_equal(np.load(exp_out_file), expected)


def test_cold_deviceless_cuda_aot_lowering(tmp_path) -> None:
    """Proves cold deviceless CUDA AOT lowering for sm_90a (tiny HLO, zero CUBIN/paths,
    multiplicity == 1)."""
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    from dew.nn.kernels.generation import compile_only_gpus

    deviceless_gpus = compile_only_gpus("sm90", 1)
    gpu_mesh = Mesh(np.array(deviceless_gpus), ("x",))
    gpu_sharding = NamedSharding(gpu_mesh, P())
    a_spec = jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16, sharding=gpu_sharding)
    b_spec = jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16, sharding=gpu_sharding)

    @jax.jit
    def cuda_multi_site(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cuda", compiled_image=compiled_img)
        for _ in range(15):
            acc = _rime.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm="sm_90a", platform="cuda", compiled_image=compiled_img
            )
        return acc

    lowered_cuda = cuda_multi_site.lower(a_spec, b_spec)
    stats = _rime.lowered_artifact_stats(lowered_cuda, forbidden=(str(tmp_path), str(ptxas_path)))
    assert stats.references_cuda_target
    assert not stats.contains_forbidden_substrings
    assert stats.image_digests == (compiled_img.image_digest,)
    assert stats.ir_bytes < 16 * len(compiled_img.cubin) // 4
    print(
        f"[RECEIPT] cuda_deviceless_16site ir_bytes={stats.ir_bytes} "
        f"cubin_bytes={len(compiled_img.cubin)} unique_digests={len(stats.image_digests)}"
    )


def test_concurrent_two_rank_distributed_replay(tmp_path) -> None:
    """Proves real concurrent two-rank distributed replay (two OS processes joined via
    `jax.distributed.initialize` executing partitioned input + Rime FFI GEMM + `lax.psum`
    collective from one atomic `ahead.Executable` bundle with empty caches and no compiler)."""
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    # Compile a 2-rank row-parallel GEMM (K partitioned across ranks + lax.psum collective) inside a
    # real 2-process jax.distributed producer gang, saving one atomic ahead.Executable bundle on rank 0.
    bundle_file = tmp_path / "dist_two_rank.dew-aot"
    prod_coordinator = f"127.0.0.1:{coordinator_port()}"
    with ProcessGroup() as prod_pool:
        for rank in range(2):
            env = fresh_environment(
                cache_dir=tmp_path / f"xla_dist_prod_r{rank}",
                flags="--xla_force_host_platform_device_count=1",
                platforms="cpu",
            )
            cmd = [
                sys.executable,
                "-c",
                _CONCURRENT_TWO_RANK_PRODUCER,
                str(rank),
                prod_coordinator,
                str(bundle_file),
                str(tmp_path / f"prod_scratch_r{rank}"),
                str(_M),
                str(_K),
                str(_N),
            ]
            prod_pool.running.append(owned(cmd, env))
        prod_logs = [output(proc, timeout=180) for proc in prod_pool.running]
        for rank, proc in enumerate(prod_pool.running):
            assert proc.returncode == 0, (
                f"producer rank {rank} failed ({proc.returncode}):\n{prod_logs[rank]}"
            )
    assert bundle_file.exists() and bundle_file.stat().st_size > 0

    rng = np.random.default_rng(19)
    a_np = rng.standard_normal((_M, _K), dtype=np.float32) + np.linspace(-0.5, 0.5, _M * _K).reshape(_M, _K)
    b_np = rng.standard_normal((_K, _N), dtype=np.float32) + np.linspace(0.3, -0.4, _K * _N).reshape(_K, _N)
    a_file = tmp_path / "a.npy"
    b_file = tmp_path / "b.npy"
    np.save(a_file, a_np)
    np.save(b_file, b_np)

    # Bit-exact single-process sum of the two Rime half-GEMMs (zero tolerant float comparisons).
    a_bf16 = jnp.asarray(a_np, dtype=jnp.bfloat16)
    b_bf16 = jnp.asarray(b_np, dtype=jnp.bfloat16)
    half_gemm = jax.jit(
        lambda x, y: _rime.gemm_bf16_leaf(
            x, y, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img
        )
    )
    p0 = half_gemm(a_bf16[:, : _K // 2], b_bf16[: _K // 2, :])
    p1 = half_gemm(a_bf16[:, _K // 2 :], b_bf16[_K // 2 :, :])
    expected_exact = np.asarray((p0 + p1), dtype=np.float32)

    coordinator = f"127.0.0.1:{coordinator_port()}"
    out_files = [tmp_path / f"rank{r}_out.npy" for r in range(2)]
    rep_files = [tmp_path / f"rank{r}_report.json" for r in range(2)]
    with ProcessGroup() as pool:
        for rank in range(2):
            env = fresh_environment(
                cache_dir=tmp_path / f"xla_dist_r{rank}",
                flags="--xla_force_host_platform_device_count=1",
                platforms="cpu",
            )
            cmd = [
                sys.executable,
                "-c",
                _CONCURRENT_TWO_RANK_WORKER,
                str(rank),
                coordinator,
                str(bundle_file),
                str(a_file),
                str(b_file),
                str(out_files[rank]),
                str(rep_files[rank]),
            ]
            pool.running.append(owned(cmd, env))
        logs = [output(proc, timeout=180) for proc in pool.running]
        for rank, proc in enumerate(pool.running):
            assert proc.returncode == 0, f"rank {rank} failed ({proc.returncode}):\n{logs[rank]}"

    reports = [json.loads(rf.read_text()) for rf in rep_files]
    print(f"[RECEIPT] concurrent_two_rank={reports}")
    assert [r["rank"] for r in reports] == [0, 1]
    assert all(
        r["process_count"] == 2 and r["global_devices"] == 2 and r["shape"] == [_M, _N] for r in reports
    )
    out_r0 = np.load(out_files[0])
    out_r1 = np.load(out_files[1])
    assert np.array_equal(out_r0, out_r1)
    assert np.array_equal(out_r0, expected_exact)
