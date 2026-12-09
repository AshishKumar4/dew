"""Dew's kept Mosaic GPU lowerings (`report.MosaicLowerings`): a lowering is served by the full identity of
its kernel, never by a name a trace state or a digest's 40 bits leave shared, and the installation its key
holds is the installed bytes (`dew._builds.installation`)."""

import base64
import dataclasses
import hashlib
import json
import os
import time
import types

import jax
import jax.numpy as jnp
from process_support import fresh

from dew import _builds
from dew.nn import attention
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.attention_mosaic import MosaicForward, Tiles


def _named(name: str) -> str:
    """`name` as a launch of an attention forward names its kernel (`report.named`)."""
    op = MosaicForward()
    q = jax.ShapeDtypeStruct((1, 16, 1, 16), jnp.bfloat16)
    starts = jax.ShapeDtypeStruct((1, 16), jnp.int32)
    bound = op.bind(q, q, q, starts, starts, None, None, (), (), None, residuals=attention.Kept.NONE,
                    interpret=True)
    with report.launching(op, bound, Tiles(16, 16, 2, 1, family="wgmma")):
        return report.named(name)


@dataclasses.dataclass(frozen=True)
class _Read:
    """What a lowering reads of the process, as JAX's lowering provider states it (`Request.inputs`)."""
    arch: tuple[int, int] = (9, 0)
    max_smem_bytes: int = 232448


def _request(name: str, rows: int = 128) -> types.SimpleNamespace:
    """A lowering of the kernel `name` as JAX's lowering provider asks for it (`Request`)."""
    return types.SimpleNamespace(name=name, in_shapes=(jax.core.ShapedArray((rows,), jnp.float32),),
                                 out_shapes=(jax.core.ShapedArray((rows,), jnp.float32),), params=None,
                                 gpu_mesh=None, jax_mesh=None, inputs=_Read())


def test_a_name_traced_from_other_trace_state_keys_no_lowering():
    """A kernel's name holds its launch's identity and config, not the state its trace read: the launch
    traced again under another matmul precision names its kernel alike. The name then stands for two bodies,
    so neither's lowering is served or kept (`report.kernel_identity` None), where its 40-bit name alone
    would serve the first one's lowering for the second."""
    name = _named("precision-witness")
    assert report.kernel_identity(name) is not None
    assert report.lowering_key(_request(name)) is not None
    with jax.default_matmul_precision("highest"):
        assert _named("precision-witness") == name
    assert report.kernel_identity(name) is None
    assert report.lowering_key(_request(name)) is None


def test_a_kernel_no_launch_named_is_neither_served_nor_kept(tmp_path):
    kept = report.MosaicLowerings(str(tmp_path))
    kept.store(_request("plain"), b"artifact")
    assert kept.lookup(_request("plain")) is None
    assert not any(tmp_path.iterdir())


def test_an_entry_of_other_bytes_reads_as_none_and_is_replaced_never_removed(tmp_path):
    """A kept entry whose bytes are no artifact it states (torn, or another version's) reads as none and
    stays where it is, so a reader holding stale bytes never removes the entry another process published
    over them; the lowering made then is published over it. A lowering given other types is another's."""
    request = _request(_named("kept-witness"))
    key = report.lowering_key(request)
    entry = tmp_path / key[:2] / key
    entry.parent.mkdir()
    entry.write_bytes(b"torn")
    kept = report.MosaicLowerings(str(tmp_path))
    assert kept.lookup(request) is None
    assert entry.read_bytes() == b"torn"
    kept.store(request, b"artifact")
    assert kept.lookup(request) == b"artifact"
    wider = _request(request.name, rows=256)
    assert report.lowering_key(wider) != key
    assert kept.lookup(wider) is None


def _manifest(*files) -> dict[str, str]:
    """`files` by path as an installed `RECORD` lists them: each by its bytes' unpadded URL-safe sha256."""
    return {str(file): base64.urlsafe_b64encode(hashlib.sha256(file.read_bytes()).digest()).rstrip(b"=")
            .decode() for file in files}


def test_an_installed_file_changed_in_place_is_read_again(tmp_path):
    """A file whose bytes were checked against its manifest is not read again while its state stands, but an
    edit of one size whose modification time is put back moves its change time, so it is read again and
    found to differ: the installation then has no identity."""
    source = tmp_path / "module.py"
    source.write_bytes(b"one")
    listed, remembered, settled = _manifest(source), str(tmp_path / "states"), time.time_ns() + 10**12
    assert _builds._verified(listed, remembered, settled)
    assert list(json.loads((tmp_path / "states").read_text())) == [str(source)]
    state = os.stat(source)
    source.write_bytes(b"two")
    os.utime(source, ns=(state.st_atime_ns, state.st_mtime_ns))
    assert not _builds._verified(listed, remembered, settled)


def test_a_file_changed_since_the_cutoff_is_checked_and_not_remembered(tmp_path):
    source = tmp_path / "module.py"
    source.write_bytes(b"one")
    assert _builds._verified(_manifest(source), str(tmp_path / "states"), 0)
    assert json.loads((tmp_path / "states").read_text()) == {}


LOWERED = """
import collections, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from dew import _cache
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.generation import compile_only_gpus

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/mosaic_gpu/lowerings/" in event else None)
_cache.keep_lowerings(sys.argv[1])
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(devices, PartitionSpec()))
with generation.chosen(grouped_matmul="mosaic"), generation.assumed("sm90"), \\
        jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for precision in sys.argv[2].split(","):
        served.append(collections.Counter())
        with jax.default_matmul_precision(None if precision == "default" else precision):
            jax.jit(lambda a, b, at=len(served): gemm.gemm(a, b, None, out_dtype=jnp.bfloat16) + at).trace(
                x, x).lower()
print(json.dumps([dict(counts) for counts in served]))
"""
"""Programs of one GEMM launch, each lowered in turn in a process keeping its lowerings in argv[1], under the
matmul precisions argv[2] names: each program's kept lowerings' hits, misses and unkeyed asks."""


def test_a_lowering_is_kept_for_its_kernels_identity_alone(tmp_path):
    """A process keeping its lowerings lowers a GEMM's kernels afresh and keeps them; a second program reads
    them back. A process tracing the launch under another matmul precision alone reads none of them, its
    kernels' names alike but their identities not. A process tracing it under both serves neither once the
    second has traced: one name then stands for two bodies."""
    kept = str(tmp_path / "kept")
    first = fresh(LOWERED, kept, "default,default", platforms="cpu")
    assert first[0].get("miss") and not first[0].get("hit"), first
    assert first[1].get("hit") and not first[1].get("miss"), first
    other = fresh(LOWERED, kept, "highest", platforms="cpu")
    assert other[0].get("miss") and not other[0].get("hit"), other
    both = fresh(LOWERED, str(tmp_path / "both"), "default,highest,default", platforms="cpu")
    assert both[0].get("miss") and not both[0].get("unkeyed"), both
    assert both[1].get("unkeyed") and not both[1].get("hit"), both
    assert both[2].get("unkeyed") and not both[2].get("hit"), both
