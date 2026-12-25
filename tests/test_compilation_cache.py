"""Native JAX cache reuse across fresh interpreters."""

import importlib.util

import pytest


def test_real_persistent_cache_events_distinguish_a_cold_compile_from_a_warm_load(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    program = """import sys
from pathlib import Path
import jax
from compile_accounting import CompileAccounting
from dew.telemetry.compiles import Costs, compilation_cache_counts, count_compilation_cache
observer = CompileAccounting(Path(sys.argv[1]))
count_compilation_cache()
from dew._cache import enable_compilation_cache, default_compilation_cache_dir
enable_compilation_cache(default_compilation_cache_dir())
assert jax.config.jax_compilation_cache_max_size == -1
from dew.nn.kernels.templates import compiling, refusals, report
# Compiled at once through the real compile pool, so misses overlap across its threads.
lowered = [jax.jit(lambda x, k=k: x * k + 7).lower(jax.ShapeDtypeStruct((), 'float32')) for k in range(1, 17)]
with Costs() as cost:
    compiled = compiling.compiled_at_once([(low, None, lambda low=low: low) for low in lowered])
if Path(sys.argv[1]).name == "warm":
    assert cost.hits >= len(compiled) and cost.totals['loaded_seconds'] > 0 and not cost.misses
else:
    assert cost.misses >= len(compiled) and not cost.hits
assert [float(program(2.0)) for program in compiled] == [2 * k + 7 for k in range(1, 17)]
# A program compiled, or loaded from the cache, holds no executable once let go: the accounting keeps none.
# Compiled with options of its own, which JAX keeps on no lowering, its function gone with its trace.
import gc
from jax.extend.backend import get_backend
def released():
    def released_step(x):
        return x * 3.0 + 1.0
    lowered = jax.jit(released_step).lower(jax.ShapeDtypeStruct((), 'float32'))
    return lowered.compile({"xla_cpu_enable_fast_math": False})
program = released()
assert float(program(1.0)) == 4.0
del program
gc.collect()
print("held", sum("released_step" in each.hlo_modules()[0].name for each in get_backend().live_executables()))
# One stored derivation in the same process, its misses and the compiles' counted by one sample of each.
import jax.numpy as jnp
from algebra_support import shaped
from dew.algebra import SATURATION, derive, walks
declaration = derive.Reduction(lambda values: jnp.sum(jnp.exp(values), axis=0), {"values": ("keys", "width")},
                               walked="keys")
tile = {"values": jnp.ones((4, 3), jnp.float32)}
before = observer.sample()
# Inside a refusals scope, whose own view keeps its lookups from the registry's: the process counts them.
with refusals.scope():
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)
    forms.step(forms.init(shaped(tile)), tile)
print("sampled", *before, *observer.sample())
enable_compilation_cache(str(Path(sys.argv[1]) / 'local'))
assert jax.config.jax_compilation_cache_max_size == 256
counts = compilation_cache_counts()
print("observed", int(counts["train/cache_hits"]), int(counts["train/cache_misses"]))
observer.finish()
"""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_COMPILATION_CACHE": "true",
           "DEW_XLA_CACHE_ROOT": str(tmp_path / "shared"), "JAX_COMPILATION_CACHE_MAX_SIZE": "256",
           "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
           "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1", "DEW_DERIVED_DIR": str(tmp_path / "derived"),
           "XDG_CACHE_HOME": str(tmp_path / "xdg"),
           "PYTHONPATH": os.pathsep.join(map(str, (Path(__file__).parents[1]/"src", Path(__file__).parent)))}
    receipts, sampled, held = [], [], []
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    for phase in ("cold", "warm"):
        directory = tmp_path / phase
        ran = subprocess.run([sys.executable, "-c", program, str(directory)], env=env, check=True,
                             timeout=120, capture_output=True, text=True)
        line, = (line for line in ran.stdout.splitlines() if line.startswith("sampled "))
        sampled.append([int(each) for each in line.split()[1:]])
        held += [int(line.split()[1]) for line in ran.stdout.splitlines() if line.startswith("held ")]
        receipt, = directory.glob("*.json")
        receipts.append(json.loads(receipt.read_text()))
        observed, = (line for line in ran.stdout.splitlines() if line.startswith("observed "))
        _, hits, writes = observed.split()
        assert (int(hits), int(writes)) == (receipts[-1]["cache_hits"], receipts[-1]["cache_write_events"])
    cold, warm = receipts
    assert held == [0, 0], "a released program's executable is held, compiled cold or loaded warm"
    assert cold["complete"] and warm["complete"] and cold["cache_misses"] > 0 and warm["cache_hits"] > 0
    assert warm["cache_misses"] == 0
    assert sum(cold["native_misses"].values()) == cold["cache_misses"] and not warm["native_misses"]
    fields = list(cold["miss_fields"].values())
    assert set(cold["miss_fields"]) == set(cold["native_misses"]) and not warm["miss_fields"]
    assert len({f["computation"] for f in fields}) == len(fields)
    assert len({f["XLA flags"] for f in fields}) == 1
    assert cold["cpu_during_miss_s"] > 0 and warm["cpu_during_hit_s"] > 0
    # The derivation derived afresh cold and read warm, as the one sample conftest marks a case by counts it.
    assert cold["derivation_misses"] > 0 and warm["derivation_misses"] == 0 < warm["derivation_hits"]
    assert sampled[0][3] > sampled[0][1] and sampled[1][3] == sampled[1][1]
    for sample in receipts:
        assert sample["requests"] >= sample["cache_requests"] >= len(sample["native_misses"])
        assert sample["compile_or_load_wall_s"] > 0 and sample["cpu_during_compile_or_load_s"] > 0


LOWERED = """
import collections, contextvars, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from dew.nn.kernels import generation, norm_swiglu
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/mosaic_gpu/lowerings/" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
placed = NamedSharding(devices, PartitionSpec())
x = jax.ShapeDtypeStruct((96, 256), jnp.bfloat16, sharding=placed)
scale = jax.ShapeDtypeStruct((256,), jnp.float32, sharding=placed)
opaque = contextvars.ContextVar("opaque_unportable_state", default=None)


def plain(x, scale):
    wide = x.astype(jnp.float32)
    return (wide * jax.lax.rsqrt(jnp.mean(wide * wide, -1, keepdims=True) + 1e-6) * scale).astype(x.dtype)


with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for at, spec in enumerate(sys.argv[1].split(",")):
        precision, _, unstated = spec.partition(":")
        served.append(collections.Counter())
        token = opaque.set(object()) if unstated else None
        try:
            with jax.default_matmul_precision(None if precision == "default" else precision):
                normed = jax.jit(lambda x, scale: norm_swiglu.rms_norm(
                    x, scale, 1e-6, jnp.bfloat16, offset=False, after_cast=False, portable=plain) + at)
                normed.trace(x, scale).lower()
        finally:
            if token is not None:
                opaque.reset(token)
print(json.dumps([dict(counts) for counts in served]))
"""


def test_a_directory_the_user_names_keeps_the_kernels_lowerings_for_another_program_and_process(tmp_path):
    """A run whose compilation cache directory the user or a launcher names (JAX_COMPILATION_CACHE_DIR)
    keeps each Pallas Mosaic GPU lowering (a row norm's warpgroup launch, its rows a power of two wide)
    beside its programs, as Dew's own directory does: a second program
    of the process and a second process read the kernel's lowering back rather than lowering it again,
    where it lowered every kernel again in every program and process. Kept by the kernel's whole identity
    (`kept_lowerings.Keyed`): another matmul precision's kernels take a distinct context-keyed name, so both
    precisions keep lowering-cache reuse in the same process (19539); a torn entry reads as none, replaced,
    never removed."""
    from process_support import fresh

    def lowered(precisions: str, cache: str = "theirs") -> list[dict]:
        return fresh(LOWERED, precisions, cache_dir=tmp_path / cache, platforms="cpu",
                     variables={"XDG_CACHE_HOME": str(tmp_path / "home")})

    first = lowered("default,default")
    second = lowered("default,default")
    assert first[0].get("miss") and not first[0].get("hit")
    assert first[1].get("hit") and not first[1].get("miss")
    assert all(program.get("hit") and not program.get("miss") for program in second)
    (other,) = lowered("highest")
    assert other.get("miss") and not other.get("hit")
    entries = [entry for entry in (tmp_path / "theirs" / "pallas").rglob("*") if entry.is_file()]
    for entry in entries:
        entry.write_bytes(b"torn")
    (torn,) = lowered("default")
    assert torn.get("miss") and not torn.get("hit") and all(entry.exists() for entry in entries)
    # Distinct portable contexts (e.g. default vs highest matmul precision) take distinct names keyed by
    # their full portable context, preserving lowering-cache reuse for both in the same process (19539).
    both = lowered("default,highest,default,highest", cache="both")
    assert both[0].get("miss") and not both[0].get("hit"), both
    assert both[1].get("miss") and not both[1].get("hit"), both
    assert both[2].get("hit") and not both[2].get("miss"), both
    assert both[3].get("hit") and not both[3].get("miss"), both
    # An unstated (opaque context) trace neither inherits an existing portable entry by name nor poisons the
    # portable name for later traces: each unstated lowering keys by its own portable body instead (19511).
    mixed = lowered("default,highest:opaque,default,highest:opaque", cache="unstated")
    assert mixed[0].get("miss") and not mixed[0].get("hit"), mixed
    assert mixed[1].get("miss") and not mixed[1].get("hit"), mixed
    assert mixed[2].get("hit") and not mixed[2].get("miss"), mixed
    assert mixed[3].get("hit") and not mixed[3].get("miss"), mixed
    first_unstated = lowered("default:opaque,default,default", cache="unstated_first")
    assert first_unstated[0].get("miss") and not first_unstated[0].get("hit"), first_unstated
    assert first_unstated[1].get("miss") and not first_unstated[1].get("hit"), first_unstated
    assert first_unstated[2].get("hit") and not first_unstated[2].get("miss"), first_unstated


TRITON_LOWERED = """
import collections, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from dew.nn.kernels import generation, norm_swiglu
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/triton/lowerings/" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
x = jax.ShapeDtypeStruct((96, 1000), jnp.bfloat16, sharding=NamedSharding(devices, PartitionSpec()))
scale = jax.ShapeDtypeStruct((1000,), jnp.float32, sharding=NamedSharding(devices, PartitionSpec()))


def plain(x, scale):
    wide = x.astype(jnp.float32)
    return (wide * jax.lax.rsqrt(jnp.mean(wide * wide, -1, keepdims=True) + 1e-6) * scale).astype(x.dtype)


with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for at in range(int(sys.argv[1])):
        served.append(collections.Counter())
        jax.jit(lambda x, scale: norm_swiglu.rms_norm(x, scale, 1e-6, jnp.bfloat16, offset=False,
                                                      after_cast=False, portable=plain) + at
                ).trace(x, scale).lower()
print(json.dumps([dict(counts) for counts in served]))
"""


FREE_LOWERED = """
import collections, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from jax.experimental.pallas import triton
from dew.nn.kernels import generation, launches
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/triton/lowerings/" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
x = jax.ShapeDtypeStruct((128, 256), jnp.float32, sharding=NamedSharding(devices, PartitionSpec()))


def doubled(x_ref, out_ref):
    out_ref[...] = x_ref[...] * 2


free = launches.pallas_call(doubled, name="free_doubled",
                            out_shape=jax.ShapeDtypeStruct((128, 256), jnp.float32),
                            compiler_params=triton.CompilerParams(num_warps=4, num_stages=1))
with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for at in range(int(sys.argv[1])):
        served.append(collections.Counter())
        jax.jit(lambda x: free(x) + at).trace(x).lower()
print(json.dumps([dict(counts) for counts in served]))
"""


@pytest.mark.skipif(importlib.util.find_spec("jax._src.pallas.triton.lowering_provider") is None,
                    reason="the installed JAX's Pallas Triton asks no lowering provider (before post23)")
@pytest.mark.parametrize("script", [TRITON_LOWERED, FREE_LOWERED], ids=["a launch's", "no launch's"])
def test_a_directory_the_user_names_keeps_the_triton_lowerings_for_another_program_and_process(
        tmp_path, script):
    """A cache directory the user names keeps each Pallas Triton lowering beside its programs as it keeps
    Mosaic GPU's (`kept_lowerings.PallasLowerings`): a masked row norm's Triton launch lowered by a second
    program of the process and by a second process is read back, where every process lowered every Triton
    kernel again, about a second each; and a kernel called outside any launch (a free-standing
    `launches.pallas_call`, as a sparse selection's or an indexer's are), its name no launch's, by its own
    body (`kept_lowerings.body_identity`), where every lowering of it was unkeyed (row 17183: a recomputed
    frontier step lowered its free kernels again in each program)."""
    from process_support import fresh

    def lowered(programs: int) -> list[dict]:
        return fresh(script, str(programs), cache_dir=tmp_path / "theirs", platforms="cpu",
                     variables={"XDG_CACHE_HOME": str(tmp_path / "home")})

    first, again = lowered(2)
    assert first.get("miss") and not first.get("hit") and again.get("hit") and not again.get("miss"), (
        first, again)
    (second,) = lowered(1)
    assert second.get("hit") and not second.get("miss"), second




MAPPED_LOWERED = """
import collections, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton
from jax.sharding import NamedSharding, PartitionSpec
from dew.nn.kernels import generation, launches
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/triton/lowerings/" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
x = jax.ShapeDtypeStruct((128, 256), jnp.float32, sharding=NamedSharding(devices, PartitionSpec()))


def doubled(x_ref, out_ref):
    out_ref[...] = x_ref[...] * 2


def tiled(rows):
    return launches.pallas_call(doubled, name="free_tiled", grid=(2,),
                                in_specs=[pl.BlockSpec((64, 256), rows)],
                                out_specs=pl.BlockSpec((64, 256), lambda i: (i, 0)),
                                out_shape=jax.ShapeDtypeStruct((128, 256), jnp.float32),
                                compiler_params=triton.CompilerParams(num_warps=4, num_stages=1))


maps = {"forward": lambda i: (i, 0), "reversed": lambda i: (1 - i, 0)}
with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for at, name in enumerate(sys.argv[1].split(",")):
        served.append(collections.Counter())
        jax.jit(lambda x: tiled(maps[name])(x) + at).trace(x).lower()
print(json.dumps([dict(counts) for counts in served]))
"""


@pytest.mark.skipif(importlib.util.find_spec("jax._src.pallas.triton.lowering_provider") is None,
                    reason="the installed JAX's Pallas Triton asks no lowering provider (before post23)")
def test_a_free_kernels_lowering_is_kept_by_its_blocks_index_maps_too(tmp_path):
    """A kernel no launch names, kept by its own body (`kept_lowerings.body_identity`), is kept by the index
    maps its blocks are read at too: the same body over the same blocks of the same grid, its rows read in
    another order, is another lowering (each embeds its maps' offsets), and the first order's again is the
    first's (the review of row 17183's head: a body's key alone handed the second order the first's)."""
    from process_support import fresh

    forward, reversed_, again = fresh(MAPPED_LOWERED, "forward,reversed,forward",
                                      cache_dir=tmp_path / "theirs", platforms="cpu",
                                      variables={"XDG_CACHE_HOME": str(tmp_path / "home")})
    assert forward.get("miss") and reversed_.get("miss") and not reversed_.get("hit"), (forward, reversed_)
    assert again.get("hit") and not again.get("miss"), again


def test_a_lone_process_admits_the_default_cache_unopened_and_runs_uncached_where_it_cannot_be_made(tmp_path):
    """A process alone, named no cache directory, admits the default one without opening its backend, so XLA
    reads the autotuner's flags the cache sets as the backend opens (the review of row 15388: its admission's
    pool round opened the backend first, and every restart measured its picks again). One whose default
    cannot be made (its cache home a file, as a read-only home is to a user) readies twice, as a run does, and
    compiles with no persistent cache, saying why once, where the directory's error stopped every run's and
    task's load (row 15388; its review: each readying said it again)."""
    import subprocess
    import sys

    def ran(directory, program: str) -> subprocess.CompletedProcess:
        env = {**_uncached_environment(directory), "JAX_ENABLE_COMPILATION_CACHE": "true"}
        done = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True,
                              timeout=120)
        assert done.returncode == 0, done.stderr
        return done

    ran(tmp_path / "admitted", """import jax
from jax._src import xla_bridge
from dew._cache import persist_compilations
persist_compilations()
assert jax.config.jax_compilation_cache_dir is not None
assert not xla_bridge.backends_are_initialized()
""")
    home = tmp_path / "unwritable" / "home"
    home.parent.mkdir()
    home.write_text("")
    said = ran(home.parent, """import jax
from dew.training.runtime import ready_process
ready_process()
ready_process()
assert jax.config.jax_compilation_cache_dir is None
assert int(jax.jit(lambda x: x + 1)(1)) == 2
""").stderr
    assert sum(str(home) in line for line in said.splitlines()) == 1, said



def test_a_cache_its_caller_named_keeps_a_program_compiled_in_under_a_second(tmp_path):
    """A process whose caller named its cache (`JAX_COMPILATION_CACHE_DIR`) and set none of JAX's thresholds
    keeps a program compiled in under a second there, as Dew's own cache does (`persist_compilations`), so a
    resumed run takes its kernels' certifying compiles from it (a resumed run on a named cache compiled its
    31 again, JAX's one-second floor skipping each); a threshold its caller set is kept."""
    import subprocess
    import sys

    program = """import jax
from dew.training.runtime import ready_process
ready_process()
config = jax.config
print(config.jax_persistent_cache_min_compile_time_secs, config.jax_persistent_cache_min_entry_size_bytes)
assert int(jax.jit(lambda x: x + 1)(1)) == 2
"""

    def ran(cache, **settings) -> tuple[list[str], list[str]]:
        env = {**_uncached_environment(tmp_path / cache), "JAX_ENABLE_COMPILATION_CACHE": "true",
               "JAX_COMPILATION_CACHE_DIR": str(tmp_path / cache), **settings}
        done = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True,
                              timeout=120)
        assert done.returncode == 0, done.stderr
        return done.stdout.split(), [path.name for path in (tmp_path / cache).iterdir()
                                     if path.name.startswith("jit_")]

    said, kept = ran("named")
    assert said == ["0.0", "-1"] and kept, (said, kept)
    said, kept = ran("floored", JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="30")
    assert said == ["30.0", "-1"] and not kept, (said, kept)

def test_a_process_whose_picks_place_in_its_cache_is_a_file_caches_where_xla_places_the_picks_elsewhere(
        tmp_path):
    """A process named no cache directory whose default one is writable but whose GPU picks' place within it
    is a file readies and compiles with no persistent cache, none of JAX's settings moved (the review of
    row 15388: its probe read the cache's root alone, and the picks' directory then stopped the load); where
    its XLA flags place the picks elsewhere, it caches its executables in the default directory, which opens
    no picks there, so that place refuses nothing (row 15502: probing it turned a usable cache off)."""
    import subprocess
    import sys

    program = """import os, sys, jax
from dew._cache import autotune_dir, default_compilation_cache_dir
from dew.training.runtime import ready_process
picks = autotune_dir(default_compilation_cache_dir())
os.makedirs(os.path.dirname(picks), exist_ok=True)
open(picks, "w").close()
ready_process()
assert jax.config.jax_compilation_cache_dir == (default_compilation_cache_dir() if sys.argv[1:] else None)
assert int(jax.jit(lambda x: x + 1)(1)) == 2
"""
    for placed in (False, True):
        env = {**_uncached_environment(tmp_path / str(placed)), "JAX_ENABLE_COMPILATION_CACHE": "true"}
        env.pop("XLA_FLAGS", None)
        if placed:
            env["XLA_FLAGS"] = f"--xla_gpu_per_fusion_autotune_cache_dir={tmp_path / 'picks'}"
        ran = subprocess.run([sys.executable, "-c", program, *(["placed"] if placed else [])], env=env,
                             capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stderr


CACHED = """
import concurrent.futures, json, sys, threading
import fsspec, jax
from dew._cache import enable_compilation_cache, kernel_picks_path, records_root
from dew.nn.kernels import pick_store, tuning, verdict_store
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)
jax.config.update("jax_persistent_cache_enable_xla_caches", "all")
enable_compilation_cache(sys.argv[1])
print(jax.config.jax_compilation_cache_dir, jax.config.jax_persistent_cache_min_compile_time_secs,
      jax.config.jax_persistent_cache_min_entry_size_bytes, jax.config.jax_persistent_cache_enable_xla_caches)
# The records kept on this host until the data layer, which registers the bucket's store, is imported.
on_the_host = "://" not in records_root()
import dew.data.storage
print(on_the_host, records_root().startswith(sys.argv[1]))
# Dew's own records of the cache: a derived choice, a certification verdict and a GPU's measured picks.
verdict_store.store_choice("sm90", "a launch", (64, 128))
verdict_store.store_verdict("sm90", "a launch", {})
pick_store._store("NVIDIA H100", {})
print(verdict_store.stored_choice("sm90", "a launch") == (64, 128))
verdict_store.choices_written()
print(len(fsspec.filesystem("memory").find(sys.argv[1].split("://")[1])))
# Two nodes keeping one record at once, a third reading it: the first's is kept, read whole or not at all, and
# a later writer's leaves it.
directory, start = verdict_store._records_dir("sm90"), threading.Barrier(3)
record = lambda: verdict_store._read_record(directory, "raced", "a key", "key", "value")
def keeping(mark):
    start.wait()
    verdict_store._write_record(directory, "raced", "a key", "key", "value", mark * 65536)
def reading():
    start.wait()
    return [record() for _ in range(500)]
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    ran = [pool.submit(keeping, "a"), pool.submit(keeping, "b"), pool.submit(reading)]
    seen = [each.result() for each in ran][2]
kept = record()
verdict_store._write_record(directory, "raced", "a key", "key", "value", "c" * 65536)
print(kept in ("a" * 65536, "b" * 65536), all(read in (None, kept) for read in seen), record() == kept)
# A writer of picks whose read another node's write outdated merges again, keeping the other's entry.
picks, versioned = kernel_picks_path("NVIDIA H100"), tuning._versioned
def outdated(path):
    found, tuning._versioned = versioned(path), versioned
    tuning._published(path, json.dumps({"data": ["another's"]}).encode(), found[1])
    return found
tuning._versioned = outdated
pick_store._store("NVIDIA H100", {})
print(pick_store._stored(picks, tuning._contents(picks)))
"""
"""A process that set two of JAX's cache settings naming its cache (`enable_compilation_cache`), printing
JAX's cache directory and its settings after, then keeping Dew's own records of the cache and printing
whether its derived choice reads back, how many objects an in-memory bucket's cache holds, a raced record's
and a raced store of picks'."""


def _uncached_environment(tmp_path) -> dict[str, str]:
    """This process's environment for one of its own on the CPU, naming none of JAX's cache settings, its
    cache home under `tmp_path`."""
    import os
    from pathlib import Path

    paths = (Path(__file__).parents[1] / "src", Path(__file__).parent)
    named = ("JAX_PERSISTENT_CACHE_", "JAX_COMPILATION_CACHE_DIR", "DEW_XLA_CACHE_ROOT")
    env = {name: value for name, value in os.environ.items() if not name.startswith(named)}
    return {**env, "JAX_PLATFORMS": "cpu", "XDG_CACHE_HOME": str(tmp_path / "home"),
            "PYTHONPATH": os.pathsep.join(map(str, paths))}


def test_a_named_cache_keeps_the_settings_its_caller_made_and_a_buckets_is_jaxs_to_make(tmp_path):
    """A cache named by a bucket's URL is JAX's directory as named, no local directory of that name made in
    the working directory (row 15452: a `gs:` tree was made, or the run stopped where it could make none), and
    the settings its caller made of JAX's are kept, a compile-time threshold and a kernel cache asked of JAX,
    where a named cache's set every program cached and took JAX's kernel caches off (row 15453); a threshold
    it left unset keeps every program, its size threshold below every program's. Dew's own records of the
    cache, its kernels' derived choices, verdicts and measured picks, are kept in the bucket beside its
    executables and read back, so a node new to the cache reads them (they were kept on each host apart, a
    pool's new node certifying every kernel again), none under the bucket's URL in the working directory (row
    15528). Two nodes keeping one record at once keep the first's whole, the store making an object only where
    none is, and every read sees it whole or none; a store of picks another node replaced since it was read is
    merged again. fsspec's in-memory filesystem stands for the bucket, as gcsfs stands for a gs:// one. The
    records are kept on the host until the data layer, which registers the bucket's store
    (`dew._files.publisher`), is imported: the modules below it import none of it."""
    import subprocess
    import sys

    work = tmp_path / "work"
    work.mkdir()
    ran = subprocess.run([sys.executable, "-c", CACHED, "memory://a-bucket/cache"], cwd=work,
                         env=_uncached_environment(tmp_path), capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["memory://a-bucket/cache", "5.0", "-1", "all", "True", "True", "True", "3",
                                  "True", "True", "True", '["another\'s"]']
    assert not any(work.iterdir())


def test_parallel_lowering_and_certification_workers_isolate_and_guard_shared_caches(tmp_path):
    """Row 19587: background workers spawned via `compiling.submitted` or running under `refusals.unblocked`
    must not mutate an enclosing thread's `_facts.recording()` dict while it is iterated; `storing_choices`
    retains immediate visibility inside synchronous `unblocked` traces, publishes snapshots on success, and
    publishes nothing on exception; shared caches (`_facts`, `kept_lowerings._PROGRAMS`,
    `_cache._named_states`, `_code._TREE`) tolerate concurrent parallel lowering reads and writes."""
    import contextvars
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import jax
    import jax.numpy as jnp

    from dew import _cache, _code, _facts
    from dew.nn.kernels import options, verdict_store
    from dew.nn.kernels.templates import compiling, kept_lowerings, refusals

    @_facts.traced_fact
    def _probe_fact(slot: int) -> int:
        return slot

    with _facts.recording() as reads:
        _probe_fact(-1)
        # 1. `compiling.submitted` and `refusals.unblocked` detach background workers from `reads`.
        compiling.independent(list(range(64)), lambda i: _probe_fact(i))
        with refusals.unblocked():
            for i in range(64, 128):
                _probe_fact(i)
        assert len(reads) == 1 and _facts.still(reads)

        # 2. Even if an external thread shares the same `recording` via `copy_context`, `_facts` guards
        #    concurrent writes against `still`, `of`, `replay`, and `options._apart`.
        shared_ctx = contextvars.copy_context()
        stop = threading.Event()
        errors: list[BaseException] = []

        def writer() -> None:
            def run() -> None:
                for step in range(400):
                    _probe_fact(1000 + step)

            try:
                shared_ctx.run(run)
            except BaseException as exc:
                errors.append(exc)
            finally:
                stop.set()

        thread = threading.Thread(target=writer)
        thread.start()
        while not stop.is_set():
            assert _facts.still(reads)
            _facts.of(_probe_fact, reads)
            options._apart(reads)
        thread.join()
        assert not errors, errors

    # 3. `verdict_store.storing_choices` preserves immediate visibility inside synchronous `unblocked()`,
    #    drops both synchronous and late-worker choices on exceptional exit, and publishes both in-scope
    #    and late-worker choices cleanly on successful commit.
    with verdict_store.verdicts_kept_in(str(tmp_path / "choices")):
        aborted_ctx: list[contextvars.Context] = []
        with pytest.raises(RuntimeError), verdict_store.storing_choices():
            verdict_store.store_choice("sm103", "outer_key", (16, 32))
            with refusals.unblocked():
                assert verdict_store.stored_choice("sm103", "outer_key") == (16, 32)
                verdict_store.store_choice("sm103", "inner_key", (64, 64))
            aborted_ctx.append(contextvars.copy_context())
            raise RuntimeError("abort batch")
        # Late worker finishing after an aborted batch must not publish.
        aborted_ctx[0].run(verdict_store.store_choice, "sm103", "late_aborted", (99, 99))
        verdict_store.choices_written()
        assert verdict_store.stored_choice("sm103", "outer_key") is None
        assert verdict_store.stored_choice("sm103", "inner_key") is None
        assert verdict_store.stored_choice("sm103", "late_aborted") is None

        committed_ctx: list[contextvars.Context] = []
        with verdict_store.storing_choices():
            compiling.independent(
                list(range(32)),
                lambda slot: verdict_store.store_choice("sm103", f"par_{slot}", (slot, slot + 1)))
            committed_ctx.append(contextvars.copy_context())
        committed_ctx[0].run(verdict_store.store_choice, "sm103", "late_committed", (7, 8))
        verdict_store.choices_written()
        assert verdict_store.stored_choice("sm103", "par_0") == (0, 1)
        assert verdict_store.stored_choice("sm103", "par_31") == (31, 32)
        assert verdict_store.stored_choice("sm103", "late_committed") == (7, 8)

    # 4. Concurrent `kept_lowerings.hooked_program`/`owned_body`, `_cache.trace_states`, and `_code.reached`.
    bodies = [jax.make_jaxpr(lambda x, k=k: x + jnp.float32(k))(
        jax.ShapeDtypeStruct((4,), jnp.float32)).jaxpr for k in range(8)]

    def worker(slot: int) -> tuple[str, bool]:
        body = bodies[slot % len(bodies)]
        owned = kept_lowerings.owned_body(body)
        found = kept_lowerings.hooked_program(owned)
        _cache.trace_states()
        _code.reached([kept_lowerings.hooked_program])
        return found

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(64)))
    assert all(portable for _, portable in results)
