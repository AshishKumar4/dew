"""Native JAX cache reuse across fresh interpreters."""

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
observer = CompileAccounting(Path(sys.argv[1]))
from dew._cache import enable_compilation_cache, default_compilation_cache_dir
enable_compilation_cache(default_compilation_cache_dir())
assert jax.config.jax_compilation_cache_max_size == -1
for k in range(1, 17):
    compiled = jax.jit(lambda x, k=k: x * k + 7).lower(jax.ShapeDtypeStruct((), 'float32')).compile()
    assert float(compiled(2.0)) == 2 * k + 7
enable_compilation_cache(str(Path(sys.argv[1]) / 'local'))
assert jax.config.jax_compilation_cache_max_size == 256
observer.finish()
"""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_COMPILATION_CACHE": "true",
           "DEW_XLA_CACHE_ROOT": str(tmp_path / "shared"), "JAX_COMPILATION_CACHE_MAX_SIZE": "256",
           "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
           "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
           "PYTHONPATH": os.pathsep.join(map(str, (Path(__file__).parents[1]/"src", Path(__file__).parent)))}
    receipts = []
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    for phase in ("cold", "warm"):
        directory = tmp_path / phase
        subprocess.run([sys.executable, "-c", program, str(directory)], env=env, check=True, timeout=60)
        receipt, = directory.glob("*.json")
        receipts.append(json.loads(receipt.read_text()))
    cold, warm = receipts
    assert cold["complete"] and warm["complete"]
    assert cold["cache_misses"] > 0 and warm["cache_hits"] > 0 and warm["cache_misses"] == 0
    assert sum(cold["native_misses"].values()) == cold["cache_misses"] and not warm["native_misses"]
    assert cold["cpu_during_miss_s"] > 0 and warm["cpu_during_hit_s"] > 0
    for sample in receipts:
        assert sample["requests"] >= sample["cache_requests"] == sample["cache_hits"] + sample["cache_misses"]
        assert sample["compile_or_load_wall_s"] > 0 and sample["cpu_during_compile_or_load_s"] > 0


LOWERED = """
import collections, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/mosaic_gpu/lowerings/" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(devices, PartitionSpec()))
with generation.chosen(grouped_matmul="mosaic"), generation.assumed("sm90"), \\
        jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for at, precision in enumerate(sys.argv[1].split(",")):
        served.append(collections.Counter())
        with jax.default_matmul_precision(None if precision == "default" else precision):
            jax.jit(lambda a, b: gemm.gemm(a, b, None, out_dtype=jnp.bfloat16) + at).trace(x, x).lower()
print(json.dumps([dict(counts) for counts in served]))
"""


def test_a_directory_the_user_names_keeps_the_kernels_lowerings_for_another_program_and_process(tmp_path):
    """A run whose compilation cache directory the user or a launcher names (JAX_COMPILATION_CACHE_DIR)
    keeps each Pallas Mosaic GPU lowering beside its programs, as Dew's own directory does: a second program
    of the process and a second process read the kernel's lowering back rather than lowering it again,
    where it lowered every kernel again in every program and process. Kept by the kernel's whole identity
    (`report.lowering_key`): another matmul precision's kernels, named alike, read none, and a process under
    both serves neither; a torn entry reads as none, replaced, never removed."""
    from process_support import fresh

    def lowered(precisions: str, cache: str = "theirs") -> list[dict]:
        return fresh(LOWERED, precisions, cache_dir=tmp_path / cache, platforms="cpu",
                     variables={"XDG_CACHE_HOME": str(tmp_path / "home")})

    first = lowered("default,default")
    for states in (tmp_path / "home").rglob("installations/*"):  # nested past JSON's depth: none
        states.write_text("[" * 100_000 + "]" * 100_000)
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
    both = lowered("default,highest,default", cache="both")
    assert all(program.get("unkeyed") and not program.get("hit") for program in both[1:]), both


def test_a_process_whose_cache_directory_cannot_be_written_runs_uncached_saying_why_once(tmp_path):
    """A process named no cache directory whose default one cannot be made (its cache home a file, as a
    read-only home is to a user) readies twice, as a run does, and compiles with no persistent cache, saying
    why once, where the directory's error stopped every run's and task's load (row 15388; its review: each
    readying said it again)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    home = tmp_path / "home"
    home.write_text("")
    program = """import jax
from dew.training.runtime import ready_process
ready_process()
ready_process()
assert jax.config.jax_compilation_cache_dir is None
assert int(jax.jit(lambda x: x + 1)(1)) == 2
"""
    paths = (Path(__file__).parents[1] / "src", Path(__file__).parent)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_COMPILATION_CACHE": "true",
           "XDG_CACHE_HOME": str(home), "PYTHONPATH": os.pathsep.join(map(str, paths))}
    for variable in ("JAX_COMPILATION_CACHE_DIR", "DEW_XLA_CACHE_ROOT"):
        env.pop(variable, None)
    ran = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True,
                         timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert sum(str(home) in line for line in ran.stderr.splitlines()) == 1, ran.stderr


def test_a_lone_process_admits_its_cache_with_its_backend_unopened(tmp_path):
    """A process alone, named no cache directory, admits the default one without opening its backend, so
    XLA reads the autotuner's flags the cache sets as the backend opens (the review of row 15388: its
    admission's pool round opened the backend first, and every restart measured its picks again)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    program = """import jax
from jax._src import xla_bridge
from dew._cache import persist_compilations
persist_compilations()
assert jax.config.jax_compilation_cache_dir is not None
assert not xla_bridge.backends_are_initialized()
"""
    paths = (Path(__file__).parents[1] / "src", Path(__file__).parent)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_COMPILATION_CACHE": "true",
           "XDG_CACHE_HOME": str(tmp_path / "home"), "PYTHONPATH": os.pathsep.join(map(str, paths))}
    for variable in ("JAX_COMPILATION_CACHE_DIR", "DEW_XLA_CACHE_ROOT"):
        env.pop(variable, None)
    ran = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True,
                         timeout=120)
    assert ran.returncode == 0, ran.stderr


def test_a_process_whose_picks_directory_cannot_be_made_runs_uncached(tmp_path):
    """A process named no cache directory whose default one is writable but whose GPU picks' place within it
    is a file readies and compiles with no persistent cache, none of JAX's settings moved (the review of
    row 15388: its probe read the cache's root alone, and the picks' directory then stopped the load)."""
    import subprocess
    import sys

    program = """import os, jax
from dew._cache import autotune_dir, default_compilation_cache_dir
from dew.training.runtime import ready_process
picks = autotune_dir(default_compilation_cache_dir())
os.makedirs(os.path.dirname(picks), exist_ok=True)
open(picks, "w").close()
ready_process()
assert jax.config.jax_compilation_cache_dir is None
assert int(jax.jit(lambda x: x + 1)(1)) == 2
"""
    env = {**_uncached_environment(tmp_path), "JAX_ENABLE_COMPILATION_CACHE": "true"}
    env.pop("XLA_FLAGS", None)
    ran = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True,
                         timeout=120)
    assert ran.returncode == 0, ran.stderr



def test_a_process_whose_picks_xla_places_elsewhere_caches_beside_an_unwritable_picks_directory(tmp_path):
    """A process named no cache directory, whose XLA flags place the GPU picks elsewhere, caches its
    executables in the default directory though the picks' place within it is a file: the cache opens no
    picks there, so that place refuses nothing (row 15502: probing it turned a usable cache off)."""
    import subprocess
    import sys

    program = """import os, jax
from dew._cache import autotune_dir, default_compilation_cache_dir
from dew.training.runtime import ready_process
picks = autotune_dir(default_compilation_cache_dir())
os.makedirs(os.path.dirname(picks), exist_ok=True)
open(picks, "w").close()
ready_process()
assert jax.config.jax_compilation_cache_dir == default_compilation_cache_dir()
assert int(jax.jit(lambda x: x + 1)(1)) == 2
"""
    env = {**_uncached_environment(tmp_path), "JAX_ENABLE_COMPILATION_CACHE": "true",
           "XLA_FLAGS": f"--xla_gpu_per_fusion_autotune_cache_dir={tmp_path / 'picks'}"}
    ran = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True,
                         timeout=120)
    assert ran.returncode == 0, ran.stderr


CACHED = """
import concurrent.futures, json, sys, threading
import fsspec, jax
from dew._cache import enable_compilation_cache, kernel_picks_path, records_root
from dew.nn.kernels import tuning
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
tuning.store_choice("sm90", "a launch", (64, 128))
tuning.store_verdict("sm90", "a launch", {})
tuning._store("NVIDIA H100", {})
print(tuning.stored_choice("sm90", "a launch") == (64, 128))
print(len(fsspec.filesystem("memory").find(sys.argv[1].split("://")[1])))
# Two nodes keeping one record at once, a third reading it: the first's is kept, read whole or not at all, and
# a later writer's leaves it.
directory, start = tuning._records_dir("sm90"), threading.Barrier(3)
record = lambda: tuning._read_record(directory, "raced", "a key", "key", "value")
def keeping(mark):
    start.wait()
    tuning._write_record(directory, "raced", "a key", "key", "value", mark * 65536)
def reading():
    start.wait()
    return [record() for _ in range(500)]
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    ran = [pool.submit(keeping, "a"), pool.submit(keeping, "b"), pool.submit(reading)]
    seen = [each.result() for each in ran][2]
kept = record()
tuning._write_record(directory, "raced", "a key", "key", "value", "c" * 65536)
print(kept in ("a" * 65536, "b" * 65536), all(read in (None, kept) for read in seen), record() == kept)
# A writer of picks whose read another node's write outdated merges again, keeping the other's entry.
picks, versioned = kernel_picks_path("NVIDIA H100"), tuning._versioned
def outdated(path):
    found, tuning._versioned = versioned(path), versioned
    tuning._published(path, json.dumps({"data": ["another's"]}).encode(), found[1])
    return found
tuning._versioned = outdated
tuning._store("NVIDIA H100", {})
print(tuning._stored(picks, tuning._contents(picks)))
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
    the working directory (row 15452: a `gs:` tree was made, or the run stopped where it could make none),
    and the settings its caller made of JAX's are kept, a compile-time threshold and a kernel cache asked
    of JAX, where a named cache's set every program cached and took JAX's kernel caches off (row 15453);
    a named cache sets no threshold of its own: JAX's size threshold stays its default. Dew's own records of
    the cache, its kernels' derived choices, verdicts and measured picks, are kept in the bucket beside its
    executables and read back, so a node new to the cache reads them (they were kept on each host apart, a
    pool's new node certifying every kernel again), none under the bucket's URL in the working directory
    (row 15528). Two nodes keeping one record at once keep the first's whole, the store making an object
    only where none is, and every read sees it whole or none; a store of picks another node replaced since
    it was read is merged again. fsspec's in-memory filesystem stands for the bucket, as gcsfs stands for a
    gs:// one. The records are kept on the host until the data layer, which registers the bucket's store
    (`dew._files.publisher`), is imported: the modules below it import none of it."""
    import subprocess
    import sys

    work = tmp_path / "work"
    work.mkdir()
    ran = subprocess.run([sys.executable, "-c", CACHED, "memory://a-bucket/cache"], cwd=work,
                         env=_uncached_environment(tmp_path), capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["memory://a-bucket/cache", "5.0", "0", "all", "True", "True", "True", "3",
                                  "True", "True", "True", '["another\'s"]']
    assert not any(work.iterdir())
