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
import collections, json
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from dew.nn.kernels import gemm, generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(
    lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]]) if "lowering_cache" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=NamedSharding(devices, PartitionSpec()))
with generation.chosen(grouped_matmul="mosaic"), generation.assumed("sm90"), \\
        jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for program in (lambda a, b: gemm.gemm(a, b, None, out_dtype=jnp.bfloat16),
                    lambda a, b: gemm.gemm(a, b, None, out_dtype=jnp.bfloat16) + 0):
        served.append(collections.Counter())
        jax.jit(program).trace(x, x).lower()
print(json.dumps([dict(counts) for counts in served]))
"""


def test_a_directory_the_user_names_keeps_the_kernels_lowerings_for_another_program_and_process(tmp_path):
    """A run whose compilation cache directory the user or a launcher names (JAX_COMPILATION_CACHE_DIR)
    keeps each Pallas Mosaic GPU lowering beside its programs, as Dew's own directory does: a second program
    of the process and a second process read the kernel's lowering back rather than lowering it again,
    where it lowered every kernel again in every program and process (FS-TRACE-REAL)."""
    from process_support import fresh

    first = fresh(LOWERED, cache_dir=tmp_path / "theirs", platforms="cpu")
    second = fresh(LOWERED, cache_dir=tmp_path / "theirs", platforms="cpu")
    assert first[0].get("miss") and not first[0].get("hit")
    assert first[1].get("hit") and not first[1].get("miss")
    assert all(program.get("hit") and not program.get("miss") for program in second)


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
import sys
import jax
from dew._cache import enable_compilation_cache
from dew.nn.kernels import tuning
jax.config.update("jax_persistent_cache_min_compile_time_secs", 5.0)
jax.config.update("jax_persistent_cache_enable_xla_caches", "all")
enable_compilation_cache(sys.argv[1])
print(jax.config.jax_compilation_cache_dir, jax.config.jax_persistent_cache_min_compile_time_secs,
      jax.config.jax_persistent_cache_min_entry_size_bytes, jax.config.jax_persistent_cache_enable_xla_caches)
# Dew's own records of the cache: a derived choice, a certification verdict and a GPU's measured picks.
tuning.store_choice("sm90", "a launch", (64, 128))
tuning.store_verdict("sm90", "a launch", {})
tuning._store("NVIDIA H100", {})
print(tuning.stored_choice("sm90", "a launch") == (64, 128))
"""
"""A process that set two of JAX's cache settings naming its cache (`enable_compilation_cache`), printing
JAX's cache directory and its settings after, then keeping Dew's own records of the cache and printing
whether its derived choice reads back."""


UNHOMED = """
import sys
from dew._cache import enable_compilation_cache
from dew.nn.kernels import tuning
enable_compilation_cache(sys.argv[1])
print(tuning.gaps("NVIDIA H100"))
"""
"""A process naming a bucket's cache, printing the launches its stored picks for a GPU hold
(`tuning.gaps`)."""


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
    the cache, its kernels' derived choices, verdicts and measured picks, are kept on this host's disk and
    read back, none under the bucket's URL in the working directory (row 15528: they were); a host that can
    keep none reads no picks, and compiles."""
    import subprocess
    import sys

    work = tmp_path / "work"
    work.mkdir()
    ran = subprocess.run([sys.executable, "-c", CACHED, "gs://a-bucket/cache"], cwd=work,
                         env=_uncached_environment(tmp_path), capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["gs://a-bucket/cache", "5.0", "0", "all", "True"]
    assert not any(work.iterdir())
    # A host whose cache home is no directory keeps no records: its kernels read no picks, and measure anew.
    (tmp_path / "file").write_text("")
    homeless = {**_uncached_environment(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "file")}
    unhomed = subprocess.run([sys.executable, "-c", UNHOMED, "gs://a-bucket/cache"], cwd=work, env=homeless,
                             capture_output=True, text=True, timeout=120)
    assert unhomed.returncode == 0, unhomed.stderr
    assert unhomed.stdout.split() == ["[]"]
