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
from dew.telemetry.compiles import Costs, compilation_cache_counts, count_compilation_cache
observer = CompileAccounting(Path(sys.argv[1]))
count_compilation_cache()
from dew._cache import enable_compilation_cache, default_compilation_cache_dir
enable_compilation_cache(default_compilation_cache_dir())
assert jax.config.jax_compilation_cache_max_size == -1
from dew.nn.kernels import compiling, refusals, report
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
    receipts, held = [], []
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    for phase in ("cold", "warm"):
        directory = tmp_path / phase
        ran = subprocess.run([sys.executable, "-c", program, str(directory)], env=env, check=True,
                             timeout=120, capture_output=True, text=True)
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
    for sample in receipts:
        assert sample["requests"] >= sample["cache_requests"] >= len(sample["native_misses"])
        assert sample["compile_or_load_wall_s"] > 0 and sample["cpu_during_compile_or_load_s"] > 0


LOWERED = """
import collections, contextvars, json, sys
import jax, jax.numpy as jnp
from jax._src import monitoring
from jax.sharding import NamedSharding, PartitionSpec
from dew.nn.kernels import fla_gdn, generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels import compiling
from dew.training.runtime import ready_process

served = []
monitoring.register_event_listener(lambda event, **_: served[-1].update([event.rsplit("/", 1)[-1]])
                                   if "/dew/triton/lowerings/" in event else None)
ready_process()
devices = jax.sharding.Mesh(compile_only_gpus("sm90")[:1], ("data",))
placed = NamedSharding(devices, PartitionSpec())
keys = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16, sharding=placed)
decay = jax.ShapeDtypeStruct((1, 128, 2), jnp.float32, sharding=placed)
beta = jax.ShapeDtypeStruct((1, 128, 2), jnp.bfloat16, sharding=placed)
opaque = contextvars.ContextVar("opaque_unportable_state", default=None)
contexts = collections.defaultdict(object)
client = jax.make_user_context()

with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
    for at, spec in enumerate(sys.argv[1].split(",")):
        precision, _, unstated = spec.partition(":")
        served.append(collections.Counter())
        token = opaque.set(contexts[unstated]) if unstated not in ("", "jax") else None
        try:
            with (jax.default_matmul_precision(None if precision == "default" else precision),
                  client(contexts[unstated] if unstated == "jax" else None)):
                step = jax.jit(lambda k, g, b: fla_gdn.kkt_solve(k, g, b) + at)
                lowered = step.trace(keys, decay, beta).lower()
                served[-1]["vote"] = compiling._program_identity(lowered)
        finally:
            if token is not None:
                opaque.reset(token)
print(json.dumps([dict(counts) for counts in served]))
"""


def test_a_directory_the_user_names_keeps_the_kernels_lowerings_for_another_program_and_process(tmp_path):
    """A run whose compilation cache directory the user or a launcher names (JAX_COMPILATION_CACHE_DIR)
    keeps a named launch's lowering (the gated delta rule's Triton chunk solve, `fla_gdn.kkt_solve`)
    beside its programs, as Dew's own directory does. A second program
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
    # Opaque values isolate local cache entries without distinguishing the programs in a pool vote.
    mixed = lowered("default,highest:a,default,highest:a,highest:b,highest:a", cache="unstated")
    for result, hit in zip(mixed, (False, False, True, True, False, True), strict=True):
        assert bool(result.get("hit")) == hit and bool(result.get("miss")) != hit, mixed
    first_unstated = lowered("default:opaque,default,default:jax,default", cache="unstated_first")
    assert first[0]["vote"] and first[0]["vote"] == first_unstated[0]["vote"]
    assert both[1]["vote"] and both[1]["vote"] == mixed[1]["vote"]
    assert first_unstated[0].get("miss") and not first_unstated[0].get("hit"), first_unstated
    assert first_unstated[1].get("miss") and not first_unstated[1].get("hit"), first_unstated
    assert first_unstated[3].get("hit") and not first_unstated[3].get("miss"), first_unstated
    assert mixed[2]["vote"] == first_unstated[2]["vote"]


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
