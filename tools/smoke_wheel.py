#!/usr/bin/env python3
"""Install a built wheel into a new, empty virtual environment and use it, at both ends of its requirements.

    python tools/smoke_wheel.py dist/dewml-*.whl

The wheel is installed twice, each time into an empty environment, from PyPI's index and the indexes Dew's
installs read (`INDEXES`: Dew's package index, which serves Dew's JAX build, dewml's releases and the forks
Dew carries, and a release under test's staging), so a requirement none can serve fails here: every
requirement at its newest, as a user installs it, and at the lower bound each of dewml's requirements
declares (uv's `lowest-direct` resolution), so a floor older than the code it runs fails here too (row 862: 11
requirements had none, and optax's and huggingface_hub's predated an API Dew calls). uv installs what the
wheel requires, and pip the wheel over it with no index, so pip's own reading of those requirements must find
each met. Then, in each, from outside the checkout so nothing of it is importable:

- every module the wheel installed compiles (`compileall`), so a syntax
  error anywhere in the package fails, imported or not;
- the console entry point the wheel declares, `dew --help`, runs;
- the installed dewml, jax and flax report their versions, and flax.nnx imports;
- a two-layer grouped-query decoder's jitted forward, on its default attention route, gives finite logits
  of its shape;
- a tiny language model trains two steps through `Trainer.fit` on token
  stores exported here, and its parameters stay finite;
- a server draws from that model, its programs kept for a restart;
- a real native Rime e-graph saturation and exact in-process HiGHS MILP solve
  succeeds and returns a positive optimal cost.

Before them, the accelerator extras resolve from those indexes, and the wheel does not from PyPI alone, whose
jax lacks Dew's fixes.

Exits nonzero on the first failure, 75 where an index did not answer (`asked`). The release workflow runs this
on the artifact it then uploads; CI's package job runs it on every push.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

from packaging.requirements import Requirement

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_distribution

INDEXES = tuple(line.removeprefix("--extra-index-url ").strip() for line in
                (Path(__file__).resolve().parents[1] / "constraints.txt").read_text().splitlines()
                if line.startswith("--extra-index-url "))
"""The indexes Dew's installs read beside PyPI, as constraints.txt names them: Dew's package index
(dew._builds.PACKAGE_INDEX), the one place Dew's JAX build is served, and, while a pin's release is under
test, the index's staging of it, which /simple lists only once the pin's train is green (row 6829): the pin's
own package gate installs from it, as its locks do (tools/lock_environment.sh)."""
FROM = tuple(flag for index in INDEXES for flag in ("--extra-index-url", index))
"""uv's options that read `INDEXES` beside PyPI, its default."""

TRAIN = """
import sys

import jax, jax.numpy as jnp, numpy as np, optax

import dew
from dew import Trainer
from dew.data import Loading, Memory, presets
from dew.data.compile import compile
from dew.data.sinks import export
from dew.data.sources import TokenFiles
from dew.nn.backbones import CausalTransformer
from dew.objectives.lm import LMObjective

assert "site-packages" in dew.__file__, dew.__file__
import importlib.metadata
import flax.nnx  # imports on jax 0.11.2 from flax 0.12.10 on
print("dewml", importlib.metadata.version("dewml"), "jax", jax.__version__, "flax",
      importlib.metadata.version("flax"))
# A grouped-query decoder's compiled forward, on its default attention route.
gqa = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=4, num_kv_heads=2,
                        mlp_features=64, max_seq_len=16)
ids = jnp.arange(16, dtype=jnp.int32).reshape(2, 8)
logits = jax.jit(gqa.apply)(gqa.init(jax.random.key(0), ids), ids)
assert logits.shape == (2, 8, 64) and bool(jnp.all(jnp.isfinite(logits))), logits.shape
# Four symbols repeated, a token store to train on and one to validate on, as an export commits them.
stores = {split: f"{sys.argv[1]}-{split}" for split in ("train", "val")}
for split, repeats in (("train", 64), ("val", 16)):
    export(Memory([{"text": np.tile(np.arange(1, 5, dtype=np.int32), repeats)}]), stores[split],
           format="array_record", length_field="text",
           metadata={"token_store": True, "tokenizer": "symbols", "vocab_size": 8, "dtype": "int32"})
train = TokenFiles(stores["train"]).shuffle(0).repeat().pipe(presets.token_windows, seq_len=8, batch=4)
held = TokenFiles(stores["val"]).pipe(presets.token_windows, seq_len=8, batch=4, records=4)
data = compile(train, validation=held, read="memory", loading=Loading(workers=0, threads=1, read_buffer=2))
model = CausalTransformer(vocab_size=8, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
                          max_seq_len=16, dtype=jnp.float32)
# On xla's attention, the run's kernel choice (`dew.kernels.use`, a model's field before row 11938).
with dew.kernels.use(attention="xla"):
    state = Trainer(LMObjective(model, seq_len=8, ema_decay=None), optax.adam(1e-2),
                    key=jax.random.key(0)).fit(data, steps=2, log_every=1)
assert int(state.step) == 2, int(state.step)
assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(state.variables["params"]))
print("trained", int(state.step), "steps")
# A request served by what it trained, each program kept for a restart as JAX exports it.
from pathlib import Path
from dew.inference import Server, TextGeneration
from dew.sampling import Sampling
server = Server.from_task(TextGeneration(model, state.variables, sampling=Sampling(temperature=0)),
                          slots=1, capacity=16)
ticket = server.submit([1, 2, 3], 4, key=0)
server.run()
print("served", ticket.result().host().tokens.tolist())
assert any(Path(jax.config.jax_compilation_cache_dir).glob("dew-program-*")), "no served program was kept"
# A real native Rime e-graph saturation + exact in-process HiGHS MILP solve inside the installed wheel.
import rime as _rime
from dew._rime import cost as _alg_cost, pricing as _alg_pricing, terms as _alg_terms
from dew._rime.algebra import TypedJobBuilder
from dew.algebra import extract as _alg_extract
from dew.nn.kernels import setting as _alg_setting
_closed = jax.make_jaxpr(lambda a, b, c, d: (a + b) + (c + d))(
    *(jax.ShapeDtypeStruct((16,), jnp.float32) for _ in range(4)))
_region = _alg_terms.region(_closed)
_target = _alg_setting.target("sm90")
_leaves, _params = _alg_cost.region_payload(_region, _target)
_builder = TypedJobBuilder()
_alg_pricing.emit_bundle(_builder, _region)
_outcome = _rime.native_algebra_saturate_and_extract(
    *_builder.build(), _region.equations, _region.depth, ["identities"], _target, "fused",
    _leaves, _params, exact=True, exact_step_budget=0,
    oracle_options=[("mip_rel_gap", 0.0), ("presolve", False)],
)
assert _outcome["verdict_telemetry"]["solved"] >= 1, _outcome["verdict_telemetry"]
_form, _levels, *_ = _alg_extract.resolve_native_outcome(_outcome)
assert _form is not None and float(_levels[0]["valued"]) > 0.0, _levels
print("milp solved", _outcome["verdict_telemetry"], "cost", float(_levels[0]["valued"]))
from dew._rime import facts as _rime_facts
_cal = _rime_facts.default_calibrator()
assert _cal.has_gbdt and _cal.gbdt_active_for("b200", "gemm"), _cal
print("calibrator loaded", _cal.global_count, "rows")
"""


def run(*command: str | Path, cwd: Path) -> None:
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, check=True)


def asked(*command: str | Path, cwd: Path) -> bool:
    """Whether what uv's `command` asks of the indexes resolves, and is fetched. uv ends 1 where it does not,
    and 2 where an index gave no answer (one answered 502), of a listing or of a file: that grades no wheel,
    and ends 75. Every index is read here."""
    print("+ uv pip", " ".join(map(str, command)), flush=True)
    ended = subprocess.run(["uv", "pip", *map(str, command)], cwd=cwd, stdout=subprocess.DEVNULL).returncode
    if ended == 2:
        sys.exit(75)
    return ended == 0


def requirements(wheel: Path) -> list[str]:
    """The requirements `wheel` installs with no extra on this machine (its Requires-Dist, as
    tools/check_distribution.py reads it, each marker evaluated with no extra named)."""
    return [line for line in check_distribution.requirements(wheel)
            if (marker := Requirement(line).marker) is None or marker.evaluate({"extra": ""})]


def resolves(wheel: Path) -> None:
    """`wheel`'s accelerator extras resolve from PyPI and `INDEXES`, and nothing of it from PyPI alone: an
    install there would run on a jax without Dew's fixes, which only Dew's index serves."""
    with tempfile.TemporaryDirectory(prefix="dew-wheel-") as scratch:
        root, target = Path(scratch), ("--python-version", f"{sys.version_info[0]}.{sys.version_info[1]}",
                                       "--python-platform", "x86_64-manylinux_2_31")
        for name, indexes in (("dewml", ()), *((f"dewml[{accelerator},quantization,profile]", FROM)
                                               for accelerator in ("cuda12", "cuda13", "tpu"))):
            (root / "asked.in").write_text(f"{name} @ {wheel.as_uri()}\n")
            if asked("compile", "--quiet", *target, *indexes, "asked.in", cwd=root) != bool(indexes):
                sys.exit(f"{name} {'does not resolve' if indexes else 'resolves from PyPI alone'}")


def smoke(wheel: Path, resolution: str) -> None:
    """`wheel` installed into an empty environment, its requirements as uv's `resolution` chooses them, and
    used (the module's doc)."""
    with tempfile.TemporaryDirectory(prefix="dew-wheel-") as scratch:
        root = Path(scratch)
        venv.create(root / "env", with_pip=True)
        python = root / "env" / "bin" / "python"
        # uv's lowest-direct lowers a project's own requirements, which a built wheel's are not to it: they
        # are named here as direct ones, read from the wheel's metadata, and the wheel goes in after.
        (root / "requirements.txt").write_text("\n".join(requirements(wheel)) + "\n")
        if not asked("install", "--quiet", "--python", python, "--resolution", resolution, *FROM,
                     "-r", "requirements.txt", cwd=root):
            sys.exit(f"{wheel.name}: its requirements do not install ({resolution})")
        run(python, "-m", "pip", "install", "--quiet", "--no-index", wheel, cwd=root)
        # What they resolved to, for the log.
        run("uv", "pip", "freeze", "--python", python, cwd=root)
        # find_spec locates the package without importing it, so a module
        # that does not compile fails at compileall, named.
        locate = ("import importlib.util, pathlib; "
                  "print(pathlib.Path(importlib.util.find_spec('dew').origin).parent)")
        package = subprocess.run([str(python), "-c", locate], cwd=root, check=True, capture_output=True,
                                 text=True).stdout.strip()
        run(python, "-m", "compileall", "-q", package, cwd=root)
        run(root / "env" / "bin" / "dew", "--help", cwd=root)
        run(python, "-c", TRAIN, root / "tokens", cwd=root)
    print(f"{wheel.name}: installs with its requirements at their {resolution}, compiles, runs `dew --help`, "
          "trains and serves")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    wheel = parser.parse_args().wheel.resolve()
    resolves(wheel)
    for resolution in ("highest", "lowest-direct"):
        smoke(wheel, resolution)


if __name__ == "__main__":
    sys.exit(main())
