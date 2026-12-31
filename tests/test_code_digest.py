"""The digest of a producer's code (`dew._code.code_digest`), which a kernel launch's stored verdict and
choice and a program's kept communicators key on (row 10743): an edit outside a store's code keeps its
records, one inside it computes them again, and a closure holding an import by a computed name no review
covers is keyed by the whole package."""

import abc
import dataclasses
import functools
import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
from process_support import REPO_ROOT, fresh


@pytest.fixture(autouse=True)
def read_from_the_files(monkeypatch):
    """The whole package's digest computed, where the suite's processes name theirs (`DEW_CODE_ID`)."""
    monkeypatch.delenv("DEW_CODE_ID", raising=False)


DIGESTS = """
import json, logging
logged = []


class Kept(logging.Handler):
    def emit(self, record):
        logged.append(record.getMessage())


logging.getLogger("dew._code").addHandler(Kept())
from dew._code import closure, code_digest, whole_digest
APART = ("dew._apart_package",)
print(json.dumps({name: code_digest(*roots) for name, roots in (
    ("certification", ("dew.nn.kernels.report",)), ("communicators", ("dew.communicators",)),
    ("pricing", ("dew._rime.pricing",)), ("reader", ("dew._reader",)),
    ("computed", ("dew._computed",)))}
    | {"whole": whole_digest(),
       "logged": logged, "sites": closure("dew._computed")[1],
       "through": code_digest("dew._apart_root"), "apart": code_digest("dew._apart_root", apart=APART),
       "apart_closure": sorted(closure("dew._apart_root", apart=APART)[0])}))
"""

STORES = """
import json

import jax.numpy as jnp

from dew._code import code_digest
from dew.nn.kernels import launch_names
from dew.nn.kernels.witnessed import Witnessed

op = Witnessed()
bound = op.bind(jnp.ones((8, 8), jnp.float32))
with launch_names.launching(op, bound, 1):
    named = launch_names.named("witnessed")

keys = {"lowering": launch_names.kernel_identity(named)}
assert None not in keys.values(), keys
print(json.dumps({**keys, "certification": code_digest("dew.nn.kernels.report")}))
"""
"""Identity of a held native lowering beside the certification digest."""
WITNESSED = """from dew.nn.kernels import tuning


class Witnessed(tuning.KernelOp):
    name = "witnessed"
    config_cls = int

    def _fwd(self, x, *, config, return_residuals=False):
        return x, None

    def _get_heuristics_config(self, ba):
        return 1
"""
READER = '''from typing import TYPE_CHECKING

from dew.nn.kernels import gpu_target

if TYPE_CHECKING:
    from dew import _unread
else:
    if TYPE_CHECKING:
        from dew import _unread
    else:
        from dew import _spare


def chunk_forms():
    from dew.nn.kernels.recurrence_forms import forms

    return forms, gpu_target, _spare
'''
"""A module whose imports are a lazy table's names (one a `dict.fromkeys` states, one read in a function)
and a nested `if TYPE_CHECKING:`'s live `else`."""

COMPUTED = '''from functools import lru_cache
from importlib import import_module as load
import sys as runtime

alias = runtime

@lru_cache(maxsize=len(alias.modules))
def cached():
    return alias.modules

def loaded(name):
    return load(name)
'''
"""A module importing by a computed name, through an alias of `import_module`."""


def _edited_run(script: str, tree: Path, tmp_path: Path, edits: tuple[Path, ...]) -> dict:
    """`script`'s printed JSON, run fresh over the copied package `tree` once each of `edits` has a line
    appended."""
    for path in edits:
        path.write_text(path.read_text() + "\n# edited\n")
    return fresh(script, source=tree, platforms="cpu", cache_dir=tmp_path / "xla",
                 variables={"XDG_CACHE_HOME": str(tmp_path)})


def test_a_stores_digest_follows_its_code_and_an_unreviewed_import_keys_the_whole_package(tmp_path):
    """An edit of Dew's code outside a store's (a trainer's), of a module only a `TYPE_CHECKING` block imports
    and of the release's version keeps every digest; one of a module imported by a lazy table's name, a
    function's own import or a nested guard's `else` changes the digest of the code importing it, one of a GPU
    family's template (`mosaic_sm90`) the certification's, and one of the cost model a region's pricing's,
    which a kernel's dispatch or a recurrence's chunk forms leave (row 16118). An edit
    of certification's code (`report`, the binaries it reads, the workers only it runs) or of the opt-in
    tuner's measuring (`tuning_run`) keeps a launch's stored derivation, its kernel's stored count and the
    identity its kept lowerings key on, which read its verdicts only as the refused configs their keys hold
    and its picks through their store alone (`pick_store`); one of the launch's code moves its derivation and
    lowerings, one of the counting its count. No
    store's code holds an unreviewed dynamic import (none is the whole package's; nothing logged). A digest
    taken apart from a package (`apart`) neither reads its lazy table nor keys a module its table re-exports
    from outside it, reached through it alone: an edit of either keeps it. A module
    importing by a computed name, through an alias of `import_module`, is the whole package's, its site
    logged."""
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    package = tree / "dew"
    (package / "_reader.py").write_text(READER)
    (package / "_computed.py").write_text(COMPUTED)
    for name in ("_unread.py", "_spare.py"):
        (package / name).write_text("")
    (package / "_apart_package").mkdir()
    (package / "_apart_package" / "__init__.py").write_text('_EXPORTS = {"helper": "dew._apart_target"}\n')
    (package / "_apart_target.py").write_text("def helper():\n    return 1\n")
    (package / "_apart_root.py").write_text("from dew._apart_package import helper\n")

    def digests(*edits: Path) -> dict:
        return _edited_run(DIGESTS, tree, tmp_path, edits)

    before = digests()
    assert before["computed"] == before["whole"]
    assert before["whole"] not in (before["certification"], before["communicators"], before["pricing"],
                                   before["reader"])
    assert len(before["logged"]) == 1
    assert set(before["sites"]) == {"dew._computed:loaded:name", "dew._computed:cached:alias.modules"}
    # A digest taken apart from a package reads neither its lazy table nor a module reached only through it.
    assert "dew._apart_root" in before["apart_closure"], before["apart_closure"]
    assert not {"dew._apart_package", "dew._apart_target"} & set(before["apart_closure"])
    kept = digests(package / "training" / "rungs.py", package / "_unread.py", package / "_version.py",
                   package / "_apart_target.py", package / "_apart_package" / "__init__.py")
    assert ({name for name in before if kept[name] != before[name]} - {"whole", "logged"}
            == {"computed", "through"}), kept
    for parts, read in {("_spare.py",): True, ("nn", "kernels", "recurrence_forms.py"): True,
                        ("nn", "kernels", "generation.py"): True, ("_rime", "pricing.py"): False,
                        ("_rime", "facts.py"): False}.items():
        now = digests(package.joinpath(*parts))
        assert (now["pricing"] == kept["pricing"]) == read, parts
        assert not read or now["reader"] != kept["reader"], parts
        kept = now
    now = digests(package / "nn" / "kernels" / "assembled.py")
    assert now["certification"] != kept["certification"] and now["pricing"] == kept["pricing"]
    kernels = package / "nn" / "kernels"
    (kernels / "witnessed.py").write_text(WITNESSED)
    stores = _edited_run(STORES, tree, tmp_path, ())
    certified = _edited_run(STORES, tree, tmp_path, (kernels / "tuning_run.py", *(
        kernels / name for name in ("report.py", "assembled.py", "lowering_workers.py"))))
    assert certified.pop("certification") != stores.pop("certification")
    assert certified == stores
    launched = _edited_run(STORES, tree, tmp_path, (kernels / "tuning.py",))
    assert launched["lowering"] != stores["lowering"]


READ = """
import json, os, sys
from pathlib import Path
from dew import _code
source = str(_code.SOURCE)
opened, listed, looked_at = set(), set(), set()
isfile = os.path.isfile
os.path.isfile = lambda path: looked_at.add(path) or isfile(path)


def heard(event, arguments):
    named = arguments[0] if arguments and isinstance(arguments[0], str) else None
    if named is None or not named.startswith(source):
        return
    if event == "open" and named.endswith(".py"):
        opened.add(str(Path(named).relative_to(source)))
    elif event in ("os.scandir", "os.listdir"):
        listed.add(named)


sys.addaudithook(heard)
_code.code_digest("dew.communicators")
held = _code.closure("dew.communicators")[0]
plain = {str(_code.SOURCE / _code._TREE[name].removesuffix(".py")) + "/" for name in held
         if not _code._TREE[name].endswith("__init__.py")}
print(json.dumps({"opened": sorted(opened), "listed": sorted(listed), "asked": len(looked_at),
                  "beneath": sorted(path for path in looked_at - {each + "__init__.py" for each in plain}
                                    if any(map(path.startswith, plain))),
                  "closure": sorted(_code._TREE[name] for name in held)}))
"""


def test_a_digest_reads_its_closures_files_alone(tmp_path):
    """A code digest reads the files of its closure alone, lists no directory of Dew's, and looks for no
    module beneath one that has no directory: a test of a record's code then reads, and so is keyed by, the
    code its record keys on (2026-11-23: a snapshot reading every file whole made each such test's CI key
    every file, and any edit ran 61% of the suite again)."""
    found = fresh(READ, platforms="cpu", cache_dir=tmp_path / "xla")
    assert found["opened"] and set(found["opened"]) <= set(found["closure"])
    assert found["listed"] == [] == found["beneath"] and found["asked"]


TREES_LEFT = """
import ast, gc, json
from dew._code import closure
closure("dew.nn.kernels.report")
gc.collect()
# A tree's own nodes, not the operator and context singletons every parse shares.
print(json.dumps(sum(isinstance(each, (ast.mod, ast.stmt, ast.expr)) for each in gc.get_objects())))
"""


def test_a_closure_holds_none_of_the_source_trees_its_walk_parsed():
    """A store's closure, its walk of Dew's source done, holds no syntax tree it parsed alive, in a fresh
    process: the walk keeps the imports it read of each module, not its tree, where a process held every
    module's (1.1M nodes of a cold recurrent step's 4.7M live objects, its full collection 3.9 s and its
    exit 18 s, row 8420)."""
    assert fresh(TREES_LEFT, platforms="cpu") == 0


def test_a_walk_reads_each_module_once_whatever_order_it_reaches_a_lazy_package_in():
    """Rows 21654 and 21660: a closure's walk reads and parses each module once where it reaches a lazy
    package (its `_EXPORTS` table) before a module that reads the package's table: its tree is held until
    its table is read, never let go with its imports and parsed again, so the number of modules a walk parses
    hangs on no order its traversal took (a set's, the process's hash seed: a `scoped_code` run and its root's
    alone parsed 194 and 195 modules); and let go once it is, the module the table names read past it."""
    from collections import Counter

    from dew._imports import Walk

    sources = {"pkg/__init__.py": b"import pkg.reader\n_EXPORTS = {'thing': 'pkg.made'}\n",
               "pkg/reader.py": b"from pkg import thing\n", "pkg/made.py": b"thing = 1\n"}
    files = {"pkg": "pkg/__init__.py", "pkg.reader": "pkg/reader.py", "pkg.made": "pkg/made.py"}
    reads, held = Counter(), []

    def read(module: str) -> bytes:
        reads[module] += 1
        if module == "pkg.made":
            held.append(walk._parsed.keys() & {"pkg"})
        return sources[files[module]]

    walk = Walk(files, read, packages=("pkg",))
    modules, _ = walk.closure("pkg")
    assert modules == set(files)
    assert reads == dict.fromkeys(files, 1), reads
    assert held == [set()], held


KERNELS = """
import json
from pathlib import Path
import dew.nn.kernels
from dew._code import REVIEWED, closure
root = Path(dew.nn.kernels.__file__).parent
parts = [("dew", "nn", "kernels", *path.relative_to(root).with_suffix("").parts)
         for path in root.rglob("*.py")]
modules = sorted(".".join(each).removesuffix(".__init__") for each in parts)
print(json.dumps({module: sorted(set(closure(module)[1]) - REVIEWED.keys()) for module in modules}))
"""


def test_every_kernel_modules_code_is_keyed_by_its_closure_no_import_site_unreviewed():
    """Every module of `dew.nn.kernels`, each a launch's op's possible home (`op_provenance`), holds in its
    closure no dynamic import site `REVIEWED` does not: a site added unreviewed keys a family's every launch
    by the whole package (train 1159's review F6: the recurrence family's closures reached the codec's and the
    checkpoint parts' sites, unreviewed, through short_conv's linear layer)."""
    found = fresh(KERNELS, platforms="cpu")
    assert found and not any(found.values()), {module: sites for module, sites in found.items() if sites}


KEPT = """
import json, logging, os
logged = []


class Kept(logging.Handler):
    def emit(self, record):
        logged.append(record.getMessage())


logging.getLogger("dew._cache").addHandler(Kept())
logging.getLogger("dew._code").addHandler(Kept())
from dew._code import code_digest
digest = code_digest("dew.communicators")
kept = os.environ["JAX_COMPILATION_CACHE_DIR"] + "/dew-code"
print(json.dumps({"digest": digest, "kept": sorted(os.listdir(kept)) if os.path.isdir(kept) else [],
                  "logged": logged}))
"""


OWN = {"DEW_CODE_DIR": ""}
"""A process keeping its closures beside its own compilation cache, whatever directory the run shares."""


KEPT_AGAIN = """
import json, sys
from dew._code import code_digest
print(json.dumps(code_digest("dew.communicators")))
"""


def test_a_kept_closure_is_walked_again_where_a_lookup_it_made_finds_another_file(tmp_path):
    """A kept closure is held to its walk's lookups as well as its modules' contents: a module added that a
    guarded import of the closure would now find (an absent name the walk looked up) walks it again, its
    module in the digest, while an edit beside the closure keeps it. A name it took of that module is looked
    for as a module of its own once the module has a directory."""
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    (tree / "dew" / "_guarded.py").write_text("try:\n    from dew._maybe import VALUE\nexcept ImportError:\n"
                                              "    VALUE = None\n")
    communicators = tree / "dew" / "communicators.py"
    communicators.write_text(communicators.read_text() + "\nfrom dew import _guarded\n")

    def digest() -> str:
        # Kept beside its own cache, not a directory the run shares (`DEW_CODE_DIR`): its tree is its own.
        return fresh(KEPT_AGAIN, source=tree, platforms="cpu", cache_dir=tmp_path / "xla", variables=OWN)

    first = digest()
    (tree / "dew" / "training" / "rungs.py").write_text((tree / "dew" / "training" / "rungs.py").read_text()
                                                        + "\n# edited\n")
    assert digest() == first
    (tree / "dew" / "_maybe.py").write_text("VALUE = 1\n")
    assert (second := digest()) != first
    (tree / "dew" / "_maybe.py").unlink()
    (tree / "dew" / "_maybe").mkdir()
    (tree / "dew" / "_maybe" / "__init__.py").write_text("")
    (tree / "dew" / "_maybe" / "VALUE.py").write_text("HELD = 1\n")
    assert (third := digest()) not in (first, second)
    (tree / "dew" / "_maybe" / "VALUE.py").write_text("HELD = 2\n")
    assert digest() != third


def test_a_closure_is_kept_beside_the_compilation_cache_and_an_unwritable_one_keeps_none(tmp_path):
    """A walked closure is kept beside the compilation cache the verdicts it keys live in (the directory
    JAX_COMPILATION_CACHE_DIR names), and a later start's digest is the same; a cache where it cannot be
    written (a file where its directory would be, refused whatever the process's user) keeps none, logs
    the miss and gives the same digest (row 11743: a read-only home raised before a prewarmed verdict was
    read)."""
    writable, refusing = tmp_path / "xla", tmp_path / "refusing"
    refusing.mkdir()
    (refusing / "dew-code").write_text("a file, no directory")
    first = fresh(KEPT, platforms="cpu", cache_dir=writable, variables=OWN)
    again = fresh(KEPT, platforms="cpu", cache_dir=writable, variables=OWN)
    refused = fresh(KEPT, platforms="cpu", cache_dir=refusing, variables=OWN)
    assert len(first["kept"]) == 1 and first["logged"] == [] and again == first
    assert refused["digest"] == first["digest"]
    assert len(refused["logged"]) == 1, refused
    assert [path.name for path in refusing.iterdir()] == ["dew-code"], refused
    assert (refusing / "dew-code").read_text() == "a file, no directory", refused


SHARED = """
import json, os, sys
import dew._code


def walked(*roots):
    raise AssertionError(f"walked {roots}")


opened = []


def heard(event, arguments):
    shared = os.environ.get("DEW_CODE_DIR")
    # A record read (a write's temporary is no read).
    if (event == "open" and shared and isinstance(arguments[0], str) and arguments[0].startswith(shared)
            and "r" in (arguments[1] or "")):
        opened.append(arguments[0])


if sys.argv[1] == "read":
    dew._code.closure = walked
sys.addaudithook(heard)
mine = os.environ["JAX_COMPILATION_CACHE_DIR"] + "/dew-code"
print(json.dumps({"digest": dew._code.code_digest("dew.communicators"),
                  "own": sorted(os.listdir(mine)) if os.path.isdir(mine) else [], "opened": len(opened)}))
"""


def test_closures_of_two_trees_kept_in_one_directory_each_serve_their_own(tmp_path):
    """Two trees whose closures differ (a module of the closure edited, as two commits run side by side)
    keep their closures in one shared directory side by side, and a start of the first after the second's
    and after many other commits' records reaches its own digest reading two of them alone (the newest, and
    the largest to seed its walk), keeping and touching none (each record's modification time its
    publication's): every record read until one held decoded thousands in a cold start."""
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    communicators = tree / "dew" / "communicators.py"
    written = communicators.read_text()
    shared = {"DEW_CODE_DIR": str(tmp_path / "shared")}

    def run(mode: str) -> dict:
        return fresh(SHARED, mode, source=tree, platforms="cpu", cache_dir=tmp_path / mode, variables=shared)

    first = run("walk")
    first_file = next((tmp_path / "shared").iterdir())
    communicators.write_text(written + "\n# another commit's edit\n")
    other = run("walk")
    communicators.write_text(written)
    kept = sorted((tmp_path / "shared").iterdir())
    assert len(kept) == 2 and other["digest"] != first["digest"]
    # Other commits' closures of the same root published since, each a record of its own name.
    named = kept[0].name.rsplit("-", 1)[0]
    for each in range(64):
        record = tmp_path / "shared" / f"{named}-{each:016x}"
        record.write_text(json.dumps({"roots": ["dew.communicators"]}))
    published = {path.name: path.stat().st_mtime_ns for path in (tmp_path / "shared").iterdir()}
    again = run("seeded")
    assert again["digest"] == first["digest"] and again["opened"] <= 3, again
    assert {path.name: path.stat().st_mtime_ns for path in (tmp_path / "shared").iterdir()} == published
    # Damage the older tree's canonical file while preserving its older mtime so the other tree and newer
    # records stay newest: a start of the first tree must still validate and atomically replace it.
    import os

    first_mtime = first_file.stat().st_mtime_ns
    first_file.write_text("{damaged")
    os.utime(first_file, ns=(first_mtime, first_mtime))
    assert max((tmp_path / "shared").iterdir(), key=lambda p: p.stat().st_mtime_ns) != first_file
    healed = run("seeded")
    assert healed["digest"] == first["digest"]
    assert json.loads(first_file.read_text())["roots"] == ["dew.communicators"]


def test_a_closure_kept_in_the_shared_directory_serves_a_process_of_another_cache(tmp_path):
    """A closure walked with `DEW_CODE_DIR` set is kept there, not beside the process's own compilation
    cache, and a process of another cache reads it there, walking nothing, to the same digest."""
    shared = {"DEW_CODE_DIR": str(tmp_path / "shared")}
    first = fresh(SHARED, "walk", platforms="cpu", cache_dir=tmp_path / "one", variables=shared)
    second = fresh(SHARED, "read", platforms="cpu", cache_dir=tmp_path / "two", variables=shared)
    assert len(list((tmp_path / "shared").iterdir())) == 1 and first["own"] == second["own"] == []
    assert second["digest"] == first["digest"]


WHOLE = """
import importlib, json
from dew._code import code_digest, whole_digest
importlib.import_module("dew.extra-name")
import dew.shadowed
print(json.dumps([whole_digest(), code_digest("dew.extra-name")]))
"""


def test_the_whole_packages_digest_reads_a_file_whose_name_is_no_identifier(tmp_path):
    """The whole package's digest reads every Python file of Dew's, one whose name no import statement can
    state among them, which importlib loads by its name (`dew/extra-name.py`), whose own digest names it
    too; and a module file a package of its name shadows, imported, keys a digest every start computes
    alike (row 3944's review: the shadowed file read as a module imported from another file). A run that
    names the code itself (`DEW_CODE_ID`) keys it by that name, whatever the files hold."""
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    (tree / "dew" / "extra-name.py").write_text("VALUE = 1\n")
    (tree / "dew" / "shadowed").mkdir()
    (tree / "dew" / "shadowed" / "__init__.py").write_text("VALUE = 1\n")
    (tree / "dew" / "shadowed.py").write_text("VALUE = 2\n")
    first = fresh(WHOLE, source=tree, platforms="cpu")
    assert fresh(WHOLE, source=tree, platforms="cpu") == first
    (tree / "dew" / "extra-name.py").write_text("VALUE = 2\n")
    again = fresh(WHOLE, source=tree, platforms="cpu")
    assert again[0] != first[0] and again[1] != first[1]
    named = [fresh(WHOLE, source=tree, platforms="cpu", variables={"DEW_CODE_ID": name})[0] for name in "aab"]
    assert named[0] == named[1] != named[2] and named[0] != again[0]


def test_a_slotted_instance_of_a_class_of_dews_is_walked_by_its_slots():
    """A value of a class of Dew's that declares slots and so holds no `__dict__` (`dew._cache.Same`) is
    walked by its slots (`dew._code.provenance`): a function it holds is code no class states, all of Dew's,
    and a value of Dew's it holds is its class's (row 13015's train: a run's rung key raised reading its
    `__dict__`)."""
    from dew._cache import Same
    from dew._code import provenance

    assert provenance([Same(Same(1))]) == {"dew._cache"} and provenance([Same(lambda: None)]) is None


RUNG_CODE = """
import dataclasses
import json

import jax
import optax

from dew._code import whole_digest
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.objectives.residuals import Residuals
from dew.objectives.supervised import Supervised
from dew.optim import Adam, OptimConfig, Optax
from dew._stated import Unestablished
from dew.training import Trainer
from dew.training.rungs import _code
from user_rung import (
    computed,
    helped,
    helped_by_default,
    helped_held,
    through_module,
    through_module_by_default,
    through_module_held,
)


class Fitted(Residuals):
    def fresh_variables(self, key, held):
        return {"params": {"p": 0.0}}

    def residuals(self, variables, batch, step):
        return batch["x"] - variables["params"]["p"]


model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=1, mlp_features=8,
                          max_seq_len=8)
lm = LMObjective(model, 4)
configured = Trainer(lm, OptimConfig(optimizer=Adam(), lr=1e-3), key=jax.random.key(0))._settings()
handed = Trainer(lm, optax.sgd(1e-2), key=jax.random.key(0))._settings()
criterion = Supervised(model, lambda outputs, batch: outputs.sum(), inputs="text")
def factory(learning_rate) -> optax.GradientTransformation:
    return optax.sgd(learning_rate)


elsewhere = OptimConfig(optimizer=Optax(path="__main__:factory"), lr=1e-3)
pathed = dataclasses.replace(configured, optimizer_source=elsewhere)
whole = [whole_digest()]


def keyed(settings, modules, step=None):
    try:
        return "whole" if _code(settings, modules, step) == whole else "scoped"
    except Unestablished:
        return "unestablished"


print(json.dumps({"lm": _code(configured, lm.program_key(), None),
                  "helped": _code(configured, lm.program_key(), helped),
                  "held": [_code(configured, lm.program_key(), step)
                           for step in (helped_held, helped_by_default)],
                  "steps": [keyed(configured, lm.program_key(), step)
                            for step in (computed, through_module, through_module_held,
                                         through_module_by_default)],
                  "opaque": [keyed(handed, lm.program_key()), keyed(pathed, lm.program_key()),
                             keyed(dataclasses.replace(configured, objective=Fitted()), ()),
                             keyed(dataclasses.replace(configured, objective=criterion), ())]}))
"""


USER_STEPS = """
import dew._rung_computed as computing
import dew._rung_helper as helpers
import user_rung_more


def helped(*arguments):
    return helpers.helper(*arguments)


def computed(*arguments):
    return computing.helper(*arguments)


def through_module(*arguments):
    return user_rung_more.helper(*arguments)


def _closing(held):
    def step(*arguments):
        return held.helper(*arguments)
    return step


helped_held = _closing(helpers)
through_module_held = _closing(user_rung_more)


def helped_by_default(*arguments, held=helpers):
    return held.helper(*arguments)


def through_module_by_default(*arguments, held=user_rung_more):
    return held.helper(*arguments)
"""
"""A user's custom steps, each calling through a module alias: a helper of Dew's, one of Dew's that imports by
a computed name, and one of the user's own; read as a global, and a helper of Dew's or the user's held in a
closure's cell or as a default."""


def test_a_rung_records_code_is_its_step_its_objective_and_its_models_and_none_else(tmp_path):
    """A rung record keys on the code that builds its step (`dew.training.rungs._code`), not every file of
    Dew's, as the compiler hands it the run's settings: a file no step's code imports leaves an LM's whose
    optimizer is a config alike, and its model's module moves it. An optimizer handed in as a transformation
    and one of Dew's objectives holding a user's criterion key on the code they run (`dew._code.reached`:
    Optax's and the user's own, their release and their identity's); a factory an import path names outside
    Optax that is the user's, and a user's objective class with no source to state, keep no record
    (Unestablished), never keyed on every file (train 1598: 1,823 rows ran again for one kernel's edit;
    at 794 files, 22% of the suite's rows). A user's
    step keys on what the modules it reads run, a global's or one its closure's cell or a default holds (rows
    15198, 15210): a helper of Dew's it calls through a module's alias, whose edit moves it; and it keeps no
    record where one calls a module of the user's, whose calls nothing ties, or a module of Dew's importing
    by a computed name, which no closure bounds (never all of
    Dew's)."""
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    package = tree / "dew"
    (package / "_rung_helper.py").write_text("def helper(x):\n    return x\n")
    (package / "_rung_computed.py").write_text(
        "import importlib\n\n\ndef helper(name):\n    return importlib.import_module(name)\n")
    (tree / "user_rung_more.py").write_text("def helper(x):\n    return x\n")
    (tree / "user_rung.py").write_text(USER_STEPS)

    def codes(*edits: Path) -> dict:
        return _edited_run(RUNG_CODE, tree, tmp_path, edits)

    (package / "_spare_rung.py").write_text("")
    before = codes()
    assert before["opaque"] == ["scoped", "unestablished", "unestablished", "scoped"]
    assert before["steps"] == ["unestablished"] * 4
    # A file no step imports and a helper only the user's steps call: the helped steps' codes move alone.
    helped = codes(package / "_spare_rung.py", package / "_rung_helper.py")
    assert {name for name in before if helped[name] != before[name]} == {"helped", "held"}, helped
    assert all(after != earlier for after, earlier in zip(helped["held"], before["held"], strict=True))
    model = codes(package / "nn" / "backbones" / "causal_transformer.py")
    assert model["lm"] != before["lm"]


def test_a_quantized_models_code_is_the_class_it_wraps_and_its_spec():
    """A model `Quantization.apply` made, an instance of Qwix's subclass of its class (a wrapper's class,
    `dew.registry.WrapperClass`), runs the class it wraps under its spec: the code a step running it reads
    is that class's module and the spec's (`dew._code.reached`), none of it unread, so its run keeps its
    rung record (an int8 training step's recorded plan read none: the Qwix class's code read as nothing it
    holds states)."""
    from dew._code import reached
    from dew.quantization import Quantization
    from dew.registry import models

    plain = models.build("causal_transformer", vocab_size=32, emb_features=16, num_layers=1, num_heads=2,
                         mlp_features=32, max_seq_len=8)
    modules, unread = reached([Quantization(patterns=(".*_proj",)).apply(plain)])
    assert not unread, unread
    assert {type(plain).__module__, "dew.quantization"} <= modules, sorted(modules)


def test_two_quantized_classes_of_one_model_are_never_stated_alike():
    """Qwix's quantized class of a model carries its model's module and name, its provider and rules its
    own: two of one model under different patterns are never stated alike (`dew._stated.stated` refuses
    each, a class its module's name holds another class under), so no check hands one served decoder's
    compiled arm to the other's quantization (test_memory_composition's served memory, whose projections
    case ran the moving case's arm and refused its stored projections)."""
    from dew._stated import Unestablished, stated
    from dew.quantization import Quantization
    from dew.registry import models

    plain = models.build("causal_transformer", vocab_size=32, emb_features=16, num_layers=1, num_heads=2,
                         mlp_features=32, max_seq_len=8)
    statements = []
    for patterns in ((".*_proj",), (".*mlp.*",)):
        quantized = Quantization(patterns=patterns).apply(plain)
        try:
            statements.append(stated(quantized, "a quantized model"))
        except Unestablished:
            statements.append(None)
    assert statements[0] is None or statements[0] != statements[1], statements


@dataclasses.dataclass
class _Table:
    """A record that reads as a mapping of its rows, once it is registered as one."""

    rows: tuple[tuple[str, int], ...]
    read: int = 0

    def items(self) -> tuple[tuple[str, int], ...]:
        return self.rows


def test_a_value_is_stated_as_its_class_stands_then():
    """What states a value is read of its class at each statement: a dataclass is stated by its fields until
    it is registered as a mapping, and by its entries from then on, though its fields stated it before."""
    import jax

    from dew._stated import stated

    table = _Table((("a", 1), ("b", 2)))
    # A partial's callable is metadata of the JAX tree. Its bound receiver must be
    # restated even when the pytree leaves and their structure are unchanged.
    tree = jax.tree.structure((None, [0], {"rows": jax.tree_util.Partial(table.items)}))

    def told(read: int):
        table.read = read
        return stated(table, "a table"), stated(tree, "a tree reading the table")

    fields = told(0)
    assert fields == told(0)
    changed = told(1)
    abc.ABCMeta.register(Mapping, _Table)
    entries = told(0)
    assert entries == told(1)
    for initial, updated, registered in zip(fields, changed, entries, strict=True):
        assert initial != updated and initial != registered


def test_a_deep_graph_of_shared_values_is_stated_once_a_value_and_written_once_a_part():
    """A closure 40 levels deep whose every level reads the level below through two cells, a list 40 levels
    deep holding the level below twice, and that list's ladder closed back on its root, each 2**40 paths, are
    stated in one walk of their values and written as long as their distinct parts
    (`dew._canonical.canonical`): alike again, alike for a part shared and for equal copies of it, another
    where the deepest value differs, never a literal for a reference; a list holding itself and a function
    calling itself are stated too, alike where they unfold alike (a 40-layer model's step, whose every
    layer's closures read the same shared values, walked each path apart and filled its host's memory before
    any compile). A graph of one long cycle is written in proportion to its length, each of its parts told
    from the others and each cycle from one closed otherwise, whatever order its parts were made in; a tree
    of a hundred levels that each hold the last one twice visits a few values a level; a chain is stated
    past Python's recursion limit; and a mapping's and a set's observed orders are part of it."""
    import copy
    import json

    from dew._stated import stated, stated_with_stats

    def levels(scale: float):
        def bottom(x):
            return x * scale

        read = bottom
        for _ in range(40):
            def level(x, left=None, right=None):
                return left(x) + right(x)

            read = functools.partial(level, left=read, right=read)
        return read

    def nested(leaf, closed: bool = False):
        root: list = [leaf]
        held = root
        for _ in range(40):
            held = [held, held]
        if closed:
            root.append(held)
        return held

    def written(value) -> str:
        return json.dumps(stated(value, "a deep graph"), sort_keys=True)

    deep = written(levels(2.0))
    assert len(deep) < 100_000, len(deep)
    assert written(levels(2.0)) == deep and written(levels(3.0)) != deep
    for closed in (False, True):
        shared = written(nested("leaf", closed))
        assert len(shared) < 100_000, len(shared)
        assert written(nested("leaf", closed)) == shared != written(nested("other", closed))
    assert written(nested("leaf", closed=True)) != written(nested("leaf"))
    leaf = ["leaf", 1.5]
    assert written([leaf, leaf]) == written([copy.deepcopy(leaf), copy.deepcopy(leaf)])

    looped: list = [1]
    looped.append(looped)

    def countdown(n):
        return 0 if n == 0 else countdown(n - 1)

    assert written(looped) == written(looped) != written([1, [1]])
    assert written(countdown) == written(countdown)
    # Rime `CanonSession` v4 preserves exact cyclic topology (no bisimulation quotient collision) while
    # staying O(V + E + B); a literal ("same", 1) is never confused with a reference.
    itself: list = []
    itself.append(itself)
    assert written(itself) != written([itself])
    twice: list = []
    twice.extend((twice, twice))
    beside: list = []
    beside.extend((beside, twice))
    assert written(twice) != written(beside) and written(twice) != written(itself)
    assert written(((), ())) != written(((), ("same", 1)))

    def ladder(rungs: int, flipped: int | None = None) -> dict:
        # Rungs of two arms each onto the next, the last back to the first: one cycle through them all.
        held: list[dict] = [{} for _ in range(rungs)]
        for place, rung in enumerate(held):
            names = ("other", "left") if place == flipped else ("left", "right")
            rung["arms"] = [{"arm": f"{name}:{place}", "next": held[(place + 1) % rungs]} for name in names]
        return held[0]

    lengths = [stated_with_stats(ladder(rungs), "a cycle")[1]["encoded_bytes"] for rungs in (50, 200)]
    assert lengths[1] < 5 * lengths[0], lengths
    assert written(ladder(64)) == written(ladder(64)) != written(ladder(64, flipped=37))

    def circulant(step: int, made: tuple[int, ...]) -> list:
        # Four lists, each holding the next and the one `step` on, made in the order `made`.
        held = {place: [] for place in made}
        for place, each in held.items():
            each.extend((held[(place + 1) % 4], held[(place + step) % 4]))
        return held[0]

    assert (written(circulant(2, (0, 1, 2, 3))) == written(circulant(2, (3, 1, 0, 2)))
            != written(circulant(3, (0, 1, 2, 3))) == written(circulant(3, (2, 0, 3, 1))))
    pairs: object = "leaf"
    for level in range(100):
        pairs = (level, pairs, pairs)
    assert stated_with_stats(pairs, "a tree of 2**100 paths")[1]["nodes_visited"] < 1_000
    chain: list = []
    for link in range(3_000):
        chain = [link, chain]
    assert written(chain) != written([0, chain])
    assert written({"a": 1, "b": 2}) != written({"b": 2, "a": 1})
    alike = 1 + sys.hash_info.modulus  # of 1's hash, so a set keeps the order the two came in
    ones, others = (1, alike), (alike, 1)
    assert set(ones) == set(others) and written(set(ones)) != written(set(others))

    from dew.data.plan import by_content, structured

    assert structured(((), ())) != structured(((), ("same", 1)))
    assert by_content(((), ())) and by_content(((), ("same", 1)))

DISTRIBUTED = """
import importlib.metadata, json, sys

sys.path[:0] = sys.argv[1:]
from dew import _sources


def parsed():
    return sum("inferred" in vars(installed) for installed in _sources._declarations())


asked = {}
for name in ("dew_witness_package", "dew_inferred", "dew_zipped"):
    before = parsed()
    asked[name] = [sorted(_sources.owners(name)), parsed() - before]
mapped = importlib.metadata.packages_distributions()
apart = sorted(name for name in mapped if sorted(_sources.owners(name)) != sorted(mapped[name]))
print(json.dumps({"asked": asked, "apart": apart}))
"""
"""A fresh process's distributions of the witness's packages (`_sources.owners`), the entries `sys.argv[1:]`
searched first, with how many distributions' file lists each parsed (`_Installed.inferred`), and the
packages of the whole install whose distributions it reads otherwise than
`importlib.metadata.packages_distributions` maps them."""


def test_a_packages_distributions_are_read_for_it_alone_as_importlib_maps_them(tmp_path):
    """The distributions a top-level package belongs to (`_sources.owners`) are read for that package alone,
    as `importlib.metadata.packages_distributions` maps them, every package of the install alike: a declared
    package (top_level.txt) parses no distribution's file list, and one inferred from its files parses the
    list of the distribution whose list names it and no other's, where mapping every package parsed every
    distribution's list (5.4 s of a process's first statement, row 15542). An archive's distribution on the
    path counts as a directory's."""
    import zipfile

    site, archive = tmp_path / "site", tmp_path / "zipped.zip"
    declared = site / "witness-declared-1.0.dist-info"
    declared.mkdir(parents=True)
    (declared / "METADATA").write_text("Metadata-Version: 2.1\nName: witness-declared\nVersion: 1.0\n")
    (declared / "top_level.txt").write_text("dew_witness_package\n")
    inferred = site / "witness-inferred-1.0.dist-info"
    inferred.mkdir()
    (inferred / "METADATA").write_text("Metadata-Version: 2.1\nName: witness-inferred\nVersion: 1.0\n")
    (inferred / "RECORD").write_text(
        "dew_inferred/__init__.py,,\nwitness_inferred-1.0.dist-info/METADATA,,\n")
    # A distribution's files are those its list names that exist (`Distribution.files`).
    (site / "dew_inferred").mkdir()
    (site / "dew_inferred" / "__init__.py").write_text("")
    with zipfile.ZipFile(archive, "w") as written:
        written.writestr("zipped-1.0.dist-info/METADATA",
                         "Metadata-Version: 2.1\nName: zipped\nVersion: 1.0\n")
        written.writestr("zipped-1.0.dist-info/top_level.txt", "dew_zipped\n")
    found = fresh(DISTRIBUTED, str(site), str(archive))
    assert found == {"asked": {"dew_witness_package": [["witness-declared"], 0],
                               "dew_inferred": [["witness-inferred"], 1], "dew_zipped": [["zipped"], 0]},
                     "apart": []}, found


SEEDED = """
import ast, json, sys
from pathlib import Path
from dew import _code

parsed = []
opened = set()
_orig_parse = ast.parse


def spy_parse(source, filename="<unknown>", *args, **kwargs):
    parsed.append(str(filename))
    return _orig_parse(source, filename, *args, **kwargs)


ast.parse = spy_parse
source_root = str(_code.SOURCE)


def heard(event, arguments):
    named = arguments[0] if arguments and isinstance(arguments[0], str) else None
    if named is not None and named.startswith(source_root) and event == "open" and named.endswith(".py"):
        opened.add(str(Path(named).relative_to(source_root)))


sys.addaudithook(heard)
root = sys.argv[1]
digest = _code.code_digest(root)
modules = sorted(_code._TREE[name] for name in _code.closure(root)[0])
print(json.dumps({"digest": digest, "parsed": sorted(parsed), "opened": sorted(opened),
                  "closure": modules}))
"""


def test_an_edited_closure_reuses_unchanged_modules_and_rewalks_what_changed(tmp_path):
    """When one module in a kept closure changes, or a second root shares the same `DEW_CODE_DIR`,
    `dew._code.code_digest` lazily reuses every unchanged module's cached summary from the kept record
    without re-parsing it or opening files outside the active closure; editing a module, editing a lazy
    package's `_EXPORTS` table, or turning a regular `.py` module into a package invalidates the affected
    modules and updates the closure and digest (including modules with non-ASCII docstrings and `if
    TYPE_CHECKING:` guards)."""
    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    pkg = tree / "dew"
    (pkg / "_seed_pkg").mkdir()
    (pkg / "_seed_pkg" / "__init__.py").write_text(
        'from dew._exports import lookup\n'
        '_EXPORTS = {"thing": "dew._seed_target_a"}\n'
        '__getattr__ = lookup(__name__, _EXPORTS)\n'
    )
    (pkg / "_seed_target_a.py").write_text('"""Target A — ×."""\nA = 1\n')
    (pkg / "_seed_target_b.py").write_text('"""Target B — ×."""\nB = 2\n')
    (pkg / "_seed_leaf.py").write_text('"""Leaf — ×."""\nVALUE = 1\n')
    (pkg / "_seed_mid.py").write_text(
        '"""Mid — ×."""\n'
        'from typing import TYPE_CHECKING\n'
        'from dew import _seed_leaf\n'
        'if TYPE_CHECKING:\n'
        '    from dew import _seed_target_b\n'
        'def read():\n'
        '    return _seed_leaf.sub\n'
    )
    (pkg / "_seed_root.py").write_text(
        '"""Root — ×."""\n'
        'from dew import _seed_mid\n'
        'from dew._seed_pkg import thing\n'
    )
    shared = {"DEW_CODE_DIR": str(tmp_path / "shared")}

    def run(root: str) -> dict:
        return fresh(SEEDED, root, source=tree, platforms="cpu", cache_dir=tmp_path / "xla",
                     variables=shared)

    first = run("dew._seed_root")
    assert "dew/_seed_target_a.py" in first["closure"]
    assert "dew/_seed_target_b.py" not in first["closure"]

    # 1. Editing one leaf re-parses only that leaf and reuses every unchanged module.
    (pkg / "_seed_leaf.py").write_text('"""Leaf — ×."""\nVALUE = 2\n')
    leaf_edit = run("dew._seed_root")
    assert leaf_edit["digest"] != first["digest"]
    assert leaf_edit["parsed"] == ["dew/_seed_leaf.py"], leaf_edit["parsed"]

    # 2. Editing a lazy package's `_EXPORTS` invalidates its consumer and pulls the new target.
    (pkg / "_seed_pkg" / "__init__.py").write_text(
        'from dew._exports import lookup\n'
        '_EXPORTS = {"thing": "dew._seed_target_b"}\n'
        '__getattr__ = lookup(__name__, _EXPORTS)\n'
    )
    table_edit = run("dew._seed_root")
    assert table_edit["digest"] != leaf_edit["digest"]
    assert "dew/_seed_target_b.py" in table_edit["closure"]
    assert "dew/_seed_target_a.py" not in table_edit["closure"]
    assert "dew/_seed_leaf.py" not in table_edit["parsed"]
    assert "dew/_seed_mid.py" not in table_edit["parsed"]

    # 3. Another root sharing `DEW_CODE_DIR` reuses cached summaries with 0 parses and opens nothing outside.
    mid = run("dew._seed_mid")
    assert mid["parsed"] == [], mid["parsed"]
    assert "dew/_seed_root.py" not in mid["opened"]
    assert "dew/_seed_target_b.py" not in mid["opened"]
    assert set(mid["opened"]) - {"dew/_imports.py"} <= set(mid["closure"])

    # 4. Converting a regular `.py` module into a package re-walks its importer and discovers submodules.
    (pkg / "_seed_leaf.py").unlink()
    (pkg / "_seed_leaf").mkdir()
    (pkg / "_seed_leaf" / "__init__.py").write_text('"""Leaf package."""\n')
    (pkg / "_seed_leaf" / "sub.py").write_text('VALUE = 3\n')
    as_pkg = run("dew._seed_mid")
    assert as_pkg["digest"] != mid["digest"]
    assert "dew/_seed_leaf/sub.py" in as_pkg["closure"]

    # 5. A non-UTF-8 coding cookie (UTF-7, LF or bare CR line 2) hiding `__import__` is never skipped.
    (pkg / "_seed_utf7.py").write_bytes(
        b'# -*- coding: utf-7 -*-\n'
        b'+AF8AXw-import+AF8AXw-("dew._seed_target_a")\n'
    )
    utf7 = run("dew._seed_utf7")
    assert "dew/_seed_target_a.py" in utf7["closure"], utf7["closure"]
    (pkg / "_seed_utf7_cr.py").write_bytes(
        b'\r# -*- coding: utf-7 -*-\r'
        b'+AF8AXw-import+AF8AXw-("dew._seed_target_a")\r'
    )
    utf7_cr = run("dew._seed_utf7_cr")
    assert "dew/_seed_target_a.py" in utf7_cr["closure"], utf7_cr["closure"]

    # 6. A `.py` file with a sibling child directory (`__path__` shim) still resolves its child module.
    (pkg / "_seed_shim.py").write_text('__path__ = ["_seed_shim"]\n')
    (pkg / "_seed_shim").mkdir()
    (pkg / "_seed_shim" / "child.py").write_text("CHILD = 1\n")
    (pkg / "_seed_shim_user.py").write_text(
        "from dew import _seed_shim\n"
        "def read():\n"
        "    return _seed_shim.child\n"
    )
    shim_before = run("dew._seed_shim_user")
    assert "dew/_seed_shim/child.py" in shim_before["closure"], shim_before["closure"]
    (pkg / "_seed_shim" / "child.py").write_text("CHILD = 2\n")
    shim_after = run("dew._seed_shim_user")
    assert shim_after["digest"] != shim_before["digest"]


SCOPED_REUSE = """
import ast, json, os, sys
from dew import _code

opened_cache = []
opened_writes = []
parsed_count = [0]
orig_parse = ast.parse


def counted_parse(*args, **kwargs):
    parsed_count[0] += 1
    return orig_parse(*args, **kwargs)


ast.parse = counted_parse


def heard(event, arguments):
    shared = os.environ.get("DEW_CODE_DIR")
    active = os.path.realpath(shared or os.path.join(os.environ["JAX_COMPILATION_CACHE_DIR"], "dew-code"))
    if (event == "open" and shared and isinstance(arguments[0], str)
            and arguments[0].startswith(shared) and "r" in (arguments[1] or "")):
        opened_cache.append(arguments[0])
    if event == "open" and isinstance(arguments[0], str):
        path_real = os.path.realpath(arguments[0])
        if path_real == active or path_real.startswith(active + os.sep):
            mode_arg, flags = arguments[1], arguments[2]
            writing = (
                (isinstance(mode_arg, str) and any(ch in mode_arg for ch in ("w", "a", "x", "+")))
                or (isinstance(flags, int)
                    and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
            )
            if writing:
                opened_writes.append(arguments[0])


sys.addaudithook(heard)
mode = sys.argv[1]
if mode == "multi":
    outer = _code.code_digest(sys.argv[2], sys.argv[3])
    subset = _code.scoped_digest(sys.argv[2])
    print(json.dumps({"outer": outer, "subset": subset, "opened_cache": len(opened_cache),
                      "parsed": parsed_count[0], "writes": len(opened_writes)}))
elif mode == "repair":
    root, subset, target, payload = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    outer = _code.code_digest(root)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(payload)
    repaired = _code.scoped_digest(subset)
    print(json.dumps({"outer": outer, "subset": repaired, "parsed": parsed_count[0],
                      "writes": len(opened_writes)}))
else:
    root = sys.argv[2]
    subsets = sys.argv[3:]
    digests = _code.scoped_code(root, subsets) if subsets else [_code.scoped_digest(root)]
    parsed_scoped = parsed_count[0]
    apart_digest = _code.code_digest(root, apart=(subsets[0],)) if subsets else None
    print(json.dumps({"digests": digests, "apart": apart_digest, "opened_cache": len(opened_cache),
                      "parsed": parsed_count[0], "parsed_scoped": parsed_scoped,
                      "writes": len(opened_writes)}))
"""


def test_scoped_code_reuses_superset_closure_in_memory_cold_and_warm(tmp_path):
    """`scoped_code` reuses in-process parsed summaries from the first root's closure for all subset
    modules on cold start without re-parsing ASTs, publishes every subset closure record so a resumed
    process (with `DEW_CODE_DIR` unset) parses zero ASTs and performs zero writes/atomic overwrites,
    matches independent `scoped_digest` runs bit-for-bit, keeps `apart` exclusions distinct, and never
    hydrates unverified entries into `_WALK` from a `_sound` disk hit."""
    root, subsets = "dew.communicators", ("dew._coordination", "dew._waits")
    run_cache = tmp_path / "run-cache"
    cold = fresh(SCOPED_REUSE, "scoped", root, *subsets, platforms="cpu", cache_dir=run_cache,
                 variables={"DEW_CODE_DIR": ""})
    root_only = fresh(SCOPED_REUSE, "scoped", root, platforms="cpu", cache_dir=tmp_path / "root-only",
                      variables={"DEW_CODE_DIR": ""})
    assert cold["parsed_scoped"] == root_only["parsed_scoped"], (
        cold["parsed_scoped"], root_only["parsed_scoped"])
    assert cold["apart"] != cold["digests"][0]
    code_dir = run_cache / "dew-code"
    snap_after_run1 = sorted(
        (path.name, path.stat().st_ino, path.stat().st_mtime_ns) for path in code_dir.iterdir()
    )
    assert len(snap_after_run1) == 1 + len(subsets) + 1, snap_after_run1

    # Resumed process against the same per-run cache directory (`DEW_CODE_DIR` unset): hits every
    # closure record on disk, parses zero ASTs, and performs zero writes or atomic overwrites.
    resumed = fresh(SCOPED_REUSE, "scoped", root, *subsets, platforms="cpu", cache_dir=run_cache,
                    variables={"DEW_CODE_DIR": ""})
    assert resumed["digests"] == cold["digests"]
    assert resumed["apart"] == cold["apart"]
    assert resumed["parsed"] == 0 and resumed["writes"] == 0, resumed
    assert sorted(
        (path.name, path.stat().st_ino, path.stat().st_mtime_ns) for path in code_dir.iterdir()
    ) == snap_after_run1

    for index, subset in enumerate(subsets, start=1):
        solo = fresh(SCOPED_REUSE, "scoped", subset, platforms="cpu", cache_dir=tmp_path / f"solo-{index}",
                     variables={"DEW_CODE_DIR": str(tmp_path / f"solo-code-{index}")})
        assert cold["digests"][index] == solo["digests"][0]
    _check_masked_and_incomplete_records(tmp_path, root, cold, run_cache)


def _check_masked_and_incomplete_records(tmp_path, root: str, cold: dict, run_cache) -> None:
    """Verify masked-edge cross-root shared records (with no exact solo file, both in-place tampered and
    renamed to match `_record_own`) and an incomplete exact disk record beside a verified in-process walk."""
    import hashlib

    # 1. Masked-edge cross-root shared record WITHOUT an exact solo `_coordination` file:
    # drop `_coordination -> _waits` from `pair_file["entries"]["dew._coordination"][0]` while the second
    # root still reaches `_waits` in `pair_file`.
    masked_dir = tmp_path / "masked"
    fresh(SCOPED_REUSE, "multi", "dew._coordination", "dew._waits", platforms="cpu",
          cache_dir=tmp_path / "pair-cold", variables={"DEW_CODE_DIR": str(masked_dir)})
    pair_file = next(path for path in masked_dir.iterdir()
                     if json.loads(path.read_text()).get("roots") == ["dew._coordination", "dew._waits"])
    for path in list(masked_dir.iterdir()):
        if path != pair_file:
            path.unlink()
    tampered = json.loads(pair_file.read_text())
    tampered["entries"]["dew._coordination"][0] = [
        dep for dep in tampered["entries"]["dew._coordination"][0] if dep != "dew._waits"
    ]
    pair_file.write_text(json.dumps(tampered))
    # 1a. In-place tampered shared file is rejected by `_record_own` and rewalked.
    checked_inplace = fresh(SCOPED_REUSE, "scoped", "dew._coordination", platforms="cpu",
                            cache_dir=tmp_path / "pair-inplace", variables={"DEW_CODE_DIR": str(masked_dir)})
    assert checked_inplace["digests"] == [cold["digests"][1]]
    assert checked_inplace["parsed"] > 0, checked_inplace

    # 1b. Even if renamed to match `_record_own`, `_seed_from` catches `dew._waits` in `looked_names`
    # missing from `imported` and rewalks `dew._coordination` from AST.
    masked_renamed = tmp_path / "masked-renamed"
    masked_renamed.mkdir()
    own = hashlib.sha256(json.dumps([
        tampered.get("roots"), tampered.get("apart", []), tampered.get("policy"),
        tampered.get("modules"), tampered.get("sites"),
        tampered.get("digests"), tampered.get("looked"), tampered.get("entries"),
    ], sort_keys=True).encode()).hexdigest()[:16]
    renamed_pair = masked_renamed / f"{pair_file.name.rsplit('-', 1)[0]}-{own}"
    renamed_pair.write_text(json.dumps(tampered))
    checked_renamed = fresh(SCOPED_REUSE, "scoped", "dew._coordination", platforms="cpu",
                            cache_dir=tmp_path / "pair-renamed",
                            variables={"DEW_CODE_DIR": str(masked_renamed)})
    assert checked_renamed["digests"] == [cold["digests"][1]]
    assert checked_renamed["parsed"] > 0, checked_renamed

    # 2. Exact-root shared damaged file: a tampered/corrupted shared file at its canonical filename is
    # rejected, rewalked once, and atomically replaced so the next fresh start hits disk with 0 parses/writes.
    damaged_shared = tmp_path / "damaged-shared"
    shutil.copytree(tmp_path / "solo-code-1", damaged_shared)
    solo_file = next(damaged_shared.iterdir())
    solo_file.write_text("{corrupt")
    healed = fresh(SCOPED_REUSE, "scoped", "dew._coordination", platforms="cpu",
                   cache_dir=tmp_path / "heal-1", variables={"DEW_CODE_DIR": str(damaged_shared)})
    assert healed["digests"] == [cold["digests"][1]] and healed["parsed"] > 0 and healed["writes"] > 0, healed
    healed_warm = fresh(SCOPED_REUSE, "scoped", "dew._coordination", platforms="cpu",
                        cache_dir=tmp_path / "heal-2", variables={"DEW_CODE_DIR": str(damaged_shared)})
    assert healed_warm["digests"] == [cold["digests"][1]]
    assert healed_warm["parsed"] == 0 and healed_warm["writes"] == 0, healed_warm

    # 3. Verified in-process walk (from a clean empty cache with zero disk seeds) beats an incomplete
    # `_sound`-shaped exact disk record planted before the subset lookup, and repairs it on disk.
    coord_orig = next(path for path in (run_cache / "dew-code").iterdir()
                      if json.loads(path.read_text()).get("roots") == ["dew._coordination"])
    orig = json.loads(coord_orig.read_text())
    incomplete = {
        "roots": ["dew._coordination"],
        "policy": orig["policy"],
        "modules": ["dew._coordination"],
        "sites": [],
        "digests": {"dew._coordination": orig["digests"]["dew._coordination"]},
        "looked": {"dew._coordination": orig["looked"]["dew._coordination"]},
    }
    repair_cache = tmp_path / "repair-cache"
    target = repair_cache / "dew-code" / coord_orig.name
    repaired = fresh(SCOPED_REUSE, "repair", root, "dew._coordination", str(target), json.dumps(incomplete),
                     platforms="cpu", cache_dir=repair_cache, variables={"DEW_CODE_DIR": ""})
    assert repaired["subset"] == cold["digests"][1], repaired
    after_repair = fresh(SCOPED_REUSE, "scoped", "dew._coordination", platforms="cpu",
                         cache_dir=repair_cache, variables={"DEW_CODE_DIR": ""})
    assert after_repair["digests"] == [cold["digests"][1]]
    assert after_repair["parsed"] == 0 and after_repair["writes"] == 0, after_repair
