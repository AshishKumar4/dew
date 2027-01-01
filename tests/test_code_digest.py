"""The digest of a producer's code (`dew._code.code_digest`), which a kernel launch's stored verdict and
choice and a program's kept communicators key on (row 10743): an edit outside a store's code keeps its
records, one inside it computes them again, and a closure holding an import by a computed name no review
covers is keyed by the whole package."""

import json
import shutil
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

    def _fwd(self, x, *, config):
        return x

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
