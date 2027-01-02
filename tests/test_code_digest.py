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
    of certification's code (`report`, the binaries it reads, the workers only it runs) keeps a launch's
    stored derivation, its kernel's stored count and the identity its kept lowerings key on, which read its
    verdicts only as the refused configs their keys hold; one of the launch's code moves its derivation and
    lowerings, one of the counting its count. No store's code holds an unreviewed dynamic import (none is the
    whole package's; nothing logged). A digest taken apart from a package (`apart`) neither reads its lazy
    table nor keys a module its table re-exports from outside it, reached through it alone: an edit of either
    keeps it. A module importing by a computed name, through an alias of `import_module`, is the whole
    package's, its site logged."""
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
    certified = _edited_run(STORES, tree, tmp_path, tuple(
        kernels / name for name in ("report.py", "assembled.py", "lowering_workers.py")))
    assert certified.pop("certification") != stores.pop("certification")
    assert certified == stores
    launched = _edited_run(STORES, tree, tmp_path, (kernels / "tuning.py",))
    assert launched["lowering"] != stores["lowering"]
