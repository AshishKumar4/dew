"""The API reference check resolves Dew names across a page's code units.

A tutorial imports in one cell and calls in the next, and a docs page imports
in an early block that later blocks rely on, so the names one unit binds are
the next unit's names too. site/scripts/gen_api.py reads `src/dew` with griffe
and imports neither JAX nor Dew; CI runs this beside `gen_api.py --check`.
"""

import json

import pytest
from tool_support import load

pytest.importorskip("griffe")


@pytest.fixture(scope="module")
def gen_api():
    return load("gen_api", "site/scripts")


@pytest.fixture(scope="module")
def documented(gen_api):
    package = gen_api.load()
    return (package, *gen_api.documented(package, gen_api.P.pages))


def found(gen_api, problems) -> list[tuple]:
    """Each problem the check reports as why, the use or name, the owner it leaves through, and the member."""
    return [(problem.why, problem.symbol, problem.owner, problem.member) for problem in problems]


def test_a_name_bound_in_one_cell_is_resolved_in_the_next(gen_api, documented, tmp_path):
    notebook = tmp_path / "two.ipynb"
    notebook.write_text(json.dumps({"cells": [
        {"cell_type": "code", "source": ["import dew\n"]},
        {"cell_type": "markdown", "source": ["`dew.not_here` in prose is not code\n"]},
        {"cell_type": "code", "source": ["dew.removed_api()\n", "dew.Profiler\n"]},
    ]}))
    assert found(gen_api, gen_api.unresolved_in("two.ipynb", notebook, *documented)) == [
        (gen_api.Why.NO_PUBLIC, "dew.removed_api", "dew", "removed_api")]


def unresolved_page(gen_api, documented, page, text: str) -> list[tuple]:
    """What the API check reports of a docs page holding `text` (`found`)."""
    page.write_text(text)
    return found(gen_api, gen_api.unresolved_in(page.name, page, *documented))


MESH_SPEC = "dew.distributed.placement.MeshSpec"


def no_member(gen_api, symbol: str, member: str) -> tuple:
    return (gen_api.Why.NO_MEMBER, symbol, MESH_SPEC, member)


def test_a_docs_page_carries_its_imports_from_block_to_block(gen_api, documented, tmp_path):
    assert unresolved_page(gen_api, documented, tmp_path / "page.md",
                           "```python\nfrom dew.training import MeshSpec\n```\n\nText.\n\n"
                           "```python\nMeshSpec().build()\nMeshSpec.build_mesh()\n```\n") == [
        no_member(gen_api, "MeshSpec.build_mesh", "build_mesh")]


def test_a_name_a_scope_binds_hides_a_dew_import_in_that_scope_alone(gen_api, documented, tmp_path):
    """A parameter or a comprehension's target named like an import is the
    scope's own name, as Python reads it (tools/lint_scopes.py), so its uses
    there are not Dew's, nor is an instance's name a parameter takes; the
    import still stands everywhere else."""
    assert unresolved_page(gen_api, documented, tmp_path / "scoped.md",
                           "```python\nfrom dew.training import MeshSpec\n\n"
                           "def build(MeshSpec):\n    return MeshSpec.anything()\n\n"
                           "names = [MeshSpec.other for MeshSpec in specs]\n"
                           "mesh = MeshSpec()\n\ndef reads(mesh):\n    return mesh.not_a_member\n\n"
                           "MeshSpec.build_mesh()\n```\n") == [
        no_member(gen_api, "MeshSpec.build_mesh", "build_mesh")]


def test_each_scope_reads_the_instances_and_aliases_it_binds_itself(gen_api, documented, tmp_path):
    """An instance an earlier block bound is held to its class inside a
    later constructor's arguments, one a function binds is held there, and
    an alias a function imports is that function's own, however the module
    spells the same name."""
    assert unresolved_page(gen_api, documented, tmp_path / "instances.md",
                           "```python\nfrom dew.training import MeshSpec\nfrom dew import sampling as api\n"
                           "mesh = MeshSpec()\n```\n\n"
                           "```python\nother = MeshSpec(mesh.build_mesh())\napi.Sampling\n\n"
                           "def make():\n    from dew import training as api\n    spec = MeshSpec()\n"
                           "    spec.not_here\n    return api.Sampling\n```\n") == [
        no_member(gen_api, "spec.not_here", "not_here"),
        (gen_api.Why.NO_PUBLIC, "api.Sampling", "dew.training", "Sampling"),
        no_member(gen_api, "mesh.build_mesh", "build_mesh")]


def test_an_instance_of_a_dew_class_is_held_to_its_members_across_cells(gen_api, documented, tmp_path):
    """`name = Class(...)` binds an instance: a later cell's attribute it
    does not have is reported, and so is calling a value it holds as though
    it were a method, which is what a method renamed to make room for a
    field of its old name leaves behind. A name assigned otherwise too is
    not held to the class."""
    notebook = tmp_path / "instance.ipynb"
    notebook.write_text(json.dumps({"cells": [
        {"cell_type": "code", "source": [
            "from dew.objectives.diffusion import DiffusionObjective\n",
            "objective = DiffusionObjective(model, process, inputs)\n",
            "other = DiffusionObjective(model, process, inputs)\n",
            "other = something_else()\n"]},
        {"cell_type": "code", "source": [
            "objective.model_variables(params)\n",
            "objective.pipeline(state)\n",
            "objective.process.denoiser(model, params, {})\n",
            "objective.variables(params)\n",
            "objective.sampler\n",
            "other.anything(params)\n"]},
    ]}))
    objective = "dew.objectives.diffusion.objective.DiffusionObjective"
    assert found(gen_api, gen_api.unresolved_in("instance.ipynb", notebook, *documented)) == [
        (gen_api.Why.NO_MEMBER, "objective.sampler", objective, "sampler"),
        (gen_api.Why.VALUE_CALLED, "objective.variables", objective, "variables")]


def test_a_module_that_declares_all_needs_its_own_page(gen_api, documented):
    """With `dew.nn.multimodal`'s page dropped, the module itself is
    reported, not only the names it exports."""
    package, pages, home = documented
    assert gen_api.undocumented(package, pages, home) == []
    page = "dew.nn.multimodal"
    without = gen_api.undocumented(package, {path: held for path, held in pages.items() if path != page},
                                   {name: path for name, path in home.items() if path != page})
    assert (gen_api.Why.EXPORTER_WITHOUT_PAGE, page, page, "") in found(gen_api, without)


def notebook(path, *cells: str) -> None:
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": [cell]} for cell in cells]}))


