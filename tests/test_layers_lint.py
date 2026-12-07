"""tools/lint_layers.py: the layering contracts read from a source tree's imports, on fixture trees."""

from pathlib import Path

import pytest
from tool_support import load

layers = load("lint_layers")

CONTRACT = {"the data layer imports no trainer": layers.Contract(("dew.data",), ("dew.data.hub",),
                                                                 ("dew.training",))}


def tree(root: Path, modules: dict[str, str]) -> Path:
    """A `dew` package under `root` holding `modules`, by dotted name, each with its source."""
    for name, source in modules.items():
        path = root.joinpath(*name.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root


@pytest.mark.parametrize("name", sorted(layers.LAYERS))
def test_each_contract_reports_its_own_module_importing_what_it_forbids(tmp_path, name):
    contract = layers.LAYERS[name]
    # The contract's first module as a package's initializer, so the package `dew` itself can be the one.
    held = f"{contract.modules[0]}.__init__"
    crossed = tree(tmp_path / "crossed", {held: f"import {sorted(contract.forbidden)[0]}\n"})
    clean = tree(tmp_path / "clean", {held: "import jax\n"})
    assert name in {crossing.contract for crossing in layers.crossings(crossed)}
    assert name not in {crossing.contract for crossing in layers.crossings(clean)}


def test_the_gate_fails_a_tree_with_a_crossing_and_passes_a_clean_one(tmp_path, monkeypatch):
    monkeypatch.setattr(layers, "LAYERS", CONTRACT)
    crossed = tree(tmp_path / "crossed", {"dew.data.plan": "import dew.training\n"})
    clean = tree(tmp_path / "clean", {"dew.data.plan": "import dew.nn\n"})
    assert layers.main([str(clean)]) == 0
    assert layers.main([str(crossed)]) == 1
