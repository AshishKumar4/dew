"""tools/lint_layers.py: the layering contracts read from a source tree's imports, on fixture trees."""

from pathlib import Path

import pytest
from tool_support import load

layers = load("lint_layers")

CONTRACT = {"the data layer imports no trainer": layers.Contract(("dew.data",), ("dew.data.hub",),
                                                                 ("dew.training",))}
CLOSED = {"telemetry imports no trainer": layers.Contract(("dew.telemetry",), (), ("dew.training",),
                                                           closure=True),
          "data imports no trainer": layers.Contract(("dew.data",), (), ("dew.training",))}


def tree(root: Path, modules: dict[str, str]) -> Path:
    """A `dew` package under `root` holding `modules`, by dotted name, each with its source."""
    for name, source in modules.items():
        path = root.joinpath(*name.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root


def test_the_gate_fails_a_tree_with_a_crossing_and_passes_a_clean_one(tmp_path, monkeypatch):
    monkeypatch.setattr(layers, "LAYERS", CONTRACT)
    crossed = tree(tmp_path / "crossed", {"dew.data.plan": "import dew.training\n"})
    clean = tree(tmp_path / "clean", {"dew.data.plan": "import dew.nn\n"})
    assert layers.main([str(clean)]) == 0
    assert layers.main([str(crossed)]) == 1


@pytest.mark.parametrize(("modules", "chain"), [
    ({"dew.telemetry.sink": "from dew.bridge import Reader\n",
      "dew.bridge.__init__": "_EXPORTS = {'Reader': 'dew.nn'}\n",
      "dew.nn.__init__": "_EXPORTS = {'Reader': 'dew.training.reader'}\n",
      "dew.training.__init__": "", "dew.training.reader": ""}, ("dew.training",)),
    ({"dew.telemetry.sink": "import dew.bridge\n", "dew.bridge.__init__": "from dew import *\n",
      "dew.__init__": "_EXPORTS = {'Trainer': 'dew.training.trainer'}\n", "dew.training.__init__": "",
      "dew.training.trainer": ""}, ("dew.bridge", "dew.training")),
], ids=["a lazy export read off another lazy package", "a star import of a lazy package"])
def test_a_lazy_lookup_runs_the_module_its_name_resolves_to(tmp_path, modules, chain):
    """A name a lazy package exports from another lazy package is read off that one in turn
    (`dew._exports.lookup`'s getattr), and a star import of a lazy package reads every name it exports: the
    module each resolves to runs, and crosses a contract over its closure."""
    assert list(layers.crossings(tree(tmp_path, modules), CLOSED)) == [
        layers.Crossing("telemetry imports no trainer", "dew.telemetry.sink", "dew.training", chain)]
