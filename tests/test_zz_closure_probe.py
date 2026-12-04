"""Scratch: the static closures (`dew._code.closure`) of the targets leaf and of generation. Prints CLOSURE; fails."""
import json

from dew import _code


def test_probe():
    sizes = {root: len(_code.closure(root)[0]) for root in (
        "dew.nn.kernels.targets", "dew.nn.kernels.generation", "dew.nn.kernels.templates.cost")}
    print("CLOSURE " + json.dumps(sizes))
    assert False, "probe printed"
