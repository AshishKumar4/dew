"""Each context variable of Dew's states how a kernel's price takes it: one a price states by its value
(`options.price_settings`), leaves out (`_cache.outside_pricing`, `_cache.untraced`) or a model's entry
states (`sharding.STATED`). One that states none, set where a launch traces, leaves the launch no price
(`options.price_context`'s None): its kernels named apart in every process, none a lowering worker sent back
read under its parent's key, silently."""
import ast
import contextvars
import importlib
import pathlib

import dew
from dew import _cache
from dew.nn import sharding
from dew.nn.kernels import options

UNSTATED = frozenset({
    "dew._facts._RECORDINGS",
    "dew._files._STAGED",
    "dew._records._SAVED",
    "dew._sources._ENVIRONMENT",
    "dew._stated._ENTRY",
    "dew._stated._GRAPH",
    "dew._stated._INSTALLED",
    "dew._stated._MARKERS",
    "dew._stated._NODE",
    "dew.algebra.tangents._OVERRIDES",
    "dew.algebra.tangents._STOOD_READ",
    "dew.algebra.terms._RESOLVED",
    "dew.algebra.terms._SIZED",
    "dew.algebra.terms._UNSIZED_DIGESTS",
    "dew.collective._READS_HOME",
    "dew.collective._WRITES_WEIGHTS",
    "dew.data.compilation._COMPILING",
    "dew.data.plan._RULE",
    "dew.interop.torchax_fallback._ATTENDING",
    "dew.interop.torchax_fallback._PASS",
    "dew.interop.torchax_fallback._PROBING",
    "dew.interop.torchax_fallback._REACH",
    "dew.interop.torchax_fallback._SEAM",
    "dew.lora._PLANNING",
    "dew.lora._SELECTED",
    "dew.nn.dropout._ADAPTER",
    "dew.nn.inspection._COMPONENT",
    "dew.nn.inspection._DISCOVERING",
    "dew.nn.inspection._LIVE",
    "dew.nn.inspection._POSITIONS",
    "dew.nn.inspection._SCALE",
    "dew.nn.kernels.launches._GRID",
    "dew.nn.kernels.launches._INTERPRETING",
    "dew.nn.kernels.templates.bodies.MOVES",
    "dew.nn.kernels.templates.bodies.RESIDENT",
    "dew.nn.kernels.templates.compiling._COMPILED_ONCE",
    "dew.nn.kernels.templates.emission._COUNTING_HERE",
    "dew.nn.kernels.templates.emission._LIVE_POINTS",
    "dew.nn.kernels.templates.gemm.quantized._EPILOGUE_LAYOUT",
    "dew.nn.kernels.templates.kept_lowerings._AXES",
    "dew.nn.kernels.templates.layout._HELD",
    "dew.nn.kernels.templates.mosaic.ROLE",
    "dew.nn.kernels.templates.mosaic._STAGING",
    "dew.nn.kernels.templates.mosaic_sm100._PRODUCTS",
    "dew.nn.kernels.templates.mosaic_sm100._TOGETHER",
    "dew.nn.kernels.templates.mosaic_sm90._AHEAD",
    "dew.nn.kernels.templates.mosaic_tpu._GRID_NAMES",
    "dew.nn.kernels.templates.mosaic_tpu._IN_FLIGHT",
    "dew.nn.kernels.templates.mosaic_tpu._LANDINGS",
    "dew.nn.kernels.templates.recurrence.chunk_forward.PLANNED",
    "dew.nn.kernels.templates.recurrence.chunk_forward._OBSERVED",
    "dew.nn.kernels.templates.recurrence.mainloop.PLANNED",
    "dew.nn.kernels.templates.rings._UNREAD",
    "dew.nn.kernels.templates.scan_counts._AFRESH",
    "dew.nn.kernels.templates.scan_counts._REPLAYED",
    "dew.nn.kernels.templates.swizzling._STAGING",
    "dew.nn.kernels.tuning._READING",
    "dew.nn.moe._PASS_WEIGHTS",
    "dew.nn.precision._MARKING",
    "dew.quantization.MOVING",
    "dew.registry._READING",
    "dew.registry._WRITTEN",
    "dew.training.memory._HOST_RATE",
    "dew.training.transaction._GROUPS",
})
"""The context variables of Dew's that state none of these yet, each by its module and name: each leaves this
inventory once it states one, and none joins it."""


def _called(function: ast.expr) -> str:
    return function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")


def _defined() -> dict[str, contextvars.ContextVar]:
    """Each context variable a module of Dew's makes at its top level, by its module and name."""
    root = pathlib.Path(dew.__file__).parent
    found = {}
    for path in sorted(root.rglob("*.py")):
        text = path.read_text()
        if "ContextVar(" not in text:
            continue
        names = [target.id for node in ast.parse(text).body
                 if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None
                 and any(isinstance(call, ast.Call) and _called(call.func) == "ContextVar"
                         for call in ast.walk(node.value))
                 for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                 if isinstance(target, ast.Name)]
        if names:
            module = importlib.import_module(".".join(("dew", *path.relative_to(root).with_suffix("").parts))
                                             .removesuffix(".__init__"))
            found.update({f"{module.__name__}.{name}": getattr(module, name) for name in names})
    return found


def test_each_context_variable_of_dews_states_how_a_kernels_price_takes_it():
    """Every context variable a module of Dew's makes is one a price states, leaves out or a model's entry
    states, but those `UNSTATED` holds, each of which states none still."""
    stated = _cache.UNTRACED | _cache.OUTSIDE_PRICING | sharding.STATED | set(options.price_settings())
    unstated = {name for name, variable in _defined().items() if variable not in stated}
    assert unstated <= UNSTATED, sorted(unstated - UNSTATED)
    assert UNSTATED <= unstated, sorted(UNSTATED - unstated)
