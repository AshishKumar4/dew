"""The fused gated MLP's check-1 matrix (tests/kernel_matrix.py): a gated MLP's training step with its three
products fused (`dew.nn.gated_mlp`, the choice `gated_mlp`) on par with the same layer's products apart.

Each cell runs a `GatedMLP` (`fused`) or ShLoRA-adapted `SparseMLP` (`adapted_fused`) as a model's block
does, the forward and its reverse mode in one program, its output and the gradients of its input and every
trainable parameter (`reference_error.with_gradients`, a drawn cotangent) held to the layer with the fused
MLP named apart (`generation.chosen`, check 1) from the layer in float64.

Each cell names its form (`fused` or `adapted_fused`); the selector's own pick is the price's
(`gated_mlp.priced`). The products take Rime's launches
(`grouped_matmul="rime"`); the products-apart arm takes the gated product's XLA kernel.
The matrix reads support from the layer's route at its actual case and named form.
"""


import jax
import jax.numpy as jnp
from arm_arithmetic import drawn_on_the_host
from contract_support import normal_draw
from flax import linen as nn
from kernel_matrix import AXES, matrix_cell, traced_routes
from reference_error import assert_as_exact, with_gradients

from dew.lora import LoRA
from dew.nn.kernels import generation
from dew.nn.mlp import GatedMLP
from dew.nn.moe import SparseMLP

ROWS, FEATURES, HIDDEN = (2, 128), 256, 384
"""The layer's input `[batch, tokens]` rows, the features it reads and writes, its hidden width."""
EXPERTS, TOP_K, RANK = 4, 2, 16
"""The adapted expert MLP's experts, active experts per token, and LoRA rank."""
SEEDS = 8
LIMIT = 1.5
"""A clamped gated product's limit (`GatedMLP.swiglu_limit`), which drawn projections cross."""
CHOICES = frozenset({"gated_mlp"})
"""The `generation.CHOICES` entries the cells run."""
KERNELS = {"gated_mlp": frozenset({"fused", "adapted_fused"})}
"""The fused dense and adapted grouped forms, each exercised against the projections apart."""
NAMED = {"grouped_matmul": "rime"}
"""The layer's other choices as every cell names them."""


def _layer(case: dict[str, str]) -> GatedMLP:
    """`case`'s layer: its three projections separate parameters, as its checkpoints store them."""
    limit = LIMIT if case["limit"] == "clamped" else None
    return GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, activation=case["activation"],
                    swiglu_limit=limit, dtype=jnp.dtype(case["dtype"]))


def _adapted(case: dict[str, str], dtype=None):
    """`case`'s ShLoRA-adapted expert MLP (`SparseMLP` + `LoRA` over `experts.gate_proj` and
    `experts.up_proj`), at `dtype` (the case's where None)."""
    dtype = jnp.dtype(case["dtype"] if dtype is None else dtype)
    limit = LIMIT if case["limit"] == "clamped" else None
    moe = SparseMLP(num_experts=EXPERTS, top_k=TOP_K, hidden_features=HIDDEN, out_features=FEATURES,
                    activation=case["activation"], swiglu_limit=limit, dtype=dtype)
    base = nn.unbox(moe.init(jax.random.key(0), jnp.zeros((*ROWS, FEATURES), dtype)))
    adapter = LoRA(rank=RANK, modules=("experts.gate_proj", "experts.up_proj"),
                   expert_groups=2).apply(moe, base, key=1)
    return adapter.model, adapter.variables


def _input(case: dict[str, str]):
    """`case`'s input, abstract: `ROWS` rows of `FEATURES` in its dtype."""
    return jax.ShapeDtypeStruct((*ROWS, FEATURES), jnp.dtype(case["dtype"]))


def supported(case: dict[str, str]) -> bool:
    """Whether the named form serves `case` after tracing the layer on a mesh of its generation."""
    if case["kernel"] == "adapted_fused":
        dtype = jnp.dtype(case["dtype"])
        limit = LIMIT if case["limit"] == "clamped" else None
        moe = SparseMLP(num_experts=EXPERTS, top_k=TOP_K, hidden_features=HIDDEN, out_features=FEATURES,
                        activation=case["activation"], swiglu_limit=limit, dtype=dtype)
        base = nn.unbox(jax.eval_shape(moe.init, jax.random.key(0), _input(case)))
        adapter = LoRA(rank=RANK, modules=("experts.gate_proj", "experts.up_proj"),
                       expert_groups=2).apply(moe, base, key=1)
        routes = traced_routes(case["generation"], adapter.model.apply, adapter.variables, _input(case),
                               **NAMED, gated_mlp=case["kernel"])
        return [route.kernel for route in routes if route.choice == "gated_mlp"] == [case["kernel"]]
    layer = _layer(case)
    params = jax.eval_shape(layer.init, jax.random.key(0), _input(case))
    routes = traced_routes(case["generation"], layer.apply, params, _input(case), **NAMED,
                           gated_mlp=case["kernel"])
    return [route.kernel for route in routes if route.choice == "gated_mlp"] == [case["kernel"]]


def _drawing(dtype):
    """Draw an initialized parameter tree, inputs and a cotangent on the host for Check 1's prepare."""
    def draw(seed):
        gate, up = normal_draw(1958, (FEATURES, HIDDEN), (FEATURES, HIDDEN), scale=FEATURES ** -0.5,
                               dtype=dtype)
        down, = normal_draw(1959, (HIDDEN, FEATURES), scale=HIDDEN ** -0.5, dtype=dtype)
        params = {"params": {"gate_proj": {"kernel": gate}, "up_proj": {"kernel": up},
                             "down_proj": {"kernel": down}}}
        operands = normal_draw([1960, seed], (*ROWS, FEATURES), (*ROWS, FEATURES), dtype=dtype)
        return params, *operands

    return draw


def _adapted_drawing(dtype, params_template):
    """Draw nonzero LoRA factors, inputs and a cotangent on the host for Check 1's prepare."""
    leaves, treedef = jax.tree.flatten(params_template)
    shapes = tuple(leaf.shape for leaf in leaves)

    def draw(seed):
        drawn_leaves = normal_draw([1961, seed], *shapes, scale=0.05, dtype=dtype)
        params = treedef.unflatten(drawn_leaves)
        operands = normal_draw([1962, seed], (*ROWS, FEATURES), (*ROWS, FEATURES), dtype=dtype)
        return params, *operands

    return draw


CASES: tuple[tuple[str, ...], ...] = (
    ("sm90", "swiglu", "none", "bfloat16", "fused"),
    ("sm90", "geglu", "clamped", "float16", "fused"),
    ("sm100", "swiglu", "clamped", "float16", "fused"),
    ("sm100", "geglu", "none", "bfloat16", "fused"),
    ("sm90", "swiglu", "none", "float16", "fused"),
    ("sm100", "geglu", "clamped", "bfloat16", "fused"),
    ("sm90", "swiglu", "none", "bfloat16", "adapted_fused"),
    ("sm100", "geglu", "clamped", "float16", "adapted_fused"),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("gated_mlp")`, regenerated where the axes or the route's support change)."""


def _case_name(case: tuple[str, ...]) -> str:
    """Keep the existing paired cells' names and distinguish the new wide cells."""
    return "-".join(case[:-1] if case[-1] == "fused" else case)


def _adapted_apply(case: dict[str, str], frozen, dtype=None):
    """`case`'s adapted expert MLP step over trainable `params` and `x`, with `frozen` base weights."""
    def applied(params, x):
        model, _ = _adapted(case, dtype)
        return model.apply({**frozen, "params": params}, x)

    return with_gradients(applied)


def _adapted_truth(case: dict[str, str], frozen):
    """Float64 `apart` reference step shared by `a_fused_mlps_training_step_is_on_par` and `per_shard`."""
    def truth(*operands):
        wide_frozen = jax.tree.map(lambda leaf: leaf.astype(jnp.float64), frozen)
        with generation.chosen(grouped_matmul="xla", gated_mlp="apart", swiglu="xla"):
            return _adapted_apply(case, wide_frozen, jnp.float64)(*operands)

    return truth


@matrix_cell("gated_mlp", CASES, ids=_case_name)
def a_fused_mlps_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The layer's training step of `case` on its GPU with its products fused on par with the products apart
    (check 1): the output and the gradients of the input and every parameter, from the layer apart in
    float64 (XLA's products, which a float64 product runs on). The reported route is the named form."""
    combination = dict(zip(AXES["gated_mlp"], case, strict=True))
    dtype = jnp.dtype(combination["dtype"])

    def under(kernel, run):
        def arm(*operands):
            activation = {"swiglu": "xla"} if kernel == "apart" else {}
            with generation.chosen(**NAMED, gated_mlp=kernel, **activation):
                return run(*operands)
        return arm

    if combination["kernel"] == "adapted_fused":
        _, variables = drawn_on_the_host(_adapted, combination, held=True)
        frozen = {key: value for key, value in variables.items() if key != "params"}
        draw = _adapted_drawing(dtype, variables["params"])
        run, truth = _adapted_apply(combination, frozen), _adapted_truth(combination, frozen)
    else:
        layer = _layer(combination)
        draw = _drawing(dtype)
        run, truth = with_gradients(layer.apply), with_gradients(layer.clone(dtype=jnp.float64).apply)
    with generation.routes() as routes:
        assert_as_exact(under(combination["kernel"], run), under("apart", run), draw, _case_name(case),
                        seeds=SEEDS, truth_fn=truth)
    assert ("gated_mlp", combination["kernel"]) in {(found.choice, found.kernel) for found in routes}


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): the layer of the first case its
    generation runs interpreted (`CASES`, an sm90's) over rows a two-device data axis splits, its parameters
    whole, its three products fused (`kernel`, interpreted on the CPU's devices), its other choices as every
    cell names them (`NAMED`): the output and every gradient on par with one device's from the layer in
    float64; none where the route serves no such case."""
    from jax.sharding import PartitionSpec
    from sharded import Shard, layer_scope

    del choice
    shapes = [case for case in CASES if case[0] == "sm90" and case[-1] == kernel]
    if not shapes:
        return {}
    case = dict(zip(AXES["gated_mlp"], shapes[0], strict=True))
    dtype = jnp.dtype(case["dtype"])
    if kernel == "adapted_fused":
        _, variables = _adapted(case)
        frozen = {key: value for key, value in variables.items() if key != "params"}
        draw = _adapted_drawing(dtype, variables["params"])
        return {"data": Shard(_adapted_apply(case, frozen), draw,
                              lambda mesh: [PartitionSpec(), PartitionSpec("data"), PartitionSpec("data")],
                              _adapted_truth(case, frozen), SEEDS, "data",
                              context=lambda: layer_scope(**NAMED))}
    layer = _layer(case)
    draw = _drawing(dtype)

    def truth(*operands):
        # The layer apart in float64 through XLA's products, which a float64 product runs on.
        with generation.chosen(grouped_matmul="xla", gated_mlp="apart"):
            return with_gradients(layer.clone(dtype=jnp.float64).apply)(*operands)

    return {"data": Shard(with_gradients(layer.apply), draw,
                          lambda mesh: [PartitionSpec(), PartitionSpec("data"), PartitionSpec("data")],
                          truth, SEEDS, "data", context=lambda: layer_scope(**NAMED))}
