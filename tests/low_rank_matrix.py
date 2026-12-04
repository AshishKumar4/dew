"""The adapted product's check-1 matrix (tests/kernel_matrix.py): a LoRA-adapted projection's training step
with its base product and its update as one template product (`low_rank.low_rank`, row 1304) on par with the
adapter's own program, its base product and update apart.

Each cell runs a plain Dense projection adapted by `dew.lora.LoRA` as a model's block does, the forward and
its reverse mode in one program: the output and the gradients of the input and of both factors (the base
weights frozen, as an adapter trains them; `reference_error.with_gradients`, a drawn cotangent), held to the
projection with the selector's other kernel named, `xla`, the base product and update apart
(`generation.chosen`, check 1), from the projection's program in float64.

The kernel under test is the adapted product's `fused` form, named where the cells run it (no receipt yet
qualifies it, so its selector, `low_rank.LOW_RANK`, takes it by name alone): the cells' `CHOICES` are
`low_rank`. The product it runs is one GEMM, whose route, `grouped_matmul`, runs at XLA, named in the cell
(`XLA`), so the template's launches leave this check to their own family's (tests/gemm_matrix.py).

What the route serves is read from the adapter's own selector: the projection traced for its shapes as the
case's generation with `fused` named, the route its choice reports for the site the `fused` kernel.
"""

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from flax import linen as nn
from gpu_flow import cell
from jax.sharding import Mesh
from kernel_matrix import AXES
from reference_error import assert_as_exact, with_gradients

from dew.lora import LoRA
from dew.nn.dense import Dense
from dew.nn.kernels import generation

ROWS, FEATURES, OUT = 256, 256, 384
"""The projection's rows, the features it reads and the features it writes."""
SEEDS = 8
CHOICES = frozenset({"low_rank"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run `low_rank`
`fused` and every choice outside `CHOICES` at XLA."""
KERNELS = {"low_rank": frozenset({"fused"})}
"""The kernels under test of each choice the cells run: the adapted product's fused form."""
XLA = {"grouped_matmul": "xla"}
"""The projection's other choice, named XLA in every cell."""


class Projection(nn.Module):
    """One plain Dense projection, the site an adapter targets (`proj`)."""

    features: int
    use_bias: bool
    dtype: jnp.dtype

    @nn.compact
    def __call__(self, x):
        return Dense(self.features, use_bias=self.use_bias, dtype=self.dtype, param_dtype=self.dtype,
                     name="proj")(x)


def _adapted(case: dict[str, str], dtype=None):
    """`case`'s projection adapted at rank `case["rank"]`, its factors drawn and its base weights frozen, at
    `dtype` (the case's where None): the adapted model and its variables, B drawn nonzero (an adapter's own
    draw zeroes it, which would leave A's gradient zero)."""
    dtype = jnp.dtype(case["dtype"] if dtype is None else dtype)
    model = Projection(OUT, case["bias"] == "bias", dtype)
    variables = model.init(jax.random.key(0), jnp.zeros((ROWS, FEATURES), dtype))
    if case["bias"] == "bias":
        variables = jax.tree.map(lambda leaf: leaf + 0.1 * jax.random.normal(jax.random.key(5), leaf.shape,
                                                                             leaf.dtype), variables)
    adapter = LoRA(rank=int(case["rank"]), modules=("proj",)).apply(model, variables, key=1)
    return adapter.model, adapter.variables


def _factors(variables) -> dict:
    """The adapter's factors in `variables` (`params`' `lora_A` and `lora_B` leaves), the leaves it trains."""
    return {"params": {"proj": {name: variables["params"]["proj"][name] for name in ("lora_A", "lora_B")}}}


def _merged(variables, factors) -> dict:
    """`variables` with its factors replaced by `factors`."""
    params = {**variables["params"], "proj": {**variables["params"]["proj"], **factors["params"]["proj"]}}
    return {**variables, "params": params}


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its adapted projection traced for its shapes
    as its generation within an abstract mesh of one of its devices, `fused` named and the product at XLA,
    reports the `fused` kernel for `low_rank`."""
    model, variables = _adapted(case)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), case["generation"])
    x = jax.ShapeDtypeStruct((ROWS, FEATURES), jnp.dtype(case["dtype"]))
    with (generation.assumed(case["generation"]), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(**XLA, low_rank="fused"), generation.routes() as routes):
        jax.eval_shape(model.apply, variables, x)
    return [route.kernel for route in routes if route.choice == "low_rank"] == ["fused"]


CASES = (
    ('sm80', '8', 'bias', 'float32'),
    ('sm90', '8', 'none', 'bfloat16'),
    ('sm90', '16', 'bias', 'float16'),
    ('sm80', '16', 'none', 'bfloat16'),
    ('sm90', '16', 'none', 'float32'),
    ('sm80', '8', 'none', 'float16'),
    ('sm90', '8', 'bias', 'bfloat16'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("low_rank")`, regenerated where the axes or the route's support change)."""


def _step(case: dict[str, str], variables, kernel: str, dtype=None):
    """The adapted projection's training step as `run(factors, x, cotangent)`, `low_rank` named `kernel` and
    the other choices XLA over the whole step: its pullback too, which runs outside the forward's call
    (`with_gradients`) and selects the backward's products there (row 12755: named in the forward alone, the
    fused form's input gradient took the template on an sm90). Its adapted model is built within the step
    from `case` at `dtype` (`_adapted`), as the truth builds its own: `dew.lora` makes an adapted model's
    class in a function, which no statement holds, so a step closing over one has none and a GPU tier's
    prepare holds none of its programs (row 15362)."""
    def projected(factors, x):
        model, _ = _adapted(case, dtype)
        return model.apply(_merged(variables, factors), x)

    step = with_gradients(projected)

    def run(*inputs):
        with generation.chosen(**XLA, low_rank=kernel):
            return step(*inputs)
    return run


def _truth(case: dict[str, str], variables):
    """The same projection's training step in float64: the measured arms' frozen base weights and bias
    widened, not another projection initialised in float64, both formed within the truth's x64 scope
    (`assert_as_exact`), where float64 exists."""
    def truth(*inputs):
        wide_variables = jax.tree.map(lambda leaf: leaf.astype(jnp.float64), variables)
        return _step(case, wide_variables, "xla", jnp.float64)(*inputs)

    return truth


def _drawn(case: dict[str, str], variables):
    """A seed's factors (each drawn small, B nonzero), input and cotangent, in the case's dtype."""
    dtype = jnp.dtype(case["dtype"])

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        factors = jax.tree.map(lambda leaf, key: (jax.random.normal(key, leaf.shape) / 16).astype(dtype),
                               _factors(variables), {"params": {"proj": dict(zip(("lora_A", "lora_B"),
                                                                                  keys[:2], strict=True))}})
        x = jax.random.normal(keys[2], (ROWS, FEATURES)).astype(dtype)
        cotangent = jax.random.normal(keys[3], (ROWS, OUT)).astype(dtype)
        return factors, x, cotangent
    return draw


@cell("low_rank", covers=lambda case: dict(zip(AXES["low_rank"], case, strict=True)))
@pytest.mark.parametrize("case", [pytest.param(case, marks=generation_support.pinned(case[0]))
    for case in CASES], ids="-".join)
def an_adapted_projections_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The adapted projection's training step of `case` on its GPU with its base product and update fused
    on par with them apart (check 1): the output and the gradients of the factors and the input, from the
    projection in float64. The routes it records run `low_rank` `fused` and every other choice at XLA."""
    combination = dict(zip(AXES["low_rank"], case, strict=True))
    # Its frozen base formed on the host's CPU and held as NumPy's: a GPU tier's prepare computes on no other
    # device (its default a compile-only GPU's, row 8022).
    _, variables = drawn_on_the_host(_adapted, combination, held=True)
    truth = _truth(combination, variables)
    draw = _drawn(combination, variables)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_step(combination, variables, "fused")),
                        jax.jit(_step(combination, variables, "xla")), draw, "-".join(case), seeds=SEEDS,
                        truth_fn=truth)
    recorded = {(found.choice, found.kernel) for found in routes}
    unnamed = sorted(pair for pair in recorded if pair[0] not in CHOICES and pair[1] != "xla")
    assert ("low_rank", "fused") in recorded and not unnamed, (sorted(recorded), unnamed)


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): the adapted projection of the
    first case its generation runs interpreted (`CASES`, an sm90's) over rows a two-device data axis splits,
    its factors and frozen base whole, its base product and update fused (`kernel`, interpreted on the CPU's
    devices): the output and the gradients of the factors and the input on par with one device's from the
    projection in float64."""
    from flax import linen as nn
    from jax.sharding import PartitionSpec
    from sharded import Shard

    from dew.mesh import DEFAULT_RULES

    del choice
    case = dict(zip(AXES["low_rank"], next(case for case in CASES if case[0] == "sm90"), strict=True))
    _, variables = _adapted(case)
    return {"data": Shard(_step(case, variables, kernel), _drawn(case, variables),
                          lambda mesh: [PartitionSpec(), PartitionSpec("data"), PartitionSpec("data")],
                          _truth(case, variables),
                          SEEDS, "data", context=lambda: nn.logical_axis_rules(DEFAULT_RULES))}
