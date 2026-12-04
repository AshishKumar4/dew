"""Masked diffusion against MDLM's own loss, reverse step and sampler.

kuleshov-group/mdlm's `_loss` (SUBS, continuous time, antithetic times floored
at 1e-3, as configs/config.yaml trains) and `_ddpm_update`, executed as published
by tools/mdlm_reference.py around a backbone whose logits are `hidden @ head`:
tests/fixtures/mdlm/loss.npz holds one draw, with the two uniforms
`MaskedDiffusionObjective` draws from `jax.random.key(0)` replayed into the
loss's `torch.rand` calls, and the reverse step's categorical;
tests/fixtures/mdlm/seeds.npz the loss over seeds, each seed's inputs drawn
again here. tests/fixtures/mdlm/continuation.npz holds the responses MDLM's
`_sample` draws after a prompt (tools/mdlm_sampling_reference.py).
"""

import functools
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from recorded_runs import assert_as_exact_as_recorded
from reference_error import declared_seeds
from tool_support import run_from

from dew.diffusion.discrete import MDLM
from dew.nn.protocols import OutputTable
from dew.objectives.base import Step
from dew.objectives.diffusion.masked import MaskedDiffusionObjective

REFERENCE = dict(np.load(Path(__file__).parent / "fixtures" / "mdlm" / "loss.npz"))
SEEDS = Path(__file__).parent / "fixtures" / "mdlm" / "seeds.npz"
MASK = REFERENCE["head"].shape[1] - 1


@functools.cache
def generator():
    """tools/mdlm_reference.py, whose seeded draw the recorded inputs are drawn again by, loaded as a
    script from its directory."""
    with run_from("mdlm_reference", "tools") as module:
        return module


class Fixed(nn.Module):
    """A backbone whose hidden states and head are its two weights, the fixture's draw's shapes unless
    `rows` is a seed's (`nelbo`)."""

    causal: bool = False
    mask_token_id: None = None
    rows: tuple[int, ...] = REFERENCE["hidden"].shape

    def setup(self):
        self.hidden = self.param("hidden", nn.initializers.zeros, self.rows)
        self.head = self.param("head", nn.initializers.zeros, REFERENCE["head"].shape)

    def __call__(self, tokens, **_):
        return self.hidden_states(tokens) @ self.head

    def hidden_states(self, tokens, train=False, positions=None, segment_ids=None):
        return self.hidden

    def output_table(self):
        return OutputTable(self.head, vocab_major=False)


def objective(rows: tuple[int, ...] = REFERENCE["hidden"].shape) -> MaskedDiffusionObjective:
    return MaskedDiffusionObjective(Fixed(rows=rows), MDLM(mask_id=MASK)(), rows[1])


def nelbo(dtype, inputs) -> dict[str, jax.Array]:
    """The per-token NELBO terms (zero where a token stayed visible), their mean and its gradient in the
    backbone's weights at `dtype` on a draw, the objective reading the corruption the draw's uniforms
    give (`MDLM.stratified`, `MDLM.masked`) by name (`Step.tape`)."""
    tokens = jnp.asarray(inputs["tokens"], jnp.int32)
    model, process = objective(np.shape(inputs["hidden"])), MDLM(mask_id=MASK)()
    rows = tokens.shape[0]
    t = process.stratified(jnp.asarray(inputs["time_uniform"], dtype), jnp.arange(rows), rows)
    _, is_masked = process.masked(jnp.asarray(inputs["mask_uniform"], dtype), tokens, t)
    step = Step(jnp.asarray(0), jax.random.key(0), None, tape={"times": t, "mask": is_masked})
    variables = {"params": {name: jnp.asarray(inputs[name], dtype) for name in ("hidden", "head")}}
    batch = {"text": tokens}
    (value, _), gradient = jax.value_and_grad(lambda tree: model.scalar_loss(tree, batch, step),
                                              has_aux=True)(variables)
    return {"nlls": model.evaluate(variables, batch, step).losses, "loss": jnp.reshape(value, 1),
            "grad_hidden": gradient["params"]["hidden"], "grad_head": gradient["params"]["head"]}


def test_the_nelbo_and_its_gradient_are_mdlms():
    """The per-token NELBO terms, their mean and its gradient in the backbone's weights, as exact as
    MDLM's float32 run against its float64 run over drawn rows, weights and uniforms (check 1)."""
    assert_as_exact_as_recorded(SEEDS, "nelbo", declared_seeds(SEEDS)["nelbo"], generator().draw, nelbo,
                                "MDLM's NELBO")
