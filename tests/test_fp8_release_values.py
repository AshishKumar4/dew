"""An FP8 release's values, which rows rounded apart from its codes' 128-deep steps multiply (blocks of 64
or 192 inputs, MXFP8's, NVFP4's; `coded_rows.codes_take`): on par with the product of those rows and the
release's values, made for each product alone (`declared.held_values`), and rows a split cuts a block of
rounded as they are whole (`coded_rows.coded_rows`)."""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import saved_past_arguments
from reference_error import assert_as_exact
from test_contracts_coded_experts import _expert_banks, _experts, _fp8_product, _scaled_bank, _values

from dew.mesh import DEFAULT_RULES
from dew.nn.dense import Dense
from dew.nn.moe import ExpertMLP
from dew.quantization import QUANTIZATION, InputQuantization
from dew.training import MeshSpec


class _RoundedLinear(nn.Module):
    """A bf16 Linear named as an input quantization's site names it."""

    @nn.compact
    def __call__(self, x):
        return Dense(256, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, use_bias=False, name='plain')(x)


@pytest.mark.parametrize('owner, form, devices, seeds', [
    ('experts', 'fp8_64', 1, 8), ('experts', 'fp8_192', 1, 48), ('linear', 'fp8_64', 1, 8),
    ('linear', 'fp8_192', 1, 8), *(pytest.param('experts', form, 2, 8, marks=pytest.mark.mesh(devices=2))
                                   for form in ('fp8_64', 'fp8_192'))])
def test_rows_rounded_apart_from_an_fp8_releases_steps_multiply_its_values(owner, form, devices, seeds):
    """Rows rounded in blocks of 64 or 192 inputs, which no 128-deep step of an FP8 release's codes holds
    alone, over an expert layer's or a Linear's codes: each block of a row at its own scale, the rows' values
    multiply the release's as a product of rows no codes' product takes reads them (in bfloat16,
    `Fp8Bank.stage_values`), on par with that product (check 1), where the codes' product read them at one
    scale a step: a 64 deep block's none, a 192 deep one's second step at the next block's (row 21754).
    Over two devices a tensor axis splits the experts' 200 hidden features in two, inside a step of the down
    projections' codes: the release's values decoded whole before either device takes its share
    (`coded_experts._release_values`), each input at its own step's scale, the down bank held as it lies or
    as a placement lays it for the two (`Fp8Bank.laid_over`)."""
    (width, inner), tokens, experts = (384, 256) if devices == 1 else (300, 200), 23, 4
    laid = devices > 1 and form == 'fp8_192'
    choice = np.random.default_rng(21754)
    indices = jnp.asarray(np.stack([choice.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)
    routed = jnp.full((tokens, 2), 0.5, jnp.float32)
    names = ({'gate_proj': (width, inner), 'up_proj': (width, inner), 'down_proj': (inner, width)}
             if owner == 'experts' else {'plain': (width, inner)})
    record = InputQuantization(sites=(('plain', 'fp8_rows'),), rows=form)
    layer = (ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format=form,
                       dtype=jnp.bfloat16) if owner == 'experts' else record.apply(_RoundedLinear()))

    def values(bank, dtype) -> jax.Array:
        return _values(bank, dtype).astype(jnp.bfloat16).astype(dtype)

    def dew(x, banks, held):
        del banks
        if owner == 'experts':
            return layer.apply(_expert_banks(held), x, routed, indices)
        marks = record.declared()['plain']
        return layer.apply({QUANTIZATION: {'plain': {**marks, 'kernel': held['plain']}}}, x)

    def stated(x, banks, held):
        del held
        if owner == 'experts':
            return _experts(form, x, routed, indices, *(values(banks[name], x.dtype) for name in names))
        return _fp8_product(x, values(banks['plain'], x.dtype), form).astype(x.dtype)

    def draw(seed):
        rng = np.random.default_rng([21754, seed])
        x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)
        banks = {name: _scaled_bank(rng, *sizes, experts) for name, sizes in names.items()}
        if owner == 'linear':
            banks = jax.tree.map(lambda plane: plane[0], banks)
        return x, banks, {**banks, 'down_proj': banks['down_proj'].laid_over(devices)} if laid else banks

    mesh = MeshSpec(tensor=devices).build(jax.devices()[:devices])
    with jax.set_mesh(mesh) if devices > 1 else contextlib.nullcontext(), nn.logical_axis_rules(
            DEFAULT_RULES):
        assert_as_exact(jax.jit(dew), jax.jit(stated), draw,
                        f'{form} rows over {owner}, {devices} devices{", laid" if laid else ""}', seeds=seeds)


@pytest.mark.parametrize('form', ['fp8_192', 'mxfp8'])
def test_an_expert_layer_over_an_fp8_releases_values_holds_its_codes_across_its_derivative(form):
    """An expert layer whose rows no step of an FP8 release's codes takes (`coded_rows.codes_take`: blocks
    of 192 inputs, or MXFP8's) multiplies the release's values made for each product alone, inside it and
    again inside its derivative (`declared.held_values`): what the derivative saves is the codes, a byte a
    value, never a bank of values, which a scanned run holds for every layer (384 MiB a projection a layer
    at 128 experts of 2,048 by 768)."""
    width, inner, tokens, experts = 384, 256, 23, 4
    rng = np.random.default_rng(0xF8D3)
    indices = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)
    routed = jnp.asarray(rng.dirichlet(np.ones(2), tokens), jnp.float32)
    names = {'gate_proj': (width, inner), 'up_proj': (width, inner), 'down_proj': (inner, width)}
    banks = {name: _scaled_bank(rng, *sizes, experts) for name, sizes in names.items()}
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format=form,
                      dtype=jnp.bfloat16)
    x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)

    def run(x):
        return layer.apply(_expert_banks(banks), x, routed, indices)

    with nn.logical_axis_rules(DEFAULT_RULES):
        held = [aval for aval in saved_past_arguments(run, x)
                if aval.size >= inner * width and jnp.dtype(aval.dtype).itemsize > 1]
    assert not held, held


@pytest.mark.parametrize('form, depth, rows', [
    *(pytest.param(form, 2880, None, marks=pytest.mark.mesh(devices=2))
      for form in ('fp8_192', 'fp8_128', 'fp8')),
    pytest.param('fp8_128', 4096, None, marks=pytest.mark.mesh(devices=2)),
    pytest.param('fp8_128', 2880, 'fsdp', marks=pytest.mark.mesh(devices=4))],
    ids=['192-cut', '128-cut', 'row-cut', '128-whole-blocks', '128-cut-rows-split'])
def test_rows_an_explicit_axis_splits_round_as_they_do_whole(form, depth, rows):
    """Rows `[32, depth]` whose depth an Explicit tensor axis splits in two, beside an fsdp axis splitting
    them (`rows`) or none: round as the rows do whole (`coded_rows.coded_rows`), forward and along a
    direction. 2,880 inputs split inside a block of 192 or 128 inputs or the row's one, whose largest
    magnitude lies on the second device, each block the split cuts at its largest over both devices' parts,
    where JAX's Explicit types refuse the split rows cut into blocks a device holds none of whole; each
    device's share laid in zeros placed as its rows lie over fsdp (row 21854). 4,096 split into whole blocks
    of 128, each device's blocks' scales its own, no row's one scale read of them (row 21853). Their values in
    fp32, each code times its block's scale in one rounding, which a scale apart from the whole rows' would
    move."""
    from jax.sharding import AxisType, NamedSharding

    from dew.nn.coded_rows import coded_rows

    rng = np.random.default_rng(0x2880)
    x = jnp.asarray(rng.standard_normal((32, depth)), jnp.bfloat16).at[:, depth // 2 + 60].set(40)
    moved = jnp.asarray(rng.standard_normal((32, depth)), jnp.bfloat16)

    def coded(x, moved):
        return jax.jvp(lambda x: coded_rows(x, form, jnp.float32), (x,), (moved,))

    whole = jax.jit(coded)(x, moved)
    names = ('tensor',) if rows is None else (rows, 'tensor')
    mesh = jax.make_mesh((2,) * len(names), names, devices=jax.devices()[:2 ** len(names)],
                         axis_types=(AxisType.Explicit,) * len(names))
    with jax.set_mesh(mesh):
        split = NamedSharding(mesh, jax.sharding.PartitionSpec(rows, 'tensor'))
        held = jax.jit(coded)(jax.device_put(x, split), jax.device_put(moved, split))
    jax.tree.map(lambda found, wanted: np.testing.assert_array_equal(np.asarray(found), np.asarray(wanted)),
                 held, whole)
