"""A template's instruction families (`dew.nn.kernels.templates.mosaic.Family`) as an identity states them."""

import json

import jax.numpy as jnp

from dew._stated import stated
from dew.nn.kernels.templates import bundles, mosaic_sm90, mosaic_sm100, mosaic_tpu, placed


def test_a_template_family_is_stated_by_its_class_and_its_turns():
    """Each family a template's kernels run on, wgmma's, tcgen05's, mma.sync's and the TPU's, is stated by its
    class and its fields (`dew._stated`), the tcgen05 rings at one accumulator turn apart from them at two and
    turned back to two the rings themselves: a kernel derivative's glue span closing over one (a recurrence's
    backward, `recurrence.template.mosaic_rule`) is keyed, where its family held no statement and each was
    traced again at every call (seven of a frontier step's spans)."""
    rings = mosaic_sm100.RINGS
    composed = (family for group in bundles.groups("sm120", jnp.bfloat16) for family in group)
    families = tuple({id(family): family for family in (
        mosaic_sm90.WGMMA, mosaic_sm90.FED, rings, rings.turned(1), mosaic_sm100.PAIR, mosaic_sm100.CHUNKS,
        placed.ROWS, mosaic_tpu.MXU, *composed)}.values())
    statements = [json.dumps(stated(family, f"family {index}")) for index, family in enumerate(families)]
    assert len(set(statements)) == len(statements), statements
    assert rings.turned(1).turned(2) is rings
    assert stated(rings.turned(1), "turned") == stated(rings.turned(1), "turned again")
