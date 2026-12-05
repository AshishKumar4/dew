"""The operations that place a value on a mesh and leave it as it is (`PLACEMENTS`): what a tile's layout
rules (`templates.layout`) and the algebra's walk of a program (`dew.algebra.forms`) read as the identity.
A leaf: JAX's primitives alone, so a derivation's code digest holds them and not the layout rules'
(`dew._code`)."""

import jax
import jax.extend.core as jax_core

PLACEMENTS = (jax_core.primitives.reshard_p, jax.lax.sharding_constraint_p)
"""The operations that place a value on a mesh and leave it as it is (each output its operand): a tile is
placed already, so each is the identity where one is transposed (`templates.layout._placed`) or walked
(`dew.algebra.forms`): a GPU's trace of a plain program's attention holds a reshard in its score hook's
nested call (rows 9570 and 9571)."""
