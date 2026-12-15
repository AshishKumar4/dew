"""The positional-causality walk of a traced program (`dew.interop.sequence_causality`)."""

import jax
import jax.numpy as jnp

from dew.interop.sequence_causality import causality_refusal


def test_a_program_holding_reverse_scans_is_walked_and_their_suffixes_refused():
    """A program reading its tokens through a scan's prefix sums, a reverse scan's suffix sums, and the prefix
    scan's pullback of its own sums (a reverse scan JAX's transpose writes): the walk reads each scan's
    constants and carries as JAX groups its operands (`programs.scan_counts`, a pytree's among them), the
    prefix causal and each suffix refused for reading later positions; it read a pytree's groups as a
    tuple's and raised."""
    def scanned(x, *, reverse: bool):
        _, sums = jax.lax.scan(lambda carry, row: (carry + row, carry + row), jnp.zeros(x.shape[0]), x.T,
                               reverse=reverse)
        return sums.T

    def program(tokens):
        x = tokens.astype(jnp.float32)
        prefix, pull = jax.vjp(lambda x: scanned(x, reverse=False), x)
        return prefix, scanned(x, reverse=True), pull(prefix)[0]

    closed = jax.make_jaxpr(program)(jnp.zeros((2, 6), jnp.int32))
    assert causality_refusal(closed, 0, 6, [0]) is None
    for output in (1, 2):
        refusal = causality_refusal(closed, 0, 6, [output])
        assert refusal is not None and "later position" in refusal, (output, refusal)
