"""Check 2's native step witness for the recurrence template (row 2084, link 3): each record its launches
store between them, held inside its launch step's enclosure on the native records that step reads.

The template's launches already store a chunk's inverse less its unit diagonal `a`, its weighted keys `w` (the
solve), the memory it enters `h`, its corrected values `c` (the states), and its output `o` (the output);
`chunk_forward.kept_forward` returns them (`recorded`). For the gated delta rule with a decay a head, each
chunk and head (`chunk_step`):

1. `a` from the keys, write gates and log decays: the system `tril(beta (k k^T) exp2(g_s - g_t))`, inverted by
   doubling in its merges' staged dtype (`algebra.doubled`), stored as the call holds it;
2. `w`, and `u`'s enclosure, from the stored `a` (the operand its products stage): `x beta [exp2(g)] + a (x
   beta [exp2(g)])` (`algebra.weighted`);
3. `c` from `u`, the stored `w` and the memory entering: `u - w S` (`algebra.corrected`), the memory staged
   as `h` is stored;
4. the next chunk's `h` (the last chunk's final memory) from the carry, `c`'s fp32 values and the keys:
   `S exp2(g_last) + k^T (c exp2(g_last - g))` (`states._write_terms`, `carried`);
5. `o` from the queries, keys, `h` and `c`: `scale ((q h) exp2(g) + tril(q k^T exp2(g_s - g_t)) c)`
   (`algebra.chunk_scores`, `chunk_output`).

Under a decay a key dimension (Kimi delta attention's, `key_enclosures`) the pairs are the intra launch's,
each pair of sub-chunks' decay factored (`key_pairs`) and each sub-chunk's own pairs each their own decay
(`key_diagonal`), the weights gated by each key's own decay, the keys gated to the chunk's end, and each key
row of the memory decayed by its own.

Each enclosure is `interval_certificates`' outward interval arithmetic under the native contracts; this
module adds each log decay's base-2 prefix within `EXPONENT_BOUND` of its exact value (XLA's compensated
scan, `recurrence_algebra.prefix`; under a decay a key dimension the template's scan's high half alone, half
an fp32 unit further, `Exponents.of`), then the kernel's own roundings of its differences."""
