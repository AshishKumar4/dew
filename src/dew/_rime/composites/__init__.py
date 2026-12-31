"""StableHLO `rime.*` composite emitters with exact portable JAX decompositions.

Each function emits a `stablehlo.composite` op (`version=1`) via `jax.lax.composite`
whose name, operand order, result order, and attribute types match `librime_xla.so`
(`rime-xla/src/stage4_{rows,families,gemm,attention,recurrence}.rs`) and
`RimeCompositeRewriter` (`rime_composite_rewriter.cc`).

On GPU builds loading `librime_xla.so` from the `rime` wheel, XLA rewrites each admitted
`rime.*` composite into a native `CustomKernelThunk` (with TMA, PDL, and cluster launches).
On CPU, TPU, or declined shapes, XLA inlines the exact portable decomposition body.

Each family is imported from its own module (`common`, `attention`, `chunked`, `gemm`, `recurrence`,
`rows`, `walks`), never through this package, which imports none of them: a caller of one family loads
no other, so a change to one reaches only the tests that import it (the test cache keys a row by the
top level of every module it imports; re-exported here, every family sat in about 78% of the suite's
rows)."""
