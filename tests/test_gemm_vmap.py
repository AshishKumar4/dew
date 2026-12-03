"""A GEMM over vmapped operands (`gemm.gemm` under `jax.vmap`): its batch dimensions folded into one
launch's groups, its singleton-group sides and named kernel kept, and an unfolded call's named kernel
lowered."""





