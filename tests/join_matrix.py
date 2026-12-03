"""The joined projections' check-1 matrix (tests/kernel_matrix.py): a layer's training step with two of its
projections of one input run as one GEMM on par with the same layer's projections apart.

Each cell runs a layer as a model's block does, the forward and its reverse mode in one program: a gated MLP,
whose gate and up projections the join `gate_up` runs as one, a gated delta net, whose b and a projections the
join `delta_gates` does (`dew.nn.joined.JOINS`, one mechanism, one selector each), or an attention layer,
whose query, key and value projections of unequal widths `qkv` runs side by side (`dew.nn.joined.BESIDE`: one
`gemm` of their columns, its forward one launch or each product its own as the grouped selector takes it, its
input gradient one chained launch, the template named). The
output and the gradients of its input and every parameter (`reference_error.with_gradients`, a drawn
cotangent) are held to the layer with the join named apart (`generation.chosen`, check 1) from the layer in
float64 with them apart, as tests/test_joined.py holds a join.

The kernels under test are the joins', named `joined` where the cells run them (the selector's own pick is the
projections apart where the join measured no faster on the generation, `dew.nn.joined.JOINED_FASTER`): the
cells' `CHOICES` are `gate_up`, `delta_gates` and `qkv`, a cell running its own. Every other choice a layer
reports (the products' `grouped_matmul`, the gated product's `swiglu`, the delta net's `rms_norm`,
`short_conv` and `gated_delta_rule`, the attention layer's `attention`) runs at XLA, and the fused MLP's
`gated_mlp` apart, each named in the cell (`UNFUSED`), so the layer's other kernels leave the join's check as
it is.

What the route serves is read from the join's own selector: the layer traced for its shapes as the case's
generation with the join named, the route its choice reports for the layer's projections
(`joined.join_case`: plain Dense layers of one width, bias, dtype and precision, holding their own kernels)
the `joined` kernel, not the projections apart a failed requirement hands them to. An axis a join's layer has
no use of (a delta net has no gated product, bias or gate multiplier, an attention layer no gated product or
gate multiplier) takes its one value that says so, `none` or `plain`, and no other.
"""




ROWS, FEATURES, HIDDEN = (2, 128), 256, 384
"""The layer's input `[batch, tokens]` rows, the features it reads and writes, a gated MLP's hidden width."""
HEADS, HEAD_WIDTH = (2, 4), 64
"""A gated delta net's key and value heads, and the width of each head's key and value; an attention
layer's key heads and query heads (its query, key and value projections 256, 128 and 128 wide)."""


