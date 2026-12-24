"""Native Check 1 for the gated MLP matrix and named routes at a published model width."""

import kernel_matrix
import pytest
from gpu_flow import cells_of, in_parts, parted, run_cells

MATRIX_PARTS = 2


@pytest.mark.gpu(reason="the gated MLP matrix must execute both fused forms on their native GPUs")
@pytest.mark.generations("sm90", "sm100")
@in_parts(MATRIX_PARTS)
def test_the_gated_mlp_matrix_holds_on_this_gpu(part):
    run_cells(parted(cells_of(kernel_matrix.check("gated_mlp")), part, MATRIX_PARTS))


