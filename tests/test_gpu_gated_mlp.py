"""Native Check 1 for the gated MLP matrix and named routes at a published model width."""

import kernel_matrix
import pytest
from gpu_flow import in_parts, parted, run_cells

MATRIX_PARTS = 2


@pytest.mark.gpu(reason="the gated MLP matrix must execute both fused forms on their native GPUs")
@kernel_matrix.on_its_gpus("gated_mlp")
@in_parts(MATRIX_PARTS)
def test_the_gated_mlp_matrix_holds_on_this_gpu(part):
    """Every cell of the gated MLP's matrix on its own GPU; none while no call reaches its fused forms (row
    19962), which no GPU tier then schedules."""
    run_cells(parted(kernel_matrix.cells_on("gated_mlp", "gpu"), part, MATRIX_PARTS))


