"""Biased, interleaved experts use the same dropless transport as gated experts."""

from pathlib import Path

import pytest
from moe_support import assert_exchange_across_processes


@pytest.mark.mesh
def test_biased_router_updates_pool_across_two_real_cpu_processes(tmp_path):
    """GPT OSS's experts trained three Adam steps over two real CPU processes' exchange are the one-process
    dispatch's, each leaf within its bar (`moe_biased_exchange_worker.compared`): 3e-5 in fp32; in bf16 the
    first step's loss and output within 3e-5 beyond what the combined exchange's partial sums, rounded for
    their trip back, move them, and every other leaf within check 1's factor of that dispatch's distance
    from fp32."""
    worker = Path(__file__).with_name('moe_biased_exchange_worker.py')
    assert_exchange_across_processes(worker, tmp_path, 1.0)
