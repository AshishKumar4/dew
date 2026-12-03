"""Biased, interleaved experts use the same dropless transport as gated experts."""

from pathlib import Path

import pytest
from moe_support import assert_exchange_across_processes


@pytest.mark.mesh
def test_biased_router_updates_pool_across_two_real_cpu_processes(tmp_path):
    worker = Path(__file__).with_name('moe_biased_exchange_worker.py')
    assert_exchange_across_processes(worker, tmp_path, 3e-5)


