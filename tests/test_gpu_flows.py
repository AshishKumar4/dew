"""The GPU tier's model flows (G14: no unit tests on GPUs; row 5461's covering set): each
model family that takes a distinct default route on a GPU, its training step and decode loop on par with
the reference path's against float64 truths (tests/model_flows.py).

Each flow runs twice in the tier: in its part's prepare (`DEW_TIER_PREPARE=1`, on the node's CPU), which
computes its truths and compiles its programs for the node's GPU in a process of their own, started under
their XLA flags (`model_flows.prepared_apart`), and in its part's run, which loads them and judges; a flow
whose prepare did not write them is red, naming what is missing. A test prepares a flow's kinds one after
another in one process, a heavy flow's each apart and light flows of one variant together
(`model_flows.prepares`), each later compile reading what the earlier ones left. A variant is a process:
XLA parses its flags once a process, so the tier prepares and runs this file once in the lane's process
and once in a user's (`lane_environment.USERS_ARITHMETIC`), each flow in the process of its variant
alone."""

import model_flows
import pytest
import tier_wire

pytestmark = [pytest.mark.gpu(reason="each family's own GPU kernels, from programs compiled for this GPU"),
              pytest.mark.prepares]


@pytest.mark.parametrize("prepare", [
    pytest.param(prepare, marks=() if prepare.lane else pytest.mark.users_process, id=prepare.name)
    for prepare in model_flows.prepares()])
def test_a_model_trains_and_decodes_on_its_gpu_routes(prepare, monkeypatch, record_property):
    """The programs of `prepare` (`model_flows.prepares`: a flow's training step, its decode loop or
    forward, each a flow's program `kind`), in a process of their variant (a user's flows marked
    `users_process`, which run where the process computes as a user's does alone, tests/conftest.py):
    prepared where this process prepares, what each prepare took reported (`prepare_seconds`,
    `prepare_peak_bytes`, `prepare_written_bytes` by program), else each run, its process held to its flags
    and precision first (`model_flows.held_process`), its device's peak bytes reported (`peak_bytes` by
    program). A site its first stage leaves undecided draws its second in its run, from the programs its
    prepare compiled (`truths_ahead`)."""
    if tier_wire.preparing():
        took = model_flows.prepared_apart(prepare)
        if not any(took.values()):
            pytest.skip(f"{prepare.name}: no native kernel claims a route it is for on the node's GPU")
        for program, measures in took.items():
            for name, value in (measures or {}).items():
                record_property(f"prepare_{name} {program}", value)
        return
    ran = False
    for name, kind in prepare.programs:
        flow = model_flows.flow_named(name)
        if model_flows.portable_here(flow):
            continue
        model_flows.held_process(flow)
        # The flags its programs were compiled under, which a load holds them to (`BuildTarget.held`): the
        # process's own but the host backend's, which compute nothing of the GPU's programs.
        monkeypatch.setenv("XLA_FLAGS", model_flows.flow_flags(flow))
        record_property(f"peak_bytes {name} ({kind})", model_flows.run(flow, kind))
        ran = True
    if not ran:
        pytest.skip(f"{prepare.name}: no native kernel claims a route it is for on this GPU (its prepares' "
                    "records)")
