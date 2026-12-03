"""Dew's own continuous-batching server as a rollout server.

A push lands between steps and later submissions report its version; the
served tree keeps the server's precision; a refused request raises at
submission and leaves the rest running; a draw that fails its checks fails
its future instead of leaving it pending; a submission does not wait for a
step.
"""

import threading

import jax
import pytest

from dew.inference import NativeRolloutServer, TextGeneration
from dew.inference.serving import Server
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.rl import GRPOObjective
from dew.sampling import Sampling

VOCAB = 13
EOS = 12
BUDGET = 4
SAMPLING = Sampling(temperature=1.0, eos_token_ids=EOS)


def objective():
    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=64, dtype="float32")
    return GRPOObjective(model, seq_len=9)


@pytest.fixture
def native_server():
    target = objective()
    params = target.init(jax.random.key(0))
    server = NativeRolloutServer(
        Server.from_task(TextGeneration(target.model, params, None, sampling=SAMPLING), slots=2, capacity=64)
    )
    yield server
    server.close()


def test_a_refused_request_raises_at_submit_and_the_native_server_keeps_serving(native_server):
    running = native_server.submit([1, 2, 3], 40, key=1)
    with pytest.raises(ValueError):
        native_server.submit(list(range(1, 11)) * 6, 10, key=2)
    assert len(running.result(timeout=120).tokens) >= 1
    assert native_server.submit([4, 5], 3, key=3).result(timeout=120).prompt == (4, 5)


def test_a_submission_does_not_wait_for_the_step_under_way(native_server):
    """Draws submitted while another thread holds the engine's step return at
    once, and are served once the step ends."""
    # A rollout source submits a batch's draws one after another; each waiting
    # for a step made one-turn RLVR eight times slower (ledger 518).
    stepping, done = threading.Event(), threading.Event()

    def held():
        stepping.set()
        done.wait()

    def step_under_way():
        # What the engine runs between two steps holds its step as a step does.
        native_server.engine.reload(held)

    holder = threading.Thread(target=step_under_way)
    futures = []
    submitter = threading.Thread(target=lambda: futures.extend(
        native_server.submit([1, 2, 3], BUDGET, key=seed) for seed in range(4)))
    try:
        holder.start()
        stepping.wait()
        submitter.start()
        submitter.join(timeout=60)
        returned = not submitter.is_alive() and len(futures) == 4
    finally:
        done.set()
        holder.join()
        submitter.join()
    assert returned
    assert all(future.result(timeout=120).prompt == (1, 2, 3) for future in futures)
