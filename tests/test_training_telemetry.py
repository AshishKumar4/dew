"""Training telemetry describes the admitted optimizer work and its checkout."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact

from dew.data.dataset import Loader
from dew.objectives import Aux, Objective
from dew.training import Trainer


class ComplexSquared(Objective):
    """A real loss whose optimizer input has `width` complex coordinates, as an SSM's can."""

    def __init__(self, width=2):
        self.width = width

    def fresh_variables(self, key, held):
        return {'params': {'weight': jnp.zeros(self.width, jnp.complex64)}}

    def loss(self, variables, batch, step):
        error = variables['params']['weight'] - batch['target']
        return jnp.mean(jnp.sum(jnp.abs(error) ** 2, axis=-1)), Aux({})


class Repeated:
    """One batch over and over, with its position, which a checkpoint saves."""

    def __init__(self, batch):
        self.batch, self.index = batch, 0

    def __iter__(self):
        return self

    def __next__(self):
        self.index += 1
        return self.batch

    def get_state(self):
        return json.dumps(self.index).encode()

    def set_state(self, state):
        self.index = json.loads(state)


COMPLEX_SEEDS = 8
"""Check 1's declared seeds for the complex descent, sized by `seeds_for` (2026-10-21, on armada)."""


COMPLEX_WIDTH = 64
"""The drawn targets' complex coordinates: enough for a few seeds to resolve the factor."""


def complex_target(seed: int) -> tuple[np.ndarray]:
    """A target of COMPLEX_WIDTH complex coordinates, each part drawn from a unit normal."""
    parts = np.random.default_rng(seed).normal(size=(2, COMPLEX_WIDTH))
    return ((parts[0] + 1j * parts[1]).astype(np.complex64),)


def parts(value):
    """A complex array as its real and imaginary parts, stacked: what check 1 compares."""
    value = np.asarray(value)
    return np.stack([value.real, value.imag])


@pytest.mark.parametrize('accumulation', [1, 2])
def test_complex_weights_descend_and_resume_where_the_whole_run_lands(tmp_path, monkeypatch, accumulation):
    """A real loss of complex weights descends. JAX's gradient of a real function of a complex
    weight is the conjugate of its steepest ascent, so the optimizer takes its conjugate: SGD at
    0.1 on |w - t|^2 moves w by -0.2 (w - t) each update, w_k = t (1 - 0.8^k). The committed norm is
    the gradient's Euclidean norm, 2|t| at w = 0, and a run a scheduler's notice reaches at its first
    step stops where its first update's window closes, and resumed from there lands where the whole run
    does."""
    import signal

    from dew.training import Checkpoints
    from dew.training._fit import FitRun
    from dew.training.runtime import Preempted

    between_steps = FitRun.boundary

    def noticed(run: FitRun) -> bool:
        signal.raise_signal(signal.SIGTERM)  # the scheduler's notice, before the run's first step boundary
        return between_steps(run)

    target = np.array([1 + 2j, 3 + 4j], np.complex64)
    untracked = Trainer(ComplexSquared(COMPLEX_WIDTH), optax.sgd(.1), key=0,
                        accumulation=accumulation)

    def fit(steps, target=target, directory=None, sink=None):
        trainer = untracked if directory is None and sink is None else Trainer(
            ComplexSquared(), optax.sgd(.1), key=0, tracker=sink, accumulation=accumulation,
            checkpoints=None if directory is None else Checkpoints(str(directory)))
        batch = {'target': np.broadcast_to(target, (8, len(target)))}
        data = Loader(lambda partition: Repeated(batch), None, None, 8)
        return trainer.fit(data, steps=steps * accumulation, log_every=accumulation,
                           checkpoint_every=None if directory is None else accumulation)

    sink = RecordingTracker()
    weight = np.asarray(fit(4, sink=sink).variables['params']['weight'])

    # The same four updates in Optax's own loop over the same batch, complex64 as the trainer's, and
    # the closed form in complex128, which both are held to over drawn targets (check 1), real and
    # imaginary parts alike. Optax descends a complex weight along its gradient's conjugate, JAX's
    # gradient of a real loss being the conjugate of its steepest ascent (row 4496: unconjugated, the
    # reference ascended).
    @jax.jit
    def optax_descent(target):
        batch = {'target': jnp.broadcast_to(target, (8, COMPLEX_WIDTH))}

        def update(carry, _):
            weight, state = carry
            loss = ComplexSquared().loss
            grads = jnp.conj(jax.grad(lambda w: loss({'params': {'weight': w}}, batch, None)[0])(weight))
            updates, state = optax.sgd(.1).update(grads, state, weight)
            return (optax.apply_updates(weight, updates), state), None

        start = jnp.zeros(COMPLEX_WIDTH, jnp.complex64)
        (weight, _), _ = jax.lax.scan(update, (start, optax.sgd(.1).init(start)), None, length=4)
        return weight

    assert_as_exact(as_given(lambda target: parts(fit(4, target).variables['params']['weight'])),
                    as_given(lambda target: parts(optax_descent(target))), complex_target, "complex descent",
                    seeds=COMPLEX_SEEDS,
                    truth_fn=as_given(
                        lambda target: parts(np.asarray(target, np.complex128) * (1 - 0.8 ** 4))))
    norms = {step: scalars['train/grad_norm'] for step, scalars in sink.scalars
             if 'train/grad_norm' in scalars}
    assert norms[accumulation] == pytest.approx(np.sqrt(120.))
    with monkeypatch.context() as patched, pytest.raises(Preempted) as stopped:
        patched.setattr(FitRun, 'boundary', noticed)
        fit(4, directory=tmp_path)
    assert stopped.value.step == accumulation
    resumed = fit(4, directory=tmp_path).variables['params']['weight']
    np.testing.assert_array_equal(np.asarray(resumed), weight)


STOPPED_AT_START = """import signal
import sys

import numpy as np
import optax

from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import Checkpoints, Trainer
from dew.training.runtime import Preempted


def noticed(row):
    if row["at"] == 0:
        signal.raise_signal(signal.SIGTERM)  # the scheduler's notice, as the start reads its first batch
    return {"text": row["text"]}


rows = [{"at": index, "text": (np.arange(9, dtype=np.int32) + index) % 16} for index in range(8)]
model = CausalTransformer(vocab_size=16, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
                          max_seq_len=16)
checkpoints = Checkpoints(sys.argv[1])
chain = Memory(rows).map(noticed).repeat().batch(8)
try:
    Trainer(LMObjective(model, seq_len=8), optax.sgd(0.1), key=0, checkpoints=checkpoints).fit(
        compile(chain, read="streamed", loading=Loading(workers=0, threads=1, read_buffer=1)), steps=2,
        checkpoint_every=1, log_every=100)
except Preempted as stopped:
    print(stopped.step, checkpoints.latest)
    raise
"""


def test_a_notice_reaching_a_run_as_it_plans_stops_it_there_with_nothing_trained(tmp_path):
    """A scheduler's notice that reaches a run while its start plans and compiles its programs stops it at the
    next program it would plan, every process alike: it ends preempted at the step it started from, with no
    update and no checkpoint written, where it went on compiling until its first step (a pool) or died of the
    signal (one process)."""
    import subprocess
    import sys

    from dew._pool import PREEMPTED_EXIT

    ran = subprocess.run([sys.executable, "-c", STOPPED_AT_START, str(tmp_path / "run")], capture_output=True,
                         text=True, check=False, timeout=600)
    assert ran.returncode == PREEMPTED_EXIT, (ran.returncode, ran.stderr[-3000:])
    assert ran.stdout.splitlines()[-1].split() == ["0", "None"]


NOTICED_PAST_ITS_LAST_CHECK = """import signal

from dew.training._fit import FitRun
from dew.training.startup import Startup

run = FitRun(0.0, Startup(), current=3)


def start():
    signal.raise_signal(signal.SIGTERM)  # the notice, as the start compiles its last program
    return "trained"


print(run.noticed_start(start), run.preempted)
"""


def test_a_notice_reaching_a_run_as_its_start_compiles_its_last_program_stops_it_before_its_first_step():
    """A notice that reaches a run past the last point its start plans a program at, as it compiles its last,
    stops it as the start ends, preempted at the step it started from, where it went on to train, committing
    a whole window before its next check."""
    import subprocess
    import sys

    ran = subprocess.run([sys.executable, "-c", NOTICED_PAST_ITS_LAST_CHECK], capture_output=True, text=True,
                         check=False, timeout=600)
    assert ran.returncode == 0, ran.stderr[-3000:]
    assert ran.stdout.splitlines()[-1].split() == ["None", "3"]
