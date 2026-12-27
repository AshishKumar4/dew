"""The narrow copies' check-1 matrix (tests/kernel_matrix.py): a decoder's training steps that read their
weights through the copies the update writes (`dew.training.narrow`, `narrow_copies` on) on par with the
same steps casting each weight in the forward (`narrow_copies` off).

Each cell trains a tied decoder computing in the case's narrow dtype over fp32 parameters, through the
public trainer as a run does, its layers plain or scanned over their stacked weights, each update one step
or a window of two microbatches (accumulated, or one batch read in two parts), two updates of AdamW on a
drawn batch. The losses and every parameter after the updates are held to the run with the copies off
(check 1), from the same decoder computing in float64 from the same parameters widened, on the CPU.
The projections use copies. The tied table's lookup reads the master and its head takes a copy only
when the product rounds its operands to bf16.
"""

import functools

import jax
import jax.numpy as jnp
import optax
from arm_arithmetic import ahead_on_the_host
from interop_support import token_draw
from kernel_matrix import AXES, matrix_cell
from reference_error import as_given, assert_as_exact

from dew.batch import TEXT_KEY
from dew.nn.kernels import generation
from dew.nn.precision import rounds_to_bf16
from dew.training.narrow import held_copies

SEEDS = 8
CHOICES = frozenset({"narrow_copies", "layer_scan"})
KERNELS = {}
"""Both choices govern the step itself, outside kernel selection."""
ROWS, LENGTH, VOCAB = 16, 9, 64
"""A drawn batch's rows and their tokens, and the decoder's vocabulary: two microbatches' whole rows on each
of the test mesh's eight row shards."""
WINDOWS = {"one": {}, "accumulated": {"accumulation": 2}, "split": {"split": 2}}
"""The trainer's arguments of each value of the `window` axis: one microbatch an update, two accumulated, or
one batch read in two parts."""
STEPS = 2
"""Updates each run takes."""
_drawn = token_draw(2184, VOCAB, (ROWS, LENGTH), low=1)
"""A seed's batch of tokens, clear of the pad id."""


def _compiled(case: dict[str, str], copies: bool, state=None, *, cpu=None):
    """Compile against one shared start. A default device alone cannot place a trainer's mesh."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training import MeshSpec, Trainer

    scanned = case["form"] == "scanned"
    mesh = MeshSpec() if cpu is None else MeshSpec().build([cpu])
    dtype = jnp.dtype(case["dtype"]) if cpu is None else jnp.float64
    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=4 if scanned else 2, num_heads=2,
                              num_kv_heads=1, mlp="swiglu", mlp_features=64, max_seq_len=16, qk_norm=True,
                              tie_embeddings=True, dtype=dtype)
    objective = LMObjective(model, seq_len=LENGTH - 1, pad_id=0)
    with generation.chosen(narrow_copies="on" if copies else "off", layer_scan=case["form"]):
        trainer = Trainer(objective, optax.adamw(1e-2), key=jax.random.key(0),
                          mesh=mesh, **WINDOWS[case["window"]])
        if state is None:
            state = trainer.initial_state()
        return state, trainer.compile(state, {TEXT_KEY: jnp.asarray(_drawn(0)[0])})


@functools.cache
def _copied(dtype: str, form: str, window: str) -> bool:
    """Does the trainer actually keep copies? Cache just the answer across GPU generations."""
    case = {"dtype": dtype, "form": form, "window": window}
    state, step = _compiled(case, copies=True)
    return bool(held_copies(step(state, {TEXT_KEY: jnp.asarray(_drawn(0)[0])})[0].compute))


def supported(case: dict[str, str]) -> bool:
    """Whether the copies serve `case` (tests/kernel_matrix.py): its run reads some weight through a copy
    (`_copied`). The copies' analysis reads the step's program, not the device it lowers for, so every
    generation's answer is this host's."""
    return _copied(case["dtype"], case["form"], case["window"])


CASES = (
    ('sm90', 'bfloat16', 'plain', 'one'),
    ('sm90', 'float16', 'scanned', 'accumulated'),
    ('sm80', 'bfloat16', 'scanned', 'split'),
    ('sm80', 'float16', 'plain', 'one'),
    ('sm90', 'float16', 'plain', 'split'),
    ('sm80', 'bfloat16', 'plain', 'accumulated'),
    ('sm90', 'bfloat16', 'scanned', 'one'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the copies serve
(`kernel_matrix.covering("narrow_copies")`, regenerated where the axes or the copies' support change)."""


@jax.jit
def _wide(state):
    """Widen the actual floating leaves on the host, preserving the random key and integer clocks."""
    return jax.tree.map(lambda leaf: leaf.astype(jnp.float64)
                        if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, state)


@jax.jit
def _fresh(state):
    """The step donates its inputs. Make one copy for each draw."""
    return jax.tree.map(jnp.copy, state)


def _run(state, step, *, expected=None):
    """A compiled arm, retained for just this case and reused across its draws."""
    @as_given
    def run(tokens):
        current, losses = _fresh(state), []
        for _ in range(STEPS):
            current, loss, *_ = step(current, {TEXT_KEY: jnp.asarray(tokens)})
            losses.append(jnp.reshape(loss, ()))
        assert held_copies(current.compute) == (expected or {})
        return {"losses": jnp.stack(losses),
                "params": jnp.concatenate([jnp.ravel(leaf) for leaf in jax.tree.leaves(current.variables)])}
    return run


@matrix_cell("narrow_copies", CASES)
def a_narrow_copy_training_run_is_on_par(case: tuple[str, ...]) -> None:
    """The case's training run on its GPU through the narrow copies on par with the forward's own casts
    (check 1): the losses and every parameter after two AdamW updates, from the decoder in float64 on the
    CPU. Check the copies of those same steps, including whether the head takes the tied table's."""
    combination = dict(zip(AXES["narrow_copies"], case, strict=True))
    start, step = _compiled(combination, copies=True)
    dtype = jnp.dtype(combination["dtype"])
    tied = rounds_to_bf16(dtype)
    expected = {tuple(key.key for key in path): dtype
                for path, _ in jax.tree_util.tree_leaves_with_path(start.variables["params"])
                if path[-1].key == "kernel" or (tied and path[-1].key == "embedding")}
    reference = _run(*_compiled(combination, copies=False, state=start))
    cpu = jax.devices("cpu")[0]

    @functools.cache
    def on_host():
        # A CPU redraw of the same seed can differ from the GPU's initialization.
        initial = _wide(jax.device_put(start, cpu))
        return _run(*_compiled(combination, copies=False, state=initial, cpu=cpu))

    @as_given
    def truth(tokens):
        with jax.enable_x64(new_val=True), ahead_on_the_host(wherever=True):
            return on_host()(jax.device_put(tokens, cpu))

    assert_as_exact(_run(start, step, expected=expected), reference, _drawn, "-".join(case),
                    seeds=SEEDS, truth_fn=truth)
