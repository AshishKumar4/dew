"""MeanFlow against Gsunshine/meanflow's own `forward`
(`tools/meanflow_reference.py`), and the objective and interval sampling
built around it."""



import jax
import jax.numpy as jnp
import numpy as np
from arm_arithmetic import ahead_on_the_host
from arm_store import ShapedAlike
from float64_replay import float64_replay
from model_support import attending, under_kernels
from reference_error import assert_as_exact

from dew.diffusion import presets
from dew.inputs import CharTable, Condition, Field, InputSpec
from dew.nn.backbones import SimpleDiT
from dew.objectives.base import Step
from dew.objectives.diffusion.few_step import MeanFlowObjective

CLASSES = 10


def objective(**fields):
    model = SimpleDiT(patch_size=2, emb_features=16, num_layers=1, num_heads=2, mlp_ratio=1, interval=True)
    inputs = InputSpec(
        Field("image", (4, 4, 3)), {"textcontext": Condition(CharTable.from_pretrained("char_table"))}
    )
    return MeanFlowObjective(model, presets.MeanFlow()(), inputs, **fields, ema_decay=None)


MEANFLOW_SEEDS = 8
"""Check 1's declared seeds for a MeanFlow step through a fused attention kernel, sized paired on the GPUs
the site runs on (`seeds_for` with the fused step as `dew_fn`, its confirming block; `meanflow_case`): 8 for
Triton's kernel and for cuDNN's on an A100 and a GH200 alike (node receipts UB-MEANFLOW-SEEDS-a100 and
-gh200, 11-11), where every weight drawn at a flat 0.3 had sized 128."""


def meanflow_case(kernel: str):
    """The site of a MeanFlow step through the fused attention `kernel`: `(dew, reference, truth, draw)`,
    the step through `kernel` and through xla, both in bf16, and the xla step's program, its products XLA's
    dots, replayed in float64 (`float64_replay`), each the step's loss and every parameter's gradient as a
    function of a draw's weights, images and the step's raw key, which draws the step's times and noise.

    A draw's weights are the model's own initializers' at the draw's key, each matrix that initializes to
    zero drawn as a lecun-normal matrix of its shape: adaLN-Zero's modulation and output start at zero,
    where attention reaches neither the output nor any gradient (ledger 789). Every leaf drawn at a flat
    0.3 instead made the output's derivative in time 2e7 to 1.3e8 (its Fourier time features, 2 pi 16 a
    unit time, through gains a trained or initialized model has not), where one float32 rounding of the
    time moves the output by the gradient's own size: float32 determined no digit of the gradients, and
    check 1 judged no kernel (row 5469). At its initializers' scale the derivative is 1.3e5 to 2e5, a
    float32 step 0.4 to 0.8% from the truth in its worst leaf and a bf16 step 1.2 to 1.9%."""
    model = SimpleDiT(patch_size=2, emb_features=64, num_layers=1, num_heads=2, mlp_ratio=1, interval=True,
                      dtype="bfloat16")
    # Each a program of its own (row 6857): run op by op, the model's initializer, and check 1's one call
    # of each arm on a draw holding NumPy arrays (`reference_error._refuse_numpy_arms`), compiled over a
    # thousand small programs on the GPU a cell holds.
    # Its table drawn on the host, before its site, as a GPU tier part's prepare runs it (row 8028), and
    # NumPy's, so an arm states it alike wherever its prepare and its run place it (row 13298).
    with ahead_on_the_host():
        table = jax.device_get(CharTable.from_pretrained("char_table").params)
    inputs = InputSpec(Field("image", (16, 16, 3)),
                       {"textcontext": Condition(CharTable.from_pretrained("char_table", params=table))})

    def objective():
        # The objective made where it is used, from the parts an identity states: an objective, and its
        # process's schedule, holds no form a statement reads, so an arm closing over one ran unprepared on
        # every tier (row 13298).
        return MeanFlowObjective(model, presets.MeanFlow()(), inputs, ema_decay=None)

    tokens = objective().inputs.tokenize(["a", "b", "c", "d"] * 4)

    @ShapedAlike
    @attending("xla")
    @jax.jit
    def draw(seed):
        keys = jax.random.split(jax.random.PRNGKey(seed), 4)
        variables = objective().init(keys[2])
        leaves, tree = jax.tree.flatten(variables["params"])
        zeroed = jax.random.split(keys[3], len(leaves))
        params = jax.tree.unflatten(tree, [
            jnp.where(jnp.any(leaf != 0), leaf, (jax.random.normal(key, leaf.shape, leaf.dtype)
                                                  / np.sqrt(np.prod(leaf.shape[:-1]))).astype(leaf.dtype))
            if leaf.ndim >= 2 else leaf
            for key, leaf in zip(zeroed, leaves, strict=True)])
        pixels = jax.random.randint(keys[0], (16, 16, 16, 3), 0, 256).astype(jnp.uint8)
        # The variables whole, drawn on the draw's device, which an arm takes as its argument rather than
        # closing over a template placed where its prepare or its run places it.
        return {**variables, "params": params}, pixels, keys[1]

    def stepped(variables, pixels, key):
        batch = {"image": pixels, **tokens}
        step = Step(step=jnp.asarray(0), key=jnp.asarray(key), ema=None)
        task = objective()

        def loss_of(tree):
            return task.scalar_loss({**variables, "params": tree}, batch, step)[0]

        return jax.value_and_grad(loss_of)(variables["params"])

    # The truth's products XLA's dots: a GPU's template GEMM (an sm90's grouped product's Mosaic launch, as
    # its Dense layers' backward reaches it) is a launch whose body the replay does not open (row 13298).
    return (attending(kernel)(stepped), attending("xla")(stepped),
            under_kernels(attention="xla", grouped_matmul="xla")(float64_replay(stepped, compiled=True)),
            draw)


def agrees_with_xla(kernel: str) -> None:
    """A MeanFlow step through the fused attention `kernel` runs, and its loss and every parameter's
    gradient are on par with the xla kernel's (check 1) from the float64 truth (`meanflow_case`)."""
    dew, reference, truth, draw = meanflow_case(kernel)
    assert_as_exact(dew, reference, draw, f"MeanFlow step on {kernel}", seeds=MEANFLOW_SEEDS,
                    truth_fn=truth)


def meanflow_trains_through_a_fused_attention_kernel():
    """A fused attention kernel defines only its reverse-mode derivative, so MeanFlow's target JVP
    traces for forward mode (`forward_mode_attention`): a step through Triton's kernel and one through
    cuDNN's each agree with the xla kernel's (`agrees_with_xla`), under the cuda lane's
    --xla_gpu_deterministic_ops as the lane runs."""
    agrees_with_xla("triton")
    agrees_with_xla("cudnn")
