"""The layers' gates and gated norm in the chunked op (row 1967): a gated delta net's chunked call on the
hooks its decode token takes, and Kimi delta attention's decay's gate law, on par with the recurrence a token
at a time, and the recurrence template's output launch taking the norm (`templates.recurrence.output.Normed`),
on par with the norm after the launches."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, ONE_MULTIPROCESSOR, lowers
from reference_error import assert_as_exact

from dew.nn import norms
from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.kernels.templates import resources
from dew.nn.kernels.templates.recurrence import mainloop, template
from dew.nn.mixers.mamba2 import MambaRMSNormGated

EPILOGUE_BLOCKS = {'one value block': 64, 'two value blocks': 32}
"""The output launch's value blocks over a head's 64 values: the row its one block, normalized in registers
past the walk, and two, its blocks staged in the launch's own tile across the walk (`output._normed_read`)."""


def epilogue_draw(seed: int):
    """A bf16 delta rule over 128 tokens (two chunks) of two value heads, 64 keys and values each, its
    decays, write gates, sigmoid output gate and norm weight."""
    rng = np.random.default_rng([1967, 7, seed])

    def normal(*shape, scale=1.0, dtype=jnp.float32):
        return jnp.asarray(rng.standard_normal(shape) * scale, dtype)

    q, k = (normal(1, 128, 1, 64, scale=0.125, dtype=jnp.bfloat16) for _ in range(2))
    return (q, k, normal(1, 128, 2, 64, dtype=jnp.bfloat16), -jnp.abs(normal(1, 128, 2, scale=0.1)),
            jax.nn.sigmoid(normal(1, 128, 2)), normal(1, 128, 2, 64), 1 + normal(64, scale=0.1))


NORM_FORMS = {
    'norm before gate': {},
    'gate before norm, weight rounded': {'gate_first': True, 'rounded': True},
}
"""The epilogue's norm forms (`norms.OutputNorm`): Qwen3-Next's and Kimi's, and Mamba-2's
`MambaRMSNormGated`'s."""


def epilogue_norm(form: dict | None = None) -> norms.OutputNorm:
    """`epilogue_run`'s sigmoid-gated norm of `form` (`NORM_FORMS`), its output read back in bf16."""
    return norms.OutputNorm(1e-6, 'sigmoid', read_in='bfloat16', **(form or {}))


def epilogue_tiles(block: int, residents: resources.Residents | None = None) -> mainloop.Tiles:
    """`epilogue_run`'s tiles at the output launch's value `block`, its launches' programs a multiprocessor at
    most `residents`."""
    return mainloop.Tiles(32, 1, block_o=block, chunk=64, residents=residents or resources.Residents())


def epilogue_run(block: int, fused: bool, form: dict | None = None,
                 residents: resources.Residents | None = None):
    """The template's rule at the output launch's value `block` (`template.mosaic_rule`, interpreted off a
    GPU) with the sigmoid-gated norm of `form` (`NORM_FORMS`) in its output launch (`fused`), or after its
    launches (`norms.output_normed`), its launches' programs a multiprocessor at most `residents`: its output,
    a forward without a gradient's (a training call's norm follows its launches, `template.trained_form`)."""
    norm, tiles = epilogue_norm(form), epilogue_tiles(block, residents)

    def output(q, k, v, g, beta, z, weight):
        if fused:
            out, _ = template.mosaic_rule(q, k, v, g, beta, tiles=tiles, scale=0.125, normed=norm, gate=z,
                                          weight=weight)
            return out
        out, _ = template.mosaic_rule(q, k, v, g, beta, tiles=tiles, scale=0.125)
        return norms.output_normed(norm, out, z, weight, jnp.bfloat16, jnp.float32)

    return output


LAUNCH_FORMS = {**NORM_FORMS,
                'gate before norm over both heads, weight rounded': {'gate_first': True, 'rounded': True,
                                                                     'heads': 2}}
"""The output launch's norm forms: `NORM_FORMS`, and Mamba-2's over a group of both heads
(`norms.OutputNorm.heads`, Nemotron-H's `MambaRMSNormGated` groups), whose statistics the launch emits."""


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param('sm80', marks=lowers('sm80')),
                                    pytest.param('sm90', marks=lowers('sm90'))])
def test_an_output_launch_emitting_its_rows_totals_lowers_on_each_gpu(target):
    """`epilogue_run`'s fused rule with Mamba-2's norm over both heads (`LAUNCH_FORMS`), its output launch
    emitting each head's totals (`output.Normed.emits`), at two value blocks compiled ahead for an A100 and an
    H100 (`kernel_compile.compile_mosaic_kernels`, compile-only): every launch lowers within its shared
    memory and registers, the totals' row landing among its stores."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, failures

    form = LAUNCH_FORMS['gate before norm over both heads, weight rounded']
    run = epilogue_run(EPILOGUE_BLOCKS['two value blocks'], fused=True, form=form)
    operands = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in epilogue_draw(0))
    found = compile_mosaic_kernels([KernelCase('the emitting epilogue', lambda: (run, operands))], target)
    assert not failures(found), failures(found)


MAMBA_FORMS = {'gate after wide': (False, False), 'gate after rounded': (False, True),
               'gate first wide': (True, False), 'gate first rounded': (True, True)}
"""`OutputNorm`'s `(gate_first, rounded)` forms, `MambaRMSNormGated`'s four."""


@pytest.mark.parametrize('heads', [1, 2], ids=['a group a head', 'a group over two heads'])
@pytest.mark.parametrize('form', MAMBA_FORMS.values(), ids=MAMBA_FORMS)
def test_an_output_norms_form_is_mamba2s_gated_norm_over_its_groups(form, heads):
    """`norms.output_normed` over bf16 rows of four heads of 64 values, each `OutputNorm` form (the gate
    first or after, the weight wide or the normalized rows rounded first), its group a head or two
    (`OutputNorm.heads`): bit for bit `MambaRMSNormGated` with as many groups (`groups` 4 or 2) in the
    matching form (`gate_after`, `scale_wide`), one arithmetic (`norms.gated_norm_rows`) for the layers' gated
    norms and the launch's (train 1473's review)."""
    gate_first, rounded = form
    rng = np.random.default_rng(1473)
    out, z = (jnp.asarray(rng.standard_normal((2, 3, 4, 64)), jnp.bfloat16) for _ in range(2))
    weight = jnp.asarray(1 + rng.standard_normal(256) / 8, jnp.float32)
    norm = norms.OutputNorm(1e-5, 'silu', gate_first=gate_first, rounded=rounded, heads=heads)
    found = norms.output_normed(norm, out, z, weight.reshape(4, 64), jnp.bfloat16, jnp.float32)
    layer = MambaRMSNormGated(1e-5, groups=4 // heads, gate_after=not gate_first, scale_wide=not rounded)
    expected = layer.apply({'params': {'weight': weight}}, out.reshape(2, 3, 256), z.reshape(2, 3, 256))
    np.testing.assert_array_equal(np.asarray(found.reshape(2, 3, 256), np.float32),
                                  np.asarray(expected, np.float32))


def test_a_norm_form_the_fused_kernel_lacks_is_xlas_alone():
    """A gate-first norm (`OutputNorm.gate_first`, Mamba-2's form) after a chunked call: XLA's, its route
    reported with the form's refusal, and refused where a call names the fused kernel for it
    (`dew.kernels.use(rms_norm='pallas')`), never run as another kernel's arithmetic (train 1473's head
    review)."""
    from dew import kernels
    from dew.nn.kernels.selection import KernelRefused

    norm = norms.OutputNorm(1e-6, 'silu', gate_first=True)
    out, z = (jnp.ones((1, 2, 1, 8), jnp.bfloat16) for _ in range(2))

    def normed():
        return norms.output_normed(norm, out, z, jnp.ones((8,), jnp.float32), jnp.bfloat16, jnp.float32)

    with generation.routes() as found:
        jax.eval_shape(normed)
    assert [route.kernel for route in found if route.choice == generation.Choice.RMS_NORM] == ['xla'], found
    # On an H100's facts, so the form is the kernel's first refusal (off a GPU its capability's is).
    with generation.assumed('sm90'), kernels.use(rms_norm='pallas'), pytest.raises(KernelRefused) as refused:
        jax.eval_shape(normed)
    assert refused.value.first.code == 'form'


def epilogue_truth(form: dict | None = None):
    """`epilogue_run`'s truth: the chunked op's portable math in float64 with the norm of `form` after it,
    reading the exact output (a read-back dtype narrows the float64 truth)."""
    norm = norms.OutputNorm(1e-6, 'sigmoid', **(form or {}))
    hooks = recurrence.Hooks(decay='scalar', scale=0.125, output=norm)

    def truth(*operands):
        with jax.enable_x64(new_val=True), generation.chosen(gated_delta_rule='xla'):
            q, k, v, g, beta, z, weight = (jnp.asarray(x, jnp.float64) for x in operands)
            return chunk(hooks, Chunk(q, k, v, log_decay=g, beta=beta, z=z, weight=weight),
                         dtype=jnp.float64)[0]

    return truth


OUTPUT = 'recurrence_alone_output'
"""The output launch's name, a forward alone's."""


ONE_PROGRAM = resources.Residents(((OUTPUT, 1),))
"""The output launch at one program a multiprocessor."""


def output_programs(block: int, target: generation.GpuTarget, residents: resources.Residents = ONE_PROGRAM
                    ) -> int:
    """The programs `epilogue_run`'s fused rule's output launch runs on `target` at `residents`, planned
    (`template.planned`) over `epilogue_draw`'s operands as the rule takes them (the delta rule's write gate
    in their dtype)."""
    q, k, v, g, beta, z, weight = (jax.ShapeDtypeStruct(x.shape, x.dtype) for x in epilogue_draw(0))
    beta = jax.ShapeDtypeStruct(beta.shape, q.dtype)
    launches = template.planned(q, k, v, g, beta, tiles=epilogue_tiles(block, residents),
                                family=template.bundle(target, q.dtype), target=target, backward=False,
                                normed=epilogue_norm(), gate=z, weight=weight)
    (output,) = (launch for launch in launches if launch.name == OUTPUT)
    return output.programs


@pytest.mark.parametrize('block', EPILOGUE_BLOCKS.values(), ids=EPILOGUE_BLOCKS)
def test_each_tile_a_persistent_program_walks_takes_its_own_norm(block):
    """`epilogue_run`'s fused rule on one multiprocessor holding one program of its output launch
    (`ONE_MULTIPROCESSOR`, `ONE_PROGRAM`), whose persistent program walks the launch's two chunks of two
    heads in turn: each tile's rows' sums from zero and its rows normalized past its own walk
    (`mosaic.Walk.persisted`'s read, row 14296), on par from float64 with the same launches' norm after them
    (check 1), at one value block (its row carried) and two (its rows staged in the launch's tile, each tile
    writing them again). Its one program walks the tiles an H100 runs a program each (`output_programs`)."""
    assert output_programs(block, ONE_MULTIPROCESSOR) == 1 < output_programs(
        block, generation.gpu_target('sm90'), resources.Residents())

    def on_one(run):
        def ran(*operands):
            with generation.assumed(ONE_MULTIPROCESSOR, interpreted=True):
                return run(*operands)
        return ran

    fused, apart = (jax.jit(on_one(epilogue_run(block, kept, residents=ONE_PROGRAM)))
                    for kept in (True, False))
    assert_as_exact(fused, apart, epilogue_draw, f'one persistent program\'s norms at {block}', seeds=8,
                    truth_fn=epilogue_truth())
