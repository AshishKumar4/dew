import collections
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import test_inkling2_draft as ink
from arm_arithmetic import summed_as_run
from arm_forms import WITHOUT_YNN
from test_pin_cpu_probe import signature


@pytest.mark.parametrize('mode', ['standard', 'restored-fast'])
@ink.attending('reference')
def test_direct_draft(mode):
    source = ink.source.__wrapped__()
    model, variables = source.model, source.variables
    wide, held = model.clone(dtype=jnp.float64), ink.widened(variables)
    draw = {seed: ink.draw(seed) for seed in (0, 46, 57, 62, 289)}
    true_fn = jax.jit(lambda inputs: ink.drafted(wide, held, inputs)['logits'])
    with jax.enable_x64():
        truth = {seed: np.asarray(true_fn(inputs)) for seed, inputs in draw.items()}
    mode_flags = {'xla_cpu_enable_fast_math': True} if mode == 'restored-fast' else {}
    flags = {
        'default': mode_flags,
        'no-ynn': {**mode_flags, **WITHOUT_YNN},
        'ynn-dot': {**mode_flags, 'xla_cpu_experimental_ynn_fusion_type':
                                  'LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT,LIBRARY_FUSION_TYPE_REDUCE'},
    }
    for name, options in flags.items():
        with summed_as_run():
            arm = jax.jit(lambda inputs: ink.drafted(model, variables, inputs)['logits'], compiler_options=options)
            exe = arm.lower(draw[0]).compile()
        hlo = exe.as_text()
        widths = collections.Counter(re.findall(r'\b(divide|divide-no-nan|fusion|dot|exponential|reduce)\(', hlo))
        ynn = hlo.count('kind=kCustom')
        print('ARITH', mode, name, sorted(widths.items()), 'custom', ynn, flush=True)
        if name == 'default':
            where = [stripped for operation in hlo.splitlines() if ' divide(' in operation
                     if (stripped := operation.split('op_name="')[-1].split('"', 1)[0].rsplit('/', 2)[-1])]
            print('DIVS', sorted(collections.Counter(where).items()), flush=True)
        for seed, inputs in draw.items():
            found = np.asarray(exe(inputs), np.float64)
            print('DRAFT', mode, name, seed, signature(found), np.mean(np.square(found-truth[seed])), flush=True)
