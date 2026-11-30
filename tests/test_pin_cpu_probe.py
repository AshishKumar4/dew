import collections
import hashlib
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import arm_forms
import reference_error
import test_chunked_cross_entropy as ce
import test_contracts_gemm as gemm
import test_inkling2_draft as ink


def signature(value):
    return hashlib.sha256(b''.join(np.asarray(a).tobytes() for a in jax.tree.leaves(value))).hexdigest()[:12]


def outline(name, compiled):
    text = compiled.as_text()
    counts = collections.Counter(re.findall(r'\b(dot|custom-call|reduce|fusion|exponential|log|divide|multiply|add)\(', text))
    kinds = collections.Counter(re.findall(r'kind=(k\w+)|custom_call_target="([^"]+)"', text))
    dots = collections.Counter(re.findall(r'(\S+) dot\([^\n]*?\), (.*?)(?:, metadata=|$)', text, re.M))
    print('HLO', name, sorted(counts.items()), sorted(kinds.items()), sorted(dots.items())[:24], flush=True)


def monitor(monkeypatch):
    def observe(drawn_for, verdict, narrow_leaves, mode):
        try:
            judge(drawn_for, verdict, narrow_leaves, mode)
        finally:
            for ix, label in enumerate(verdict.labels):
                data = drawn_for(ix)(0, verdict.seeds * 5)
                for pos, name in enumerate(data.names):
                    print('ENERGY', label, name, flush=True)
                    for key in ('mine', 'theirs'):
                        e = np.exp(np.asarray(getattr(data, key))[:, pos])
                        largest = np.argsort(e)[-5:]
                        print(key, 'sum', e.sum(), 'median', np.median(e), 'top', list(zip(largest.tolist(), e[largest].tolist())), flush=True)
        return None

    judge = reference_error._verdicts
    monkeypatch.setattr(reference_error, '_verdicts', observe)
    orig = reference_error._ynn_decided

    def traced(label, arms, inputs):
        orig(label, arms, inputs)
        if hasattr(traced, 'done'):
            return
        traced.done = True
        print('INPUT', label, signature(inputs), flush=True)
        for i, arm in enumerate(arm_forms._paired_arms(arms)):
            if hasattr(arm.selected, 'lower'):
                compiled = arm.executable(inputs)
                outline(f'{label}:{i}', compiled)
                print('OUTPUT', i, signature(compiled(*inputs)), flush=True)

    monkeypatch.setattr(reference_error, '_ynn_decided', traced)


@pytest.mark.parametrize('mode', ['gate', 'fusion'])
def test_ce(monkeypatch, mode):
    if mode == 'fusion':
        monkeypatch.setattr(arm_forms, 'WITHOUT_FUSION', {})
    monitor(monkeypatch)
    ce.test_the_scale_and_bias_gradients_match_full_logits_under_the_float64_rule(jnp.float32, (3, 11))


@pytest.mark.parametrize('mode', ['gate', 'fusion'])
def test_ink(monkeypatch, mode):
    if mode == 'fusion':
        monkeypatch.setattr(arm_forms, 'WITHOUT_FUSION', {})
    monitor(monkeypatch)
    ink.test_its_taps_and_draft_are_on_par_with_the_releases(ink.source.__wrapped__(), 'draft', 'float32', 'logits')


def test_gemm(monkeypatch):
    import sys

    draw = gemm.normal_draw
    from dew.nn.kernels.formats import TernaryWeights
    weights = TernaryWeights.of(draw(1464, (256, 64))[0], scale=jnp.float32(.75))
    w = weights.unscaled(jnp.bfloat16)
    dx = draw(1466, (64, 256))[0].astype(jnp.bfloat16)
    ops = (dx, w)
    exact = np.asarray(dx, np.float64) @ np.asarray(w, np.float64) * .75
    hold = lambda a, b: jax.lax.dot(a, b, preferred_element_type=jnp.float32)
    for name, args, opts in [('bf16', ops, {}), ('f32', tuple(a.astype(jnp.float32) for a in ops), {}),
                             ('f64', tuple(np.asarray(a, np.float64) for a in ops), {}),
                             ('bf16-no-ynn', ops, arm_forms.WITHOUT_YNN)]:
        with jax.enable_x64():
            compiled = jax.jit(hold, compiler_options=opts).lower(*args).compile()
            outline(name, compiled)
            value = np.asarray(compiled(*args)) * .75
            print('DOT', name, signature(value), 'error', np.max(np.abs(value-exact)), flush=True)

    check = np.testing.assert_array_equal

    def diff(a, b, *args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name == 'test_a_ternary_weight_product_holds_every_order':
            print('GEMM', frame.f_locals['kernel'], frame.f_lineno, np.count_nonzero(a != b),
                  signature(a), signature(b), 'max', np.max(np.abs(a-b)),
                  'errors vs exact STE', np.max(np.abs(a-exact)), np.max(np.abs(b-exact)), flush=True)
        else:
            check(a, b, *args, **kwargs)

    monkeypatch.setattr(np.testing, 'assert_array_equal', diff)
    gemm.test_a_ternary_weight_product_holds_every_order('normal')
