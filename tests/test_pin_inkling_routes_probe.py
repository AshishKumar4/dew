import jax
import jax.numpy as jnp
import numpy as np

from arm_forms import WITHOUT_YNN
from selection_margins import capturing
import test_inkling2_draft as ink
from test_pin_cpu_probe import outline, signature


def flattened(tree, name):
    return {jax.tree_util.keystr(path): np.asarray(value)
            for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]
            if name in jax.tree_util.keystr(path)}


@ink.attending('reference')
def test_inkling_routes():
    from dew.objectives.routing import router_scores

    source = ink.source.__wrapped__()
    model, variables = source.model, source.variables
    wide, held = model.clone(dtype=jnp.float64), ink.widened(variables)

    def run(model, variables, inputs):
        _, state = capturing(model, variables, inputs['input_ids'], mutable=['prediction_inputs', 'router'])
        context = model.apply(variables, state['prediction_inputs'], method='draft_context')
        draft = model.apply(variables, context, inputs['anchor'], decode=False, choose=ink.forcing(inputs['forced']),
                            method='draft')
        return draft.logits, state['intermediates'], state['router']

    with jax.enable_x64():
        fp64 = jax.jit(lambda inputs: run(wide, held, inputs))
        options = [('default', {}), ('no-ynn', WITHOUT_YNN), ('fast', {'xla_cpu_enable_fast_math': True}),
                   ('no-fusion', {'xla_disable_hlo_passes': 'fusion'}),
                   ('ynn-dot', {'xla_cpu_experimental_ynn_fusion_type':
                                'LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT,LIBRARY_FUSION_TYPE_REDUCE'})]
        programs = {label: jax.jit(lambda inputs: run(model, variables, inputs), compiler_options=flags)
                    for label, flags in options}
        for seed in (0, 46, 57, 62, 289):
            inputs = ink.draw(seed)
            outputs, selections, routing = fp64(inputs)
            ref_routes = router_scores(routing)
            print('SEED', seed, flush=True)
            for label, compiled in programs.items():
                actual, actual_selection, actual_routing = compiled(inputs)
                print('ARM', label, signature(actual), 'mse', np.mean(np.square(np.asarray(actual)-np.asarray(outputs))), flush=True)
                for (key, (score, ids, _)), (ref_key, (ref_score, ref_ids, _)) in zip(
                    router_scores(actual_routing), ref_routes, strict=True,
                ):
                    assert key == ref_key
                    ids, score = np.asarray(ids), np.asarray(score)
                    mismatches = np.any(np.sort(ids, axis=-1) != np.sort(ref_ids, axis=-1), axis=-1)
                    if not mismatches.any():
                        continue
                    idx = tuple(np.argwhere(mismatches)[0])
                    added = np.setdiff1d(ids[idx], ref_ids[idx])
                    removed = np.setdiff1d(ref_ids[idx], ids[idx])
                    swapped = np.concatenate((added, removed))
                    print('FIRST', key, idx, 'mine', ids[idx], 'wide', ref_ids[idx], 'count', mismatches.sum(),
                          'delta', (score[idx]-ref_score[idx])[swapped].tolist(), flush=True)
                    break
