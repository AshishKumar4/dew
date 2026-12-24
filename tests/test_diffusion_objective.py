"""The diffusion objective on the general trainer.

The loss is checked against a hand computation from the process's own parts,
the frozen encoder's weights are shown to reach the compiled step as an
argument and not as a constant, evaluation produces the typed artifact from
the step's key."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from diffusion_stubs import RES, StubText
from diffusion_support import applied, float64_gradient, moved_weights
from model_support import attending
from reference_error import as_given

from dew.diffusion import presets
from dew.inputs import CharTable, Condition, Field, InputSpec
from dew.nn.backbones import SimpleDiT, SimpleMMDiT
from dew.objectives.base import Step
from dew.objectives.diffusion import DiffusionObjective
from dew.sampling import (
    CFG,
    DEIS,
    LMS,
    PNDM,
    DPMSolverMultistep,
    DPMSolverSDE,
    DPMSolverSinglestep,
    Euler,
    Heun,
    MultiStepDPM,
    UniPC,
)
from dew.training import Trainer, TrainerAdvanced

_DEFAULT_MAKE_OBJECTIVE_GUIDANCE = CFG(2.0)


def make_objective(*, guidance: CFG | None = _DEFAULT_MAKE_OBJECTIVE_GUIDANCE, **fields):
    model = SimpleDiT(patch_size=4, emb_features=16, num_layers=1, num_heads=2, mlp_ratio=1)
    inputs = InputSpec(Field("image", (RES, RES, 3)),
                       {"textcontext": Condition(StubText.from_pretrained("stub"))})
    return DiffusionObjective(model, presets.EDM(P_mean=-0.4, P_std=1.0), inputs, steps=3, guidance=guidance,
                              solver=Euler(), **fields)


def make_batch_of(count: int):
    """`count` rows of drawn images and captions, as `make_batch` makes eight."""
    images = np.random.default_rng(count).integers(0, 256, (count, RES, RES, 3), dtype=np.uint8)
    captions = ["a bird", "cat", "", "two dogs", "x", "y", "zz", "w"]
    return {"image": images,
            "text": StubText.from_pretrained("stub").tokenize([captions[row % 8] for row in range(count)])}


@pytest.mark.parametrize(("preset", "solver"), [
    (presets.EDM(P_mean=-0.4, P_std=1.0), Euler()),
    (presets.EDM(P_mean=-0.4, P_std=1.0), Heun(s_churn=1.0, s_tmax=10.0)),
    (presets.EDM(P_mean=-0.4, P_std=1.0), LMS()),
    (presets.EDM(P_mean=-0.4, P_std=1.0), MultiStepDPM()),
    (presets.Cosine(), DPMSolverMultistep()),
    (presets.Cosine(), DPMSolverSinglestep(2)),
    (presets.Cosine(), DEIS()),
    (presets.Cosine(), PNDM()),
    (presets.Cosine(), UniPC()),
    (presets.EDM(P_mean=-0.4, P_std=1.0), DPMSolverSDE(seed=3)),
], ids=lambda value: type(value).__name__)
def test_a_sample_compiles_ahead_for_two_gpus_none_attached(preset, solver):
    """The objective's preview, drawn under a mesh of two compile-only GPUs as an evaluation warmed ahead
    draws it (`evaluation.warmed_ahead`), compiles its sample program there over its conditional batch's
    shapes (`collecting`), the preview's rows cut where the program traces them (row 19745: cut as values,
    a batch's shapes refused): its grid, its solver's checks of the grid and its solver's state, all known
    when it traces, are evaluated on this host's CPU (`on_host`), where they were evaluated on the mesh's
    devices, which run nothing (row 4752's class of reds)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import collecting
    from dew.objectives.diffusion.objective import VALIDATION_SAMPLES
    from dew.training import MeshSpec

    model = SimpleDiT(patch_size=4, emb_features=16, num_layers=1, num_heads=2, mlp_ratio=1)
    inputs = InputSpec(Field("image", (RES, RES, 3)),
                       {"textcontext": Condition(StubText.from_pretrained("stub"))})
    objective = DiffusionObjective(model, preset, inputs, steps=3, guidance=None, solver=solver)
    mesh = MeshSpec().build(compile_only_gpus("sm90", 2))
    replicated, rows = (NamedSharding(mesh, PartitionSpec(*spec)) for spec in ((), (mesh.axis_names,)))

    def placed(leaf, sharding=replicated):
        return jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype, sharding=sharding)

    variables = jax.tree.map(placed, jax.eval_shape(objective.init, jax.random.key(0)))
    batch = jax.tree.map(lambda leaf: placed(leaf, rows), make_batch_of(2 * VALIDATION_SAMPLES))
    step = Step(placed(jnp.int32(0)), placed(jax.random.key(0)), None)
    with jax.set_mesh(mesh), collecting() as collected:
        assert objective.preview(variables, batch, step) is None
    assert len(collected) == 1


def test_a_preview_of_rows_an_eight_way_explicit_axis_splits_cuts_its_four_where_they_lie_whole():
    """A conditional preview's four rows (`VALIDATION_SAMPLES`) of a sixteen-row batch an eight-way Explicit
    axis splits, compiled under a mesh of eight compile-only GPUs as an evaluation warmed ahead draws it
    (`collecting`): its rows are held whole before the sample program cuts its four, which no split of
    eight divides (row 19794: JAX's Explicit slice refused the cut); a cut of all sixteen (an evaluation's
    whole batch) or of eight keeps them split (row 19830: every cut gathered the rows whole first)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import collecting
    from dew.objectives.diffusion.objective import VALIDATION_SAMPLES
    from dew.training import MeshSpec

    objective = make_objective(guidance=None)
    mesh = MeshSpec(explicit=("data",)).build(compile_only_gpus("sm90", 8))
    replicated, rows = (NamedSharding(mesh, PartitionSpec(*spec)) for spec in ((), ("data",)))

    def placed(leaf, sharding=replicated):
        return jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype, sharding=sharding)

    variables = jax.tree.map(placed, jax.eval_shape(objective.init, jax.random.key(0)))
    batch = jax.tree.map(lambda leaf: placed(leaf, rows), make_batch_of(4 * VALIDATION_SAMPLES))
    step = Step(placed(jnp.int32(0)), placed(jax.random.key(0)), None)
    with jax.set_mesh(mesh), collecting() as collected:
        assert objective.preview(variables, batch, step) is None
    assert len(collected) == 1
    from dew.objectives.diffusion.objective import _first_rows

    leaf, split = jax.tree.leaves(batch)[0], {}

    def cut(value, count: int):
        split[count] = jax.typeof(rows := _first_rows(value, count)).sharding.spec[0]
        return rows

    with jax.set_mesh(mesh):
        for count in (16, 8, 4):
            jax.make_jaxpr(functools.partial(cut, count=count))(leaf)
    assert split == {16: "data", 8: "data", 4: None}, split


@pytest.fixture(scope="module")
@attending("xla")
def conditional_mmdit():
    encoder = CharTable.from_pretrained(tokens=3, features=6, vocab=16)
    inputs = InputSpec(Field("image", (4, 4, 1)), {"textcontext": Condition(encoder)})
    model = SimpleMMDiT(output_channels=1, patch_size=2, emb_features=8,
                               num_layers=1, num_heads=2, mlp_ratio=2)
    preset = presets.EDM(sigma_max=1.0, regime="pixel")
    objective = DiffusionObjective(model, preset, inputs, steps=3, solver=Euler(), guidance=CFG(2.0))
    variables = objective.init(jax.random.key(0))
    # The initialized zero output head otherwise hides conditioning gradients.
    variables = {**variables, "params": jax.tree.map(lambda leaf: leaf + 0.02, variables["params"])}
    table = variables["encoders"]["textcontext"]["table"].at[1].add(jnp.linspace(-1, 1, 6))
    variables = {**variables, "encoders": {"textcontext": {"table": table}}}
    # The objective encodes the unconditional branch from the weights it is
    # built over, so it is rebuilt over the ones these tests sample under.
    objective = DiffusionObjective(model, preset, inputs, steps=3, solver=Euler(),
                                   guidance=CFG(2.0), variables=variables)
    batch = {"image": np.arange(64, dtype=np.uint8).reshape(4, 4, 4, 1) * 3,
             **inputs.tokenize(["ab", "cd", "ef", "gh"])}
    step = Step(jnp.asarray(0), jax.random.key(4), None)
    return objective, variables, batch, step


@attending("xla")
def test_an_image_task_walks_under_cfg_plus_plus_and_a_brownian_solver(conditional_mmdit):
    """An image task built from the objective walks under CFG++ guidance and an SDE solver with a seed,
    each a struct whose data leaf a lowered program describes (`jax.stages.ArgInfo`), which their checks
    leave alone, as jit's tracers (train 329's review: CFG++ raised TypeError once programs lowered)."""
    from dew.sampling import CFGPlusPlus

    objective, variables, _, _ = conditional_mmdit
    task = objective.build_task(variables)
    images = task(["ab", "cd"], steps=2, guidance=CFGPlusPlus(0.6), key=0).host().images
    seeded = task(["ab", "cd"], steps=2, solver=DPMSolverSDE(seed=3), key=0).host().images
    assert np.isfinite(images).all() and np.isfinite(seeded).all()


def float64_pixels(batch):
    """`batch` with its pixels in float64, so a float64 truth's loss normalizes them (`unit_range`) and
    runs its rates and noising in float64; the step's draws stay its float32 ones."""
    return {**batch, "image": np.asarray(batch["image"], np.float64)}


def float64_twin(objective):
    """`objective` over its model in float64: the truth of its float32 step at the same draws."""
    import copy

    twin = copy.copy(objective)
    twin.substitute([objective.model.clone(dtype=jnp.float64)])
    return twin


HOST_MASTER_SEEDS = 16
"""Check 1's declared seeds for the host-master update, sized paired (`seeds_for` with the host step as
`dew_fn`)."""


def test_a_host_master_step_draws_each_examples_noise_as_the_resident_step_does():
    """A step whose variables live on the host runs its loss on the accelerator with the examples'
    draws the step carries, so it takes the update a resident step takes: on par with it over drawn
    weights (check 1), the objective's float64 twin at the step's draws the truth. The two steps are
    two programs, which round otherwise: the host's update is its CPU's, though its accelerator
    programs compile under the resident step's options (`step_compiler_options`). A host-master run's
    draws by the attempt would read other times, noise and dropped conditions, and step elsewhere."""
    from reference_error import assert_as_exact

    from dew.training import Layout
    from dew.training.transaction import example_fields

    objective = make_objective(unconditional_prob=0.5)
    batch = make_batch_of(4 * jax.device_count())

    def stepping(layout):
        """The layout's step of drawn weights, its update applied (`applied`), and its placed state."""
        trainer = Trainer(objective, optax.sgd(1.0), key=jax.random.PRNGKey(3),
                          advanced=TrainerAdvanced(layout=layout))
        placed, _, _ = trainer.place()
        template = jax.tree.map(jnp.copy, placed)
        run = trainer.compile(placed, batch)
        where = jax.tree.map(lambda leaf: leaf.sharding, template.variables)

        @as_given
        def stepped(variables):
            # The step donates its state: each draw steps a copy of the untouched template and of the
            # draw, which the other arm reads.
            state = jax.tree.map(jnp.copy, template).replace(
                variables=jax.device_put(variables, where, may_alias=False))
            state, *_ = run(state, batch)
            after = jax.tree.map(np.asarray, state.variables["params"])
            return jax.tree.map(applied, variables["params"], after)

        return stepped, template

    host, _ = stepping(Layout(host=("variables",), min_shard=1, tolerance=1.))
    resident, template = stepping(Layout(min_shard=1, tolerance=1.))
    info = Step(jnp.asarray(0), jax.random.fold_in(template.key, 0), None,
                **example_fields(template, 0, 1, batch))
    truth = float64_gradient(float64_twin(objective), info)
    assert_as_exact(host, resident, moved_weights(template.variables), "host-master update",
                    seeds=HOST_MASTER_SEEDS,
                    truth_fn=as_given(lambda variables: truth(variables, float64_pixels(batch))))
