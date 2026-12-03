"""dew.nn.kernels.templates.base: a template's config is the one it derives that a block of the device
holds, and a call's implementation, as a selector over them takes it (`dew.nn.kernels.selection`), the
first in its order that runs the call."""

import dataclasses
from typing import ClassVar

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import generation
from dew.nn.kernels.selection import Kernel, KernelRefused, Op, Refusal, Requirement, analysed, select
from dew.nn.kernels.templates.base import Call, Template, Unfitted, call
from dew.nn.kernels.tuning import Unpinnable


def test_a_templates_refusal_reaches_the_forced_call_without_reconstruction():
    limit = Refusal("workspace", "the call exceeds the available workspace", "resource model")
    operation = Op(generation.Choice.GROUPED_MATMUL, (
        Kernel("native", (analysed("workspace", lambda size: limit if size > 4 else None,
                                               "resource model"),)),
        Kernel("plain", (), generic=True)))
    select(operation, 4, named="native")
    with pytest.raises(KernelRefused) as refused:
        select(operation, 5, named="native")
    assert refused.value.refusals == [limit]


def test_a_tensor_memory_launch_refuses_an_automatic_mesh_axis():
    from dew.nn.kernels.templates import mosaic
    from dew.nn.kernels.templates.mosaic_sm100 import RINGS

    mesh = jax.sharding.AbstractMesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))

    def copy(source, output):
        output[...] = source[...]

    launch = mosaic.kernel(copy, out_type=jax.ShapeDtypeStruct((128,), jnp.float32), grid=(1,),
                           grid_names=("programs",), warpgroups=2, family=RINGS.name,
                           compiled=mosaic.compiler_params(), interpret=True)
    # A launch is built once for every call of its facts; each call checks the mesh it runs in.
    with jax.sharding.use_abstract_mesh(mesh), pytest.raises(ValueError):
        launch(jnp.zeros((128,), jnp.float32))


@dataclasses.dataclass(frozen=True, order=True)
class Block:
    rows: int


@dataclasses.dataclass(frozen=True)
class Doubling(Template):
    """A launch over `x [rows, width]` whose program stages `rows` of fp32 rows."""

    config_cls: ClassVar[type[Block]] = Block
    name: ClassVar[str] = "doubling"

    def _fwd(self, x, *, config, return_residuals=False):
        return x * 2, None

    def derived(self, ba, target):
        # The most rows of (8, 16, 32, 64) a block of `target` holds, else the fewest.
        held = [Block(rows) for rows in (8, 16, 32, 64)
                if self.staged_bytes(ba, Block(rows), target) <= generation.shared_budget(target)]
        return held[-1] if held else Block(8)

    def staged_bytes(self, ba, config, target):
        return config.rows * ba.arguments["x"].shape[1] * 4


def bound(op, width=512):
    return op.bind(jax.ShapeDtypeStruct((4096, width), jnp.float32))


def test_a_templates_config_is_the_one_it_derives_that_a_block_of_the_device_holds():
    """At 512 fp32 columns 64 rows stage 128 KiB: past an A10's 99 KiB block, within an A100's 163; and a
    config it derives that its block does not hold is offered none."""
    op = Doubling()
    with generation.assumed("sm86"):
        assert op.fitting(bound(op), generation.gpu_target()) == (Block(32),)
    with generation.assumed("sm80"):
        assert op.fitting(bound(op), generation.gpu_target()) == (Block(64),)
        assert Unfitting().offering(bound(Unfitting()), generation.gpu_target()) == ()


def test_a_call_no_config_holds_is_refused_naming_its_bytes_and_the_budget():
    """A call no config of the launch fits, made or derived, is refused naming what its derived config
    stages and the block's budget (`Unfitted`), where the call itself raised a bare `report.Exhausted`
    (train 929 F3)."""
    op = Doubling()
    x = jax.ShapeDtypeStruct((4096, 8192), jnp.float32)
    with generation.assumed("sm86"):
        for refuse in (lambda: op._get_heuristics_config(bound(op, width=8192)),
                       lambda: jax.eval_shape(op, x)):
            with pytest.raises(Unfitted) as refused:
                refuse()
            assert (refused.value.least, refused.value.budget, refused.value.generation) == (
                262144, 99 * 1024, "sm86")


@dataclasses.dataclass(frozen=True)
class Slow(Doubling):
    name: ClassVar[str] = "slow"

    def cost(self, ba, config, target):
        return 10.0


@dataclasses.dataclass(frozen=True)
class Hopper(Doubling):
    name: ClassVar[str] = "hopper"

    def eligible(self, ba, target):
        return target.wgmma and ba.arguments["x"].dtype == jnp.bfloat16

    def cost(self, ba, config, target):
        return 0.1


@dataclasses.dataclass(frozen=True)
class Unfitting(Doubling):
    """An implementation whose every program stages more than any block holds."""

    name: ClassVar[str] = "unfitting"

    def staged_bytes(self, ba, config, target):
        return 1 << 30


@dataclasses.dataclass(frozen=True)
class Unpriced(Doubling):
    """An implementation with no cost facts on its target, as XLA on a TPU."""

    name: ClassVar[str] = "unpriced"

    def cost(self, ba, config, target):
        raise ValueError("no cost facts")


def test_chosen_names_a_declared_choice_and_no_other():
    """`generation.chosen` names a choice by the name its declaration gives it (`generation.Choice`), which a
    site deciding by that declaration reads (`chosen_kernel`), and refuses a name no choice is declared by (a
    decode once named 'ssd_decode')."""
    with generation.chosen(narrow_copies="off"):
        assert generation.chosen_kernel(generation.Choice.NARROW_COPIES, "on") == "off"
    assert generation.chosen_kernel(generation.Choice.NARROW_COPIES, "on") == "on"
    with pytest.raises(ValueError), generation.chosen(ssd_decode="xla"):
        pass


def choose(implementations, x) -> Template:
    """The implementation of `implementations` a selector over them runs for a call on `x`: each its
    kernel where it runs the call (`Template.eligible`), in their order."""
    op = Op(generation.Choice.DECODE, tuple(Kernel(
        implementation.name,
        (Requirement[Call]("eligible", lambda case, name=implementation.name: case.eligible(name),
                           "it does not run the call here", row=generation.INHERENT),))
        for implementation in implementations))
    bound = call(implementations, x)
    return bound.implementation(select(op, bound).kernel)


def test_a_call_runs_the_first_implementation_that_runs_it_on_the_device_or_the_one_chosen():
    """Among the implementations that run the call on the device, the first in their order, reported
    as the call's route, whatever their estimates; `generation.chosen` names another, and one that does
    not run the call there is refused, naming why. Hopper's runs bf16 on sm90 alone."""
    x = jax.ShapeDtypeStruct((4096, 512), jnp.float32)
    implementations = [Hopper(), Doubling(), Slow()]
    with generation.assumed("sm80"), generation.routes() as found:
        assert type(choose(implementations, x)) is Doubling
        with generation.chosen(decode="slow"):
            assert type(choose(implementations, x)) is Slow
        with generation.chosen(decode="hopper"), pytest.raises(KernelRefused) as refused:
            choose(implementations, x)
    assert [refusal.code for refusal in refused.value.refusals] == ["eligible"]
    assert [(route.kernel, route.preferred) for route in found] == [
        ("doubling", "doubling"), ("slow", "slow")]
    with generation.assumed("sm80"):
        # The selector estimates none: one whose cost needs facts the target lacks takes its call.
        assert type(choose([Unpriced(), Doubling()], x)) is Unpriced
    with generation.assumed("sm90"):
        assert type(choose(implementations, x)) is Doubling
        assert type(choose(implementations, x.update(dtype=jnp.bfloat16))) is Hopper


def _selected(kernels: dict, generic: tuple = (), named: str | None = None) -> str:
    """The kernel a selector over `kernels` (name to whether it takes the call), the `generic` ones
    (taking every call) after them, runs, `named` as `generation.chosen` names it; a kernel `None`
    names takes no call but by name, as CUTLASS's grouped GEMM off its declared cells
    (`grouped_matmul.DECLARED_ONLY`)."""
    def requirement(takes):
        if takes is None:
            return Requirement[None]("named", lambda case: False, "", row=generation.INHERENT,
                                     kind="measured")
        return Requirement[None]("takes", lambda case: takes, "", row=generation.INHERENT)

    ops = [Kernel[None](name, (requirement(takes),)) for name, takes in kernels.items()]
    ops += [Kernel[None](name, (), generic=True) for name in generic]
    with generation.assumed("sm90"), generation.chosen(decode=named):
        return select(Op(generation.Choice.DECODE, tuple(ops)), None).kernel


def test_an_explicit_config_the_call_cannot_hold_is_refused_as_a_pin_is():
    """A config the op carries passes the same check a pin does on the call itself (row 1866 K1): 64 rows
    of 512 fp32 columns stage 128 KiB, past an A10's block, so a launch carrying it raises `Unpinnable`
    on an A10 and runs on an A100."""
    x = jnp.ones((4096, 512), jnp.float32)
    with generation.assumed("sm86"), pytest.raises(Unpinnable):
        Doubling().replace(config=Block(64))(x)
    with generation.assumed("sm80"):
        assert jnp.array_equal(Doubling().replace(config=Block(64))(x), x * 2)


