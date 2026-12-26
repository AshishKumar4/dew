"""A hybrid model's decode step compiled for a GPU with its cache donated, as serving donates it: each gated
delta net's conv taps read in their checkpoint's order by either decode kernel, no launch repacking its
weight; and wherever a token's step owns the recurrent states it steps (a server's step, a generation's
loop), each launch updates its state in place where the program holds it and the program copies none
(row 14174)."""

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import pytest
from flax import linen as nn
from generation_support import COMPILES_ON_CPU
from jax.sharding import NamedSharding, PartitionSpec
from kernel_compile import _device, compiling_for

from dew.nn.inputs import ModelInputs
from dew.nn.kernels import generation, options
from dew.nn.progress import END
from dew.registry import models
from dew.sampling.decoding import Finishing
from dew.sampling.strategies import Beam, Sample
from dew.sampling.text import _checked
from dew.telemetry import hlo
from tools.benchmark_cases import LM_HYBRID

ROWS = 8
"""The rows a hybrid model's step decodes: row 14174's B8."""

_DELTA_NET = LM_HYBRID['kinds']['linear_attention']['mixer']['fields']
"""`LM_HYBRID`'s gated delta nets' fields."""

STATE = (ROWS, _DELTA_NET['linear_num_value_heads'], _DELTA_NET['linear_key_head_dim'],
         _DELTA_NET['linear_value_head_dim'])
"""A gated delta net layer's recurrent state `[rows, value heads, key width, value width]` at `LM_HYBRID`'s
widths, Qwen3.5's (4 MiB in bfloat16)."""

PERIOD = {'num_layers': 4, 'layer_types': LM_HYBRID['layer_types'][:4]}
"""`LM_HYBRID`'s first period alone: three gated delta nets, which a scanned stack runs as one bank, and an
attention layer."""


def _hybrid(**fields):
    """`LM_HYBRID` (three gated delta nets to each attention layer) at a 1024-token vocabulary in bfloat16,
    `fields` its own."""
    return models.build('causal_transformer',
                        {**LM_HYBRID, 'vocab_size': 1024, 'dtype': 'bfloat16', **fields})


def _placed(tree, shardings):
    """`tree`'s leaves as abstract values placed at `shardings`: a tree of them, or one for every leaf."""
    if isinstance(shardings, jax.sharding.Sharding):
        shardings = jax.tree.map(lambda _: shardings, tree)

    def placed(leaf, sharding):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)

    return jax.tree.map(placed, tree, shardings)


def _aliased(op) -> list[str]:
    """The operands `op` (`hlo.instructions`'s) writes in place: those its outputs alias."""
    return [op.operands[alias.operand_index] for alias in op.proto.output_operand_aliasing]


STEPPING = ('mosaic_gpu', '__rime$kernel')
"""The custom-call targets of the launches that step a state (`_steps`): Dew's recurrence step kernels, Mosaic
GPU's (`mosaic_gpu_v2`), and Rime's. XLA's library calls read a state as any product does and step none:
cuBLAS's products of the portable prefill, which XLA lowers to `__cublas$lt$matmul` from JAX 0.12.1, outside
the token loop."""


class _Stepped(NamedTuple):
    """A launch reading a recurrent state (`_steps`)."""

    name: str
    in_place: bool
    """Whether it writes its state in place: the state operand aliased to an output (`_aliased`)."""
    read: tuple
    """The producers it read each state through, back to the state the program holds (`_steps`), each a path
    whose last is an `apart` where something else made the state (a copy, a slice or gather made apart, a
    launch's output of its own)."""

    @property
    def held(self) -> bool:
        """Whether it writes in place every state it reads, each read back to the state the program holds."""
        return self.in_place and not any(path[-1].startswith('apart') for path in self.read)


Holder = Literal['program', 'loop']
"""What holds the states a program steps, which `_steps` reads each launch's state back to: the program's
parameters alone (a server's donated cache), or those and its own loop's carry (a generation's, whose
prefill made it)."""


def _steps(module, state: tuple[int, ...], *, holder: Holder
           ) -> tuple[list[_Stepped], list[tuple[str, tuple[int, ...]]]]:
    """`module`'s launches reading a recurrent state of `state`'s shape (a layer's, or a scanned run's bank of
    them, its trailing axes), each read back to the state its `holder` holds, and the program's copies of
    one, each by its name and shape. Read back through views (a bitcast, a tuple's element), a loop body's
    carry to the element its loop starts from (copy insertion states any copy that keeps a loop's buffer
    apart as a `copy`), what updated it in place (an aliasing launch, a slice of it written by a
    `dynamic-update-slice`, alone or a fusion's root, whose buffer XLA shares with its operand's or copies
    first, a `copy` again) and, inside the fusion around a launch (XLA's dynamic-slice fusion), a slice of a
    bank where the bank holds it."""
    every = list(hlo.instructions(module))
    found = {(op.computation, op.name): op for op in every}
    fused = {called: op for op in every if op.opcode == 'fusion' for called in op.called}
    loops = {called: op for op in every if op.opcode == 'while' for called in op.called}
    roots = {op.computation: op for op in every if op.root}
    entry = next(op.computation for op in every if op.entry)

    def stated(computation: str, name: str) -> bool:
        return tuple(found[computation, name].proto.shape.dimensions)[-len(state):] == state

    def updated_base(computation: str, name: str) -> int | None:
        """The parameter number of `computation` that `name` updates in place (a slice of it written by a
        `dynamic-update-slice`, through views), or None."""
        op = found[computation, name]
        while op.opcode in ('bitcast', 'dynamic-update-slice'):
            op = found[computation, op.operands[0]]
        return op.proto.parameter_number if op.opcode == 'parameter' else None

    def written(op, index: int | None) -> str | None:
        """The operand `op`'s result (its tuple's element `index`) is that operand updated in place, where
        it is one: an in-place launch's aliased operand, a slice of it updated (`dynamic-update-slice`, alone
        or a fusion's root)."""
        if op.opcode == 'custom-call':
            path = [] if index is None else [index]
            return next((op.operands[alias.operand_index] for alias in op.proto.output_operand_aliasing
                         if list(alias.output_shape_index) == path), None)
        if op.opcode == 'dynamic-update-slice':
            return op.operands[0]
        if op.opcode == 'fusion':
            (called,) = op.called
            root = roots[called]
            if index is not None and root.opcode == 'tuple':
                root = found[called, root.operands[index]]
            if root.opcode == 'dynamic-update-slice':
                number = updated_base(called, root.name)
                return None if number is None else op.operands[number]
        return None

    def apart(through: tuple, op) -> tuple:
        """`through` ended at `op`, which made the state apart from the one the program holds."""
        return (*through, f'apart: {op.opcode} {op.name}')

    def element(computation: str, name: str, index: int, through: tuple) -> tuple:
        """The `index`-th element of the tuple `name` holds, read back to its holder (`held`)."""
        op = found[computation, name]
        through = (*through, op.opcode)
        if op.opcode == 'tuple':
            return held(computation, op.operands[index], through)
        if op.opcode == 'parameter':
            loop = loops.get(computation)
            if computation == entry or (holder == 'loop' and loop is not None and loop.computation == entry):
                return through
            # A loop body's carry: the buffer its loop starts from.
            return (apart(through, op) if loop is None
                    else element(loop.computation, loop.operands[0], index, through))
        if op.opcode == 'while':
            # A loop's result: its carry's buffer, the one it started from.
            return element(computation, op.operands[0], index, through)
        updated = written(op, index)
        return apart(through, op) if updated is None else held(computation, updated, through)

    def held(computation: str, name: str, through: tuple = ()) -> tuple:
        """The producers `name` reads its state through back to the state the program holds, its last an
        `apart` where something else made it."""
        op = found[computation, name]
        through = (*through, op.opcode)
        if op.opcode == 'parameter':
            caller = fused.get(computation)
            if caller is not None:
                return held(caller.computation, caller.operands[op.proto.parameter_number], through)
            return through if computation == entry else apart(through, op)
        if op.opcode == 'get-tuple-element':
            return element(computation, op.operands[0], op.proto.tuple_index, through)
        if op.opcode in ('custom-call', 'fusion', 'dynamic-update-slice'):
            updated = written(op, None)
            return apart(through, op) if updated is None else held(computation, updated, through)
        if op.opcode == 'bitcast' or (op.opcode in ('dynamic-slice', 'slice') and computation in fused):
            return held(computation, op.operands[0], through)
        return apart(through, op)

    launches = [_Stepped(op.name, any(stated(op.computation, operand) for operand in _aliased(op)),
                         tuple(held(op.computation, operand) for operand in op.operands
                               if stated(op.computation, operand)))
                for op in every if op.opcode == 'custom-call' and op.custom_call_target.startswith(STEPPING)
                and any(stated(op.computation, operand) for operand in op.operands)]
    return launches, [(op.name, tuple(op.proto.shape.dimensions)) for op in every
                      if op.opcode == 'copy' and stated(op.computation, op.name)]


def _assert_steps_in_place(executable: jax.stages.Compiled, *, holder: Holder, steps: int, scanned: bool,
                           rows: int = ROWS, regrouped: bool = False) -> None:
    """`executable` holds `steps` launches reading a gated delta net's state (`STATE` over `rows` rows), none
    of its layers' steps left to the portable math (`_steps`). A scanned run's layer steps its slice of the
    run's bank in place, which the cache holds as the scan reads it, no longer packed from the holder's
    states each call and cut apart after (row 14219), the launch taking its layer's slice as its operand,
    over rows a search regroups (`regrouped`) or not. An unrolled layer steps its state in place where its
    `holder` holds it, or over rows a search regroups, on the rows it gathered, writing its next state apart
    into the buffer the loop carries. The program copies no such state, a scanned run's bank a search
    regroups among them: each layer gathers its own slice as it steps (row 14271), so no program value holds
    a whole bank's rows gathered, which a copy relocated into a gather would."""
    (module,) = executable.runtime_executable().hlo_modules()
    launches, copies = _steps(module, (rows, *STATE[1:]), holder=holder)
    assert len(launches) == steps, (launches, copies)
    if scanned:
        assert all(launch.in_place for launch in launches), launches
    elif not regrouped:
        assert all(launch.held for launch in launches), launches
    assert not copies, copies
    if scanned:
        # Inside the loop's steps (the widening of a prompt's row into its beams, before them, aside), no
        # gather, alone or a fusion's root, of as many states as the run's bank holds, in any layout.
        every = list(hlo.instructions(module))
        roots = {op.computation: op.opcode for op in every if op.root}
        calls = {op.computation: set() for op in every}
        for op in every:
            calls[op.computation].update(op.called)
        stepping = {called for op in every if op.opcode == 'while' and op.entry for called in op.called}
        while grown := {inner for outer in stepping for inner in calls.get(outer, ())} - stepping:
            stepping |= grown
        bank = max(math.prod(op.proto.shape.dimensions) for op in every
                   if tuple(op.proto.shape.dimensions)[-len(STATE):] == (rows, *STATE[1:]))

        def gathers(op) -> bool:
            return op.opcode == 'gather' or (op.opcode == 'fusion'
                                             and any(roots.get(called) == 'gather' for called in op.called))

        gathered = [op.name for op in every if op.computation in stepping and gathers(op)
                    and math.prod(op.proto.shape.dimensions) >= bank]
        assert not gathered, gathered


@COMPILES_ON_CPU
@pytest.mark.parametrize('strategy', [Sample(), Beam(width=2)], ids=['sampled', 'beam'])
@pytest.mark.parametrize('layer_scan', ['scanned', 'plain'])
@pytest.mark.parametrize('stepping', ['step', 'rime'])
def test_a_generations_loop_updates_each_recurrent_state_in_place(stepping, layer_scan, strategy):
    """A hybrid model's generation, eight rows drawing four tokens each, its tokens stepped by either decode
    kernel (`stepping`, Dew's or Rime's), its program compiled for an H100 as `generate` compiles it
    (`sampling.text._checked` through Dew's compile point), its prompt prefilled on the portable recurrence
    so its only step launches (`STEPPING`) are its tokens' steps, its gated delta nets scanned as one bank
    (the default) or unrolled: each step writes its state in place where the loop carries it (`_sample_rows`'
    `advance` in `donated_state`, each step's state the loop's own; scanned, on its layer's slice of the
    run's bank, as the carry holds it: row 14219), and the program copies no such state, where a launch
    writing the next state apart had the loop's carry copy it back, 4 MiB a layer a step (row 14174). The
    loop's start is the state its prefill made, read once a request. A beam's step (`Beam`, a prompt's
    `width` beams each a row: `strategies._beam_search`) steps the rows it gathered from their parents:
    scanned, each layer gathering its slice of the run's bank and stepping it in place, the loop copying none
    of it (row 14271); unrolled, each layer's next state written apart into the loop's carry, copying
    none."""
    _assert_generates_in_place(stepping, layer_scan, strategy, precision='default')


@COMPILES_ON_CPU
def test_a_state_held_in_float32_is_updated_in_place_by_rimes_step_of_it():
    """The generation above at the highest precision, whose delta nets hold their states in float32: Rime
    steps each by its step of a state alone (`recurrence.rime_step_declined`), not the staged one that runs
    the layer's conv and norm with it, and writes it where the loop holds it."""
    _assert_generates_in_place('rime', 'plain', Sample(), precision='highest')


def _assert_generates_in_place(stepping: str, layer_scan: str, strategy: Sample | Beam, *,
                               precision: str) -> None:
    """The program of `_hybrid`'s generation, under the kernels and the matmul `precision` named, steps every
    state in place and copies none (`_assert_steps_in_place`)."""
    model = _hybrid(**PERIOD)
    mesh = _device('sm90')
    whole = NamedSharding(mesh, PartitionSpec())
    with (generation.chosen(layer_scan=layer_scan, gated_delta_rule='xla', delta_decode=stepping),
          jax.default_matmul_precision(precision)):
        # A prompt of four tokens, prefilled by the portable chunked rule: a one-token prompt's took the step,
        # outside the loop, on a state of its own.
        prompt = jnp.zeros((ROWS, 4), jnp.int32)
        variables = jax.eval_shape(lambda: nn.unbox(model.init(jax.random.key(0), prompt)))
        placed = _placed((variables, ModelInputs(prompt), jax.random.split(jax.random.key(0), ROWS),
                          jnp.int32(4)), whole)
        generating = options.program(_checked, static_argnames=('model', 'trips', 'pad_id', 'n', 'packing'))
        with compiling_for('sm90', mesh):
            executable = generating.compiled(model, *placed, 4, 0, 1, (), Finishing((), ()), strategy, END,
                                             None)
    # The loop's body, every gated delta net's launch: the three layers' unrolled, the run's one scanned.
    beam = isinstance(strategy, Beam)
    _assert_steps_in_place(executable, holder='loop', steps=1 if layer_scan == 'scanned' else 3,
                           scanned=layer_scan == 'scanned', rows=ROWS * strategy.width if beam else ROWS,
                           regrouped=beam)
