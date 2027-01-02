"""How a row kernel's map over a mesh places its operands (`norm_swiglu`'s, `mixed_sources`'s and
`gated_read`'s): the spec a split mesh places its first operand by (`shard_spec`), and that operand with
its trailing dimensions whole on every device and the rows each shard holds (`whole_rows`), planned from its
type alone before any operand moves (`whole_rows_plan`), which a launch is sized by before it is chosen."""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax

from dew.mesh import explicit_placement, merged_partitions, mesh_axes, whole_along_placement
from dew.nn.sharding import explicit_spec, placed_on_mesh, spec_partitions, split_axes, typed_mesh

type PeerOperand = (
    tuple[jax.Array | jax.ShapeDtypeStruct | None, int]
    | tuple[jax.Array | jax.ShapeDtypeStruct | None, int, int]
)


def mesh_anchor(*operands):
    """First non-None operand carrying an Explicit mesh placement, else an unambiguous concrete `Mesh`."""
    from jax.core import Tracer

    explicit = next((op for op in operands if op is not None and explicit_spec(op) is not None), None)
    if explicit is not None:
        return explicit
    concrete = [(op, sh.mesh) for op in operands if op is not None and not isinstance(op, Tracer)
                and isinstance(sh := getattr(op, "sharding", None), jax.sharding.NamedSharding)
                and isinstance(sh.mesh, jax.sharding.Mesh)]
    if concrete and len({mesh for _, mesh in concrete}) == 1:
        return concrete[0][0]
    return operands[0]


def _joint_explicit(first, peers: tuple[PeerOperand, ...]) -> jax.sharding.NamedSharding | None:
    """Compatible joint Explicit `NamedSharding` of `first` and tokenwise `(operand, offset)` peers:
    dimensions replicated on `first` inherit compatible Explicit splits from peers (`swiglu(repl_gate,
    seq_up)` -> `seq_up`'s spec; `memory_blend(seq_lanes, ..., repl_total)` -> `lanes`'s row spec), while
    conflicting splits on one dimension or duplicate axes across dimensions stay replicated (`None`)."""
    mesh = jax.sharding.get_abstract_mesh()
    explicit = set(mesh.explicit_axes)
    if not explicit:
        return None
    ndim = first.ndim
    all_entries: list[tuple[tuple[str, ...], ...]] = []
    any_explicit = False
    for peer in ((first, 0), *peers):
        op, offset = peer[0], peer[1]
        limit = ndim if len(peer) < 3 else peer[2]
        if op is None:
            continue
        placed = explicit_placement(jax.typeof(op))
        if placed is None:
            all_entries.append(((),) * ndim)
            continue
        raw = spec_partitions(placed.spec, op.ndim)
        row_part = raw[offset:offset + limit]
        aligned = tuple(
            tuple(axis for axis in mesh_axes(entry) if axis in explicit)
            if (dim < limit and offset + dim < op.ndim and op.shape[offset + dim] == first.shape[dim]) else ()
            for dim, entry in enumerate((*row_part, *(None,) * ndim)[:ndim])
        )
        any_explicit = any_explicit or any(aligned)
        all_entries.append(aligned)
    if not any_explicit:
        return None
    return jax.sharding.NamedSharding(mesh, merged_partitions(all_entries))


def shard_spec(axes, first, *others,
               peers: tuple[PeerOperand, ...] = ()) -> jax.sharding.PartitionSpec | None:
    """How a split mesh places the `first` operand when any of `(first, *others)` requires a per-shard map
    (`split_axes`), inheriting compatible Explicit row placements from tokenwise `peers` so a replicated
    primary operand never vetoes a secondary operand's split."""
    with typed_mesh(mesh_anchor(first, *others)):
        split = split_axes(first, *others)
        if not split:
            return None
        joint = _joint_explicit(first, peers) if peers else None
        source = (first if joint is None
                  else jax.ShapeDtypeStruct(first.shape, first.dtype, sharding=joint))
        mesh = jax.sharding.get_abstract_mesh()
        if all(mesh.axis_types[mesh.axis_names.index(name)] == jax.sharding.AxisType.Explicit
               for name in split):
            return jax.typeof(source).sharding.spec
        if axes is not None:
            return placed_on_mesh(source, axes)
        typed = explicit_placement(jax.typeof(source))
        return None if typed is None else typed.spec


def whole_rows(first, axes, whole: int, *others, peers: tuple[PeerOperand, ...] = ()) -> tuple:
    """`(first, entries, placed)`: `first` with its last `whole` dimensions whole on every device and its
    leading rows placed jointly with tokenwise `peers`, the spec entries of its leading ones each shard of a
    map holds, and its joint Explicit output placement."""
    typed, entries, placed = whole_rows_plan(first, axes, whole, *others, peers=peers)
    target = jax.typeof(typed).sharding
    if target != jax.typeof(first).sharding:
        first = jax.sharding.reshard(first, target)
    return first, entries, placed


def whole_rows_plan(first, axes, whole: int, *others, peers: tuple[PeerOperand, ...] = (),
                    keep_trailing: int = 0) -> tuple:
    """`(typed, entries, placed)`, read from `first` and tokenwise `peers` without moving operands: computes
    the joint Explicit placement across `(first, *peers)`, moves or gathers any whole-dimension Explicit split
    in `[ndim - whole, ndim - keep_trailing)` into leading row dims (keeping the last `keep_trailing` dims
    local), and keeps any gathered or secondary unit Explicit axis in `carried` so replicated rows remain
    planned for `manual_map`."""
    lead = first.ndim - whole
    stop = first.ndim - keep_trailing
    carried = (first, *others)
    with typed_mesh(mesh_anchor(*carried)):
        joint = _joint_explicit(first, peers) if peers else explicit_spec(first)
    placed = joint
    typed = jax.ShapeDtypeStruct(first.shape, first.dtype,
                                 sharding=jax.typeof(first).sharding if joint is None else joint)
    if placed is not None:
        for axis in reversed(range(lead, stop)):
            now = spec_partitions(jax.typeof(typed).sharding.spec, first.ndim)
            moving = mesh_axes(now[axis])
            if moving:
                layout = shard_spec(axes, typed, *carried)
                held = spec_partitions(layout, first.ndim) if layout is not None else now
                onto = next((dim for spec in (held, now) for dim in reversed(range(lead))
                             if first.shape[dim] % math.prod(placed.mesh.shape[name]
                                 for name in (*mesh_axes(spec[dim]), *moving)) == 0), None)
                if (target := whole_along_placement(typed, axis, onto=onto)) is not None:
                    typed = jax.ShapeDtypeStruct(first.shape, first.dtype, sharding=target)
    spec = shard_spec(axes, typed, *carried)
    if spec is None:
        raise ValueError(f"a mesh splits a row kernel's operand {first.shape} that no named logical axes or "
                         f"explicit placement states")
    parts = spec_partitions(spec, first.ndim)
    kept = parts[:lead] + (parts[stop:] if keep_trailing else ())
    return typed, kept, placed


def placed_beside(spec: jax.sharding.PartitionSpec, auto: jax.sharding.PartitionSpec,
                  ndim: int) -> jax.sharding.PartitionSpec:
    """`spec` (a weight's Explicit placement and its sums) with `auto` (its Auto axes' placement) beside each
    dimension's Explicit axes: the weight's one placement on a mesh of both, its sums kept."""
    def entry(dim: int):
        axes = [*mesh_axes(spec[dim] if dim < len(spec) else None)]
        axes += [axis for axis in mesh_axes(auto[dim] if dim < len(auto) else None) if axis not in axes]
        return None if not axes else axes[0] if len(axes) == 1 else tuple(axes)

    return spec.update(partitions=tuple(entry(dim) for dim in range(ndim)))


def grouped_shard_specs(lhs: jax.Array, rhs: jax.Array, dimension_numbers, *, path: tuple | None = None
                        ) -> tuple[jax.sharding.PartitionSpec, jax.sharding.PartitionSpec,
                                   jax.sharding.PartitionSpec, tuple[int, ...], tuple[int, ...]] | None:
    """Per-shard `(lhs_spec, rhs_spec, out_spec, local_lhs, local_rhs)` for a batched `dot_general` over
    Explicit, Auto, or mixed meshes: merges Explicit operand types, concrete `NamedSharding`s, and active
    Auto `Layout` / declared logical rules, propagates agreed batch/group splits, verifies contracted dims
    are whole and local shapes divide evenly, and checks `(batched, free, free_rhs)` produce disjoint axes."""
    from jax.core import Tracer

    from dew.mesh import axis_rules, logical_spec
    from dew.nn.sharding import auto_part, declared_axes, placed_layout, stored_path, vmapped_axes

    mesh = jax.sharding.get_abstract_mesh()
    active = set(split_axes(lhs, rhs)) - vmapped_axes()
    if not active:
        return None
    auto_active = active & set(mesh.auto_axes)
    l_placed = explicit_placement(jax.typeof(lhs))
    r_placed = explicit_placement(jax.typeof(rhs))
    l_spec = jax.sharding.PartitionSpec(
        *((None,) * lhs.ndim if l_placed is None else spec_partitions(l_placed.spec, lhs.ndim)))
    r_spec = jax.sharding.PartitionSpec(
        *((None,) * rhs.ndim if r_placed is None else spec_partitions(r_placed.spec, rhs.ndim)))
    l_known = r_known = not auto_active
    if auto_active:
        def concrete_auto(op):
            if isinstance(op, Tracer) or not isinstance(op.sharding, jax.sharding.NamedSharding):
                return None
            op_mesh = op.sharding.mesh
            same = (op_mesh == mesh
                    or (isinstance(op_mesh, jax.sharding.Mesh) and op_mesh.abstract_mesh == mesh))
            return auto_part(op.sharding.spec, mesh) if same else None

        if (l_auto := concrete_auto(lhs)) is not None:
            l_spec = placed_beside(l_spec, l_auto, lhs.ndim)
            l_known = True
        if (r_auto := concrete_auto(rhs)) is not None:
            r_spec = placed_beside(r_spec, r_auto, rhs.ndim)
            r_known = True
        elif (layout := placed_layout()) is not None:
            if path is None:
                return None
            r_spec = placed_beside(r_spec, auto_part(layout.leaf_spec(mesh, stored_path(path), rhs), mesh),
                                   rhs.ndim)
            r_known = True
        elif (path is not None
              and (axes := declared_axes(stored_path(path), rhs.ndim, axis_rules())) is not None):
            r_spec = placed_beside(r_spec, auto_part(logical_spec(axes, rhs.shape, mesh=mesh), mesh),
                                   rhs.ndim)
            r_known = True
    placed = contraction_parts(spec_partitions(l_spec, lhs.ndim), spec_partitions(r_spec, rhs.ndim),
                               dimension_numbers)
    if placed is None:
        return None
    l_parts, r_parts, out_parts = placed
    out_axes = [a for entry in out_parts for a in mesh_axes(entry)]
    # Leave any unowned Auto axis with the partitioner unless both operands' Auto placements are known.
    if (auto_active - set(out_axes)) and not (l_known and r_known):
        return None
    l_divs = tuple(math.prod(mesh.shape[a] for a in mesh_axes(entry)) for entry in l_parts)
    r_divs = tuple(math.prod(mesh.shape[a] for a in mesh_axes(entry)) for entry in r_parts)
    if (any(size % div for size, div in zip(lhs.shape, l_divs, strict=True))
            or any(size % div for size, div in zip(rhs.shape, r_divs, strict=True))):
        return None
    lhs_spec = jax.sharding.PartitionSpec(*l_parts)
    rhs_spec = jax.sharding.PartitionSpec(*r_parts)
    out_spec = jax.sharding.PartitionSpec(*out_parts)
    local_lhs = tuple(size // div for size, div in zip(lhs.shape, l_divs, strict=True))
    local_rhs = tuple(size // div for size, div in zip(rhs.shape, r_divs, strict=True))
    return lhs_spec, rhs_spec, out_spec, local_lhs, local_rhs


def contraction_parts(l_parts: Sequence, r_parts: Sequence, dimension_numbers
                      ) -> tuple[tuple, tuple, tuple] | None:
    """A contraction's placement by its operands' partitions (`l_parts`, `r_parts`, a `dot_general`'s
    `dimension_numbers`): the operands' parts, a batch dimension split on one side split alike on the other,
    and the output's, its batch, its left free and its right free dimensions'; None where a contracted
    dimension is split, the batch splits disagree, or an axis splits two dimensions of an operand or the
    output. The one legality the batched products' maps share (`grouped_shard_specs`, `_sharded_batched_dot`),
    their Auto and divisibility choices over it."""
    lefts, rights = list(l_parts), list(r_parts)
    (contracted, against), (batched, batched_rhs) = (tuple(map(tuple, pair)) for pair in dimension_numbers)
    free = tuple(axis for axis in range(len(lefts)) if axis not in contracted + batched)
    free_rhs = tuple(axis for axis in range(len(rights)) if axis not in against + batched_rhs)
    if any(lefts[a] is not None for a in contracted) or any(rights[a] is not None for a in against):
        return None
    for b_l, b_r in zip(batched, batched_rhs, strict=True):
        lp, rp = lefts[b_l], rights[b_r]
        if lp is None and rp is not None:
            lefts[b_l] = rp
        elif rp is None and lp is not None:
            rights[b_r] = lp
        elif lp != rp:
            return None
    out_parts = (*(lefts[a] for a in (*batched, *free)), *(rights[a] for a in free_rhs))
    for parts in (lefts, rights, out_parts):
        axes = [a for entry in parts for a in mesh_axes(entry)]
        if len(axes) != len(set(axes)):
            return None
    return tuple(lefts), tuple(rights), out_parts


def grouped_bias_spec(bias: jax.Array | None, out_spec: jax.sharding.PartitionSpec,
                      out_ndim: int) -> jax.sharding.PartitionSpec | None:
    """`manual_map` spec for a batched `DenseGeneral` bias broadcast over `out_spec`."""
    if bias is None:
        return None
    out_parts = spec_partitions(out_spec, out_ndim)
    if bias.ndim == out_ndim:
        return jax.sharding.PartitionSpec(
            *(part if size > 1 else None for part, size in zip(out_parts, bias.shape, strict=True)))
    if bias.ndim == 1:
        return jax.sharding.PartitionSpec(out_parts[-1] if bias.shape[0] > 1 else None)
    return jax.sharding.PartitionSpec()


def _grouped_bias_kind(shape: tuple[int, ...], groups: int, width: int, added) -> str | None:
    """Pure-metadata eligibility for batched GEMM bias epilogue: `'column'`, `'groups'`, or None."""
    if added is None or not shape:
        return None
    size = math.prod(shape)
    if size == width:
        return "column"
    if groups > 1 and size == groups * width:
        return "groups"
    return None


def grouped_bias_hook(bias: jax.Array | None, groups: int, width: int, added):
    """Per-group `('groups', 'columns')` or column `(None, 'columns')` epilogue hook for batched GEMM."""
    from dew.nn.kernels.hooks import NO_HOOK, Hook, Side
    from dew.nn.precision import widened

    if bias is None:
        return NO_HOOK
    kind = _grouped_bias_kind(bias.shape, groups, width, added)
    if kind is None:
        return None
    wide = widened(bias)
    if kind == "column":
        return Hook(added, (Side(wide.reshape(1, width), (None, "columns")),))
    return Hook(added, (Side(wide.reshape(groups, width), ("groups", "columns")),))


def _sharded_batched_dot(lhs, rhs, dimension_numbers, out_dtype, precision, *,
                         bias: jax.Array | None = None, bias_fn=None) -> jax.Array | None:
    """Post-SPMD leading-batch `dot_general` (`[B, M, K] @ [B, N, K]^T`, fusion enabled) for 3D batched
    projections with unowned multi-device Auto axes: Shardy propagates both Explicit and Auto shardings
    without gathering either operand, and Rime's post-SPMD fusion lowers pure-local shards natively."""
    import jax.numpy as jnp
    from jax.experimental.xla_metadata import set_xla_metadata

    from dew._rime.composites.common import NO_FUSION
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.product import declared
    from dew.nn.precision import at_least_fp32, bf16_dot_general, widened
    from dew.nn.sharding import sums_taken, vmapped_axes

    mesh = jax.sharding.get_abstract_mesh()
    active = set(split_axes(lhs, rhs)) - vmapped_axes()
    if not (active & set(mesh.auto_axes)) or lhs.ndim != 3 or rhs.ndim != 3:
        return None
    (contracted, against), (batched, batched_rhs) = (tuple(map(tuple, pair)) for pair in dimension_numbers)
    if batched != (0,) or batched_rhs != (0,) or contracted != (2,) or against not in ((1,), (2,)):
        return None
    l_placed, r_placed = explicit_placement(jax.typeof(lhs)), explicit_placement(jax.typeof(rhs))
    # The Explicit placements' contraction legal (`contraction_parts`), the Auto axes the partitioner's.
    if contraction_parts((None,) * 3 if l_placed is None else spec_partitions(l_placed.spec, 3),
                         (None,) * 3 if r_placed is None else spec_partitions(r_placed.spec, 3),
                         dimension_numbers) is None:
        return None
    free_rhs_dim = 2 if against == (1,) else 1
    width = rhs.shape[free_rhs_dim]
    if bias is not None and (
            bias_fn is None or bias.ndim not in (1, 2, 3)
            or (bias.ndim == 3 and bias.shape not in {(lhs.shape[0], 1, width), (1, 1, width)})
            or (bias.ndim == 2 and bias.shape != (lhs.shape[0], width))
            or (bias.ndim == 1 and bias.shape != (width,))):
        return None
    rhs_t_abs = jax.ShapeDtypeStruct((rhs.shape[0], width, rhs.shape[against[0]]), rhs.dtype)
    product = declared(lhs.dtype, precision, outputs=(out_dtype,), operands=(lhs.dtype, rhs.dtype))
    if grouped_matmul.batched_launched(
            lhs, rhs_t_abs, out_dtype=out_dtype, trans_rhs=True, product=product,
            whole=True, interpret=False) is None:
        return None
    lhs, rhs = sums_taken((lhs, rhs))
    with set_xla_metadata(**{NO_FUSION: "0"}):
        if lhs.dtype == jnp.bfloat16:
            acc = bf16_dot_general(lhs, rhs, dimension_numbers, trailing_batch_k=True)
        else:
            rhs_t = jnp.swapaxes(rhs, 1, 2) if against == (1,) else rhs
            acc = jax.lax.dot_general(
                lhs, rhs_t, (((2,), (2,)), ((0,), (0,))),
                precision=precision, preferred_element_type=at_least_fp32(lhs.dtype, out_dtype),
            )
        if bias is not None:
            assert bias_fn is not None
            wide_b = widened(bias)
            side = (wide_b if wide_b.ndim == 3 else
                    jnp.expand_dims(wide_b, 1) if wide_b.ndim == 2 else wide_b[None, None, :])
            acc = bias_fn(acc, side)
        return acc.astype(out_dtype)


def grouped_product(lhs, rhs, dimension_numbers, out_dtype, precision, *, geometry, rows_fn, launches,
                    gemm_fn, path: tuple | None = None, bias: jax.Array | None = None,
                    bias_fn=None) -> jax.Array | None:
    """Batched projection as uniform groups: maps Auto/Explicit splits per shard via `grouped_shard_specs`,
    widens operands whose cotangents cross a map axis (`widened_whole`) only after admission succeeds,
    fuses per-group/column bias when `bias` is supplied, delegates unowned-Auto 3D batches to Shardy +
    Rime post-SPMD batched fusion (`_sharded_batched_dot`), and routes other splits through `launches`."""
    import jax.numpy as jnp

    from dew.mesh import spec_axes
    from dew.nn.kernels.hooks import NO_HOOK
    from dew.nn.programs import on_each_device
    from dew.nn.sharding import launched_whole, manual_map, sums_taken, widened_whole

    in_dtype = lhs.dtype

    def run(l_in, r_in, b_in, groups: int):
        rows, matrices, count, shape = rows_fn(l_in, r_in, dimension_numbers)
        sizes = None if groups == 1 else jnp.full((groups,), count, jnp.int32)
        hook = grouped_bias_hook(b_in, groups, matrices.shape[-1], bias_fn)
        compute = in_dtype if l_in.dtype != in_dtype or r_in.dtype != in_dtype else None
        return gemm_fn(rows, matrices, sizes, compute=compute, epilogue=hook or NO_HOOK,
                       out_dtype=out_dtype, precision=precision).reshape(shape)

    def admit(l_shape, r_shape, *, whole: bool, b_shape=None) -> int | None:
        *_, groups, count, depth, width, _ = geometry(l_shape, r_shape, dimension_numbers)
        rows_t = jax.ShapeDtypeStruct((groups * count, depth), in_dtype)
        probed = jax.ShapeDtypeStruct((depth, width) if groups == 1 else (groups, depth, width), rhs.dtype)
        if not launches(rows_t, probed, out_dtype, precision, whole=whole):
            return None
        if bias is not None and _grouped_bias_kind(
                bias.shape if b_shape is None else b_shape, groups, width, bias_fn) is None:
            return None
        return groups

    with typed_mesh(mesh_anchor(lhs, rhs)):
        if (mapped := grouped_shard_specs(lhs, rhs, dimension_numbers, path=path)) is not None:
            lhs_spec, rhs_spec, out_spec, local_lhs, local_rhs = mapped
            out_ndim = len(geometry(lhs.shape, rhs.shape, dimension_numbers)[-1])
            b_spec = grouped_bias_spec(bias, out_spec, out_ndim)
            mesh = jax.sharding.get_abstract_mesh()
            local_b = (None if bias is None or b_spec is None else tuple(
                size // math.prod(mesh.shape[a] for a in mesh_axes(entry))
                for size, entry in zip(bias.shape, spec_partitions(b_spec, bias.ndim), strict=True)))
            local_groups = on_each_device(lambda: admit(local_lhs, local_rhs, whole=True, b_shape=local_b))
            if local_groups is None:
                return None
            lhs, rhs = sums_taken((lhs, rhs))
            map_axes = spec_axes(lhs_spec) | spec_axes(rhs_spec) | spec_axes(out_spec)
            l_in = widened_whole(lhs) if map_axes - spec_axes(lhs_spec) else lhs
            r_in = widened_whole(rhs) if map_axes - spec_axes(rhs_spec) else rhs
            b_in = (None if bias is None or b_spec is None else
                    widened_whole(bias) if map_axes - spec_axes(b_spec) else bias)
            return manual_map(lambda l_s, r_s, b_s: run(l_s, r_s, b_s, local_groups),
                              (lhs_spec, rhs_spec, b_spec), out_spec)(l_in, r_in, b_in)
        if (sharded := _sharded_batched_dot(lhs, rhs, dimension_numbers, out_dtype, precision,
                                            bias=bias, bias_fn=bias_fn)) is not None:
            return sharded
    groups = admit(lhs.shape, rhs.shape, whole=launched_whole(lhs, rhs, *(() if bias is None else (bias,))))
    return None if groups is None else run(lhs, rhs, bias, groups)
