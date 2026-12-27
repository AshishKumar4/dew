"""A checkpoint's packed matrices (`dew.nn.kernels.formats.PACKED_FORMATS`) as it holds them: each its record
(`formats.stored`: its leaves and its encoder's digest a leaf after them, placed whole on its words' mesh, as
an earlier Dew registered and placed the matrix while its digest was a leaf), written at a save, asked and
read back by a restore as any leaves (its tiers, its recovery, its frozen store), and checked and rebuilt
into the matrix its template types once the read is whole (`formats.restored`, rows 8958 and 13700): no
packed matrix a program runs on holds a digest but its static form."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping

import jax
import numpy as np


def _packed(node) -> bool:
    """Whether `node` is a packed matrix (`formats.PACKED_FORMATS`)."""
    from dew.nn.kernels.formats import PACKED_FORMATS

    return isinstance(node, PACKED_FORMATS)


def _record(node) -> bool:
    """Whether `node` is a packed matrix's checkpoint record (`formats.RECORDS`)."""
    from dew.nn.kernels.formats import RECORD_TYPES

    return isinstance(node, RECORD_TYPES)


def _held_apart(node) -> bool:
    return _packed(node) or _record(node)


def _names(path) -> tuple[str, ...]:
    """`path`'s components by name alone, as Orbax's metadata names a leaf (a dataclass's field a key)."""
    def name(key) -> str:
        if isinstance(key, jax.tree_util.GetAttrKey):
            return key.name
        if isinstance(key, jax.tree_util.SequenceKey):
            return str(key.idx)
        if isinstance(key, (jax.tree_util.DictKey, jax.tree_util.FlattenedIndexKey)):
            return str(key.key)
        return str(key)

    return tuple(name(key) for key in path)


def _stored(tree):
    """`tree` as a checkpoint holds it, each packed matrix its record (`formats.stored`)."""
    from dew.nn.kernels.formats import stored

    return jax.tree.map(lambda node: stored(node) if _packed(node) else node, tree, is_leaf=_packed)


def packed_fields(tree: Mapping) -> dict:
    """The tree of packed nodes before Orbax serializes them as mappings.
    Each terminal holds a registered type and the static fields absent
    from the arrays. Keep path components separate, including nested
    variables trees, lists and names containing a slash.
    """
    from dew.nn.kernels.formats import RECORDS, CodedRows

    kinds = {record.type: (kind.__name__, record.static) for kind, record in RECORDS.items()}
    kinds[CodedRows] = (CodedRows.__name__, ())
    fields = {}
    for path, node in jax.tree_util.tree_leaves_with_path(tree, is_leaf=lambda x: type(x) in kinds):
        if type(node) in kinds:
            name, static = kinds[type(node)]
            *parents, key = _names(path)
            at = fields
            for parent in parents:
                at = at.setdefault(parent, {})
            at[key] = [name, {field: getattr(node, field) for field in static}]
    return fields


def typed_tree(tree, custom: Mapping, *, root: tuple[str, ...] = (), records: bool = False):
    """Recover the registered nodes in a step or the subtree at `root`.
    A frozen store's digest reads the checkpoint records in their declared
    field order. A model read then checks their forms and returns matrices.
    Ordinary mappings retain their structure, even in a quantization collection.
    """
    from dew.batch import thaw
    from dew.checkpoints._state_trees import _at
    from dew.nn.backbones.layer_names import group_layers
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels.formats import RECORDS, CodedRows, NvFp4, record_of, restored

    # Only older train states lack descriptors. A user's mapping has
    # no reserved collection names and never infers a type from its keys.
    legacy = "packed" not in custom and not custom.get("tree")
    fields = _at(custom.get("packed", {}), root)
    if not fields and not legacy:
        return tree
    kinds = {cls.__name__: cls for cls in RECORDS}
    forms = {frozenset((*record.leaves, "form")): cls.__name__ for cls, record in RECORDS.items()}
    forms[frozenset(field.name for field in dataclasses.fields(CodedRows))] = CodedRows.__name__

    @functools.cache
    def declared_depths() -> dict[tuple[str, ...], int]:
        from dew.inference.tasks import declared_objective, earlier_shapes, saved_model
        from dew.interop.drawn import declared

        artifact = custom.get("artifact")
        if not artifact or "unrecorded" in artifact:
            return {}
        record = earlier_shapes(artifact)
        owner = declared_objective(record)
        params = thaw(declared(saved_model(record, None).build()))["params"]
        prefix = tuple(name for name in (owner._model_part, owner._recorded_part) if name is not None)
        return {(*prefix, *_names(path)): leaf.shape[-2]
                for path, leaf in jax.tree_util.tree_leaves_with_path(params) if leaf.ndim >= 2}

    def visit(node, fields, path):
        if isinstance(fields, list):
            name, static = fields
        elif legacy and QUANTIZATION in path and isinstance(node, Mapping) and frozenset(node) in forms:
            name, static = forms[frozenset(node)], {}
        elif _record(node):
            # A frozen collection already read through its typed metadata.
            name = next(cls.__name__ for cls, record in RECORDS.items() if isinstance(node, record.type))
            static = {key: getattr(node, key) for key in RECORDS[kinds[name]].static}
        elif isinstance(node, Mapping) and (legacy or fields):
            return {key: visit(value, (fields or {}).get(str(key)), (*path, str(key)))
                    for key, value in node.items()}
        elif isinstance(node, list | tuple) and (legacy or fields):
            return type(node)(visit(value, (fields or {}).get(str(i)), (*path, str(i)))
                              for i, value in enumerate(node))
        else:
            return node

        if name == CodedRows.__name__:
            return CodedRows(**node) if isinstance(node, Mapping) else node
        if _packed(node):
            return node
        kind = kinds[name]
        record = RECORDS[kind]
        fields = node if isinstance(node, Mapping) else vars(node)
        bank = kind(**{key: fields[key] for key in record.leaves}, **static)
        if legacy and isinstance(bank, NvFp4) and not static:
            # An old bank of identical layers stores one leading layer axis.
            names = path[path.index(QUANTIZATION) + 1:]
            dense_path = tuple(f"layers_{run.start}" if (run := group_layers(name)) else name
                               for name in names if name != "stages")
            depth = declared_depths().get(dense_path)
            if depth is not None and depth != bank.shape[-2]:
                bank = dataclasses.replace(bank, depth=depth)
        record = record_of(bank, fields["form"]) if isinstance(node, Mapping) else node
        if records:
            return record
        return restored(bank, record) if isinstance(record.form, jax.Array | np.ndarray) else bank

    return visit(tree, fields, root)


def _stored_template(tree, stored):
    """A restore's template `tree` as the checkpoint holds it (`_stored`): each packed matrix the checkpoint
    holds its record (`formats.record_of`), and each record's digest asked in the shape `stored` (Orbax's
    metadata of the read) holds it, an earlier Dew's stack a row a layer, placed as a save places it
    (`formats.digest_placement`: `P()` on its words' mesh); a concrete packed matrix the checkpoint holds
    none of kept as supplied, as any concrete leaf is.

    The upgrade boundary's one limit (row 13700, Dew pre-1.0): a multi-process pool's
    local step written before row 13700 whose digest leaf it placed otherwise than `P()` on its words' mesh
    (split along an FSDP axis by a `Layout(min_shard=...)`, stated `P(None)` by a bank's `leaf_axes`, on a
    mesh or in a memory of its own) is refused by its placement (`Checkpoints._check_placement`), which
    names the persistent step to resume from, never read wrong; persistent steps old and new, every local
    step written since and a single process's local steps restore."""
    from dew.nn.kernels.formats import digest_placement, placement_leaf, record_of

    held = {_names(path): leaf for path, leaf in jax.tree_util.tree_flatten_with_path(
        dict(stored) if isinstance(stored, Mapping) else stored)[0]}
    within = {names[:end] for names in held for end in range(len(names) + 1)}

    def asked(path, node):
        if not _held_apart(node):
            return node
        leaf = placement_leaf(node)
        if _packed(node) and not isinstance(leaf, jax.ShapeDtypeStruct) and _names(path) not in within:
            return node
        found = held.get((*_names(path), "form"))
        own = (len(node.form),) if _packed(node) else tuple(np.shape(node.form))
        form = jax.ShapeDtypeStruct(own if found is None else tuple(found.shape), np.uint8,
                                    sharding=digest_placement(leaf))
        return record_of(node, form) if _packed(node) else dataclasses.replace(node, form=form)

    return jax.tree_util.tree_map_with_path(asked, tree, is_leaf=_held_apart)


def _unstored(tree, template):
    """`tree` (a restore's whole read, as `_stored_template` asked it) with each record in it rebuilt into the
    packed matrix `template` holds at its path (`formats.restored`, each process checking the digest rows it
    holds), and each packed matrix the template supplied that the checkpoint held none of checked as it is
    (`checked`: its form and its scales' shape), the pool agreeing on the outcome first, so every process
    refuses alike, by its path, a matrix that is not this Dew's form."""
    from dew._coordination import agreed
    from dew.nn.kernels.formats import restored

    flat = jax.tree_util.tree_flatten_with_path
    typed = {path: node for path, node in flat(template, is_leaf=_packed)[0] if _packed(node)}
    read = [(path, node) for path, node in flat(tree, is_leaf=_held_apart)[0] if _held_apart(node)]
    if not read and jax.process_count() == 1:
        # A pool's every process agrees though it holds none: another's template may hold one (a partial
        # mapping restore's supplied bank on one process alone), and the agreement is every process's.
        return tree

    def rebuilt() -> dict:
        matrices = {}
        for path, node in read:
            try:
                matrices[path] = restored(typed[path], node) if _record(node) else node.checked()
            except ValueError as error:
                raise ValueError(f"{jax.tree_util.keystr(path)}: {error}") from error
        return matrices

    matrices = agreed("packed forms", rebuilt)
    return jax.tree_util.tree_map_with_path(lambda path, node: matrices.get(path, node), tree,
                                            is_leaf=_held_apart)
