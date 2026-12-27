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


def _packed_records(tree):
    """The storage records held in a tree, at the paths Orbax assigns them."""
    from dew.nn.kernels.formats import RECORDS, CodedRows

    kinds = {record.type: (kind.__name__, record.static) for kind, record in RECORDS.items()}
    kinds[CodedRows] = (CodedRows.__name__, ())
    for path, node in jax.tree_util.tree_leaves_with_path(tree, is_leaf=lambda x: type(x) in kinds):
        if type(node) in kinds:
            yield _names(path), node, kinds[type(node)]


def _descriptors(tree):
    """The logical type and static fields a storage record describes."""
    for path, node, (name, static) in _packed_records(tree):
        yield path, [name, {field: getattr(node, field) for field in static}]


def digest_records(tree, written):
    """Restore the stored type at packed sites requested by plane name.
    A user's other containers retain the template's attribute paths."""
    from dew.checkpoints._state_trees import _at, _with

    for path, storage, _ in _packed_records(written):
        if isinstance(requested := _at(tree, path), Mapping):
            tree = _with(tree, path, dataclasses.replace(storage, **requested))
    return tree


def packed_fields(tree: Mapping) -> dict:
    """The packed nodes before Orbax serializes them as mappings. Keep
    path components separate, including lists and names containing a slash.
    """
    fields = {}
    for (*parents, key), descriptor in _descriptors(tree):
        at = fields
        for parent in parents:
            at = at.setdefault(parent, {})
        at[key] = descriptor
    return fields


def check_packed(template, custom: Mapping, *, root: tuple[str, ...] = ()) -> None:
    """Compare the requested records at their storage paths, after expanding
    any layer banks. Equal physical planes can hold different logical shapes.
    An earlier bank with only a digest leaf has no descriptor. Its
    encoder is checked when the requested template reads that leaf.
    """
    from dew.checkpoints._state_trees import _at

    if not (fields := custom.get("packed")):
        return
    for path, requested in _descriptors(template):
        found = _at(fields, (*root, *path))
        if found is not None and found != requested:
            name = "/".join((*root, *path))
            raise ValueError(f"{name} was saved as {found}, but the restore requests {requested}")


def _paired_depth(tree, root, owner, names, width, padded) -> int | None:
    """Recover a projection's input width from the unpadded outputs of
    its partners in the same decoder. The gate and up outputs can be
    interleaved at the expert scope, without a kernel key.
    """
    from dew.batch import FROZEN
    from dew.checkpoints._state_trees import _at
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels.formats import NVFP4_STAGE

    module = names[:-1] if names[-1:] == ("kernel",) else names
    if not module:
        return None

    suffix = names[len(module):]

    def partner(name, leaf):
        for collection in (QUANTIZATION, "params", FROZEN):
            peer = (*owner, collection, *module[:-1], name, *leaf)
            if peer[:len(root)] == root and (matrix := _at(tree, peer[len(root):])) is not None:
                return matrix
        return None

    def output(name, leaf=suffix):
        matrix = partner(name, leaf)
        return None if matrix is None else width(matrix)

    if (factor := partner(module[-1], ("lora_A",))) is not None:
        return factor.shape[-2]

    match module[-1]:
        case "lm_head":
            return output("embed_tokens", ("embedding",))
        case "down_proj":
            if (fused := output("gate_up_proj")) is not None:
                return fused // 2
            return output("up_proj") or output("gate_proj")
        case "up_proj" | "gate_up_proj":
            return output("down_proj")
        case "gate_proj":
            return output("down_proj") or output("o_proj")
        case "q_proj" | "k_proj" | "v_proj":
            return output("o_proj")
        case "o_proj":
            query = output("q_proj")
            if query is None:
                return None
            key, value = output("k_proj"), output("v_proj")
            # Separate head widths rule out an output gate. Otherwise
            # Q can hold either one or two projections. When both fit,
            # even the bytes can coincide (a zero tail). Only the model
            # or its adapter can distinguish them.
            if key and value and key != value:
                return query * value // key
            choices = [depth for depth in (query, query // 2)
                       if padded - NVFP4_STAGE < depth <= padded
                       and (not key or depth % key == 0)]
            return choices[0] if len(choices) == 1 else None
        case _:
            return None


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
    encoded = {record.type: kind for kind, record in RECORDS.items()}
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

    def descriptor(node):
        if isinstance(node, Mapping):
            return forms.get(frozenset(node)), {}
        kind = encoded.get(type(node))
        if kind is None:
            return None, {}
        return kind.__name__, {key: getattr(node, key) for key in RECORDS[kind].static}

    def matrix(node, name, static):
        if name is None or _packed(node):
            return node
        if name == CodedRows.__name__:
            return CodedRows(**node) if isinstance(node, Mapping) else node
        kind = kinds[name]
        fields = node if isinstance(node, Mapping) else vars(node)
        return kind(**{key: fields[key] for key in RECORDS[kind].leaves}, **static)

    def width(node):
        # Frozen peers may already be typed records from the collection read.
        # Their output width is known even while input depth is unresolved.
        return matrix(node, *descriptor(node)).shape[-1]

    def legacy_depth(path: tuple[str, ...], padded: int) -> int | None:
        from dew.state import VARIABLE_FIELDS

        at = path.index(QUANTIZATION)
        owner, names = path[:at], path[at + 1:]
        # The inference artifact describes only the primary variables
        # and their averages. Earlier steps recorded no teacher model.
        holder = owner[1:] if owner[:1] == ("inner",) else owner
        if not holder or (len(holder) == 1 and holder[0] in VARIABLE_FIELDS):
            dense = tuple(f"layers_{run.start}" if (run := group_layers(name)) else name
                          for name in names if name != "stages")
            if (depth := declared_depths().get(dense)) is not None:
                return depth
        return _paired_depth(tree, root, owner, names, width, padded)

    def mapping(node, fields, path):
        return {key: visit(value, (fields or {}).get(str(key)), (*path, str(key)))
                for key, value in node.items()}

    def visit(node, fields, path):
        if isinstance(fields, list):
            name, static = fields
        else:
            inferred = _record(node) or (legacy and QUANTIZATION in path)
            name, static = descriptor(node) if inferred else (None, {})
            if name is None:
                if isinstance(node, Mapping) and (legacy or fields):
                    return mapping(node, fields, path)
                if isinstance(node, list | tuple) and (legacy or fields):
                    return type(node)(visit(value, (fields or {}).get(str(i)), (*path, str(i)))
                                      for i, value in enumerate(node))
                return node
        bank = matrix(node, name, static)
        if bank is node or isinstance(bank, CodedRows):
            return bank
        form = node["form"] if isinstance(node, Mapping) else node.form
        if legacy and isinstance(bank, NvFp4) and bank.depth is None:
            depth = legacy_depth(path, bank.shape[-2])
            if depth is None:
                # A template-free read can keep all the planes without
                # claiming the padded rows as logical inputs. A training
                # restore binds these records against the real teacher.
                return record_of(bank, form)
            if depth != bank.shape[-2]:
                bank = dataclasses.replace(bank, depth=depth)
        record = record_of(bank, form)
        if records:
            return record
        return restored(bank, record) if isinstance(record.form, jax.Array | np.ndarray) else bank

    return mapping(tree, fields, root)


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
    typed = {path: node for path, node in flat(template, is_leaf=_held_apart)[0] if _held_apart(node)}
    read = [(path, node) for path, node in flat(tree, is_leaf=_held_apart)[0] if _held_apart(node)]
    if not read and jax.process_count() == 1:
        # A pool's every process agrees though it holds none: another's template may hold one (a partial
        # mapping restore's supplied bank on one process alone), and the agreement is every process's.
        return tree

    def rebuilt() -> dict:
        matrices = {}
        for path, node in read:
            try:
                if _record(node):
                    # An unresolved legacy header asks for its planes as
                    # stored. A model template supplies a concrete matrix.
                    wanted = typed[path]
                    matrices[path] = node if _record(wanted) else restored(wanted, node)
                else:
                    matrices[path] = node.checked()
            except ValueError as error:
                raise ValueError(f"{jax.tree_util.keystr(path)}: {error}") from error
        return matrices

    matrices = agreed("packed forms", rebuilt)
    return jax.tree_util.tree_map_with_path(lambda path, node: matrices.get(path, node), tree,
                                            is_leaf=_held_apart)
