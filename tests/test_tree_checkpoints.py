"""A mapping saved in place of a train state checkpoints, resumes and is retained as a train state is."""
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from placement_parity import assert_same_leaf

from dew.checkpoints import Checkpoints, Keep, Ranking


def tree(seed: int = 0):
    """A simulation-shaped state: nested arrays of several dtypes and a typed key."""
    values = np.random.default_rng(seed)
    return {"state": {"v": jnp.asarray(values.normal(size=(4, 6)), jnp.float32),
                      "count": jnp.asarray(values.integers(0, 9, size=(6,)), jnp.int32),
                      "spikes": (jnp.asarray(values.random((6,)) > .5), jnp.zeros((2,), jnp.bfloat16))},
            "key": jax.random.key(seed)}


def template(of, sharding=None):
    """`of`'s shapes and dtypes, placed on `sharding` or on the first device."""
    where = sharding or jax.sharding.make_single_device_sharding(jax.devices()[0])
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), of)


def same(left, right):
    """Two trees alike leaf by leaf to the bit, a key's implementation its dtype (`assert_same_leaf`)."""
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for one, other in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        assert_same_leaf(one, other)


@jax.jit
def advance(state):
    key, noise = jax.random.split(state["key"])
    inner = state["state"]
    v = .9 * inner["v"] + jax.random.normal(noise, inner["v"].shape)
    spikes = v[-1] > 0
    return {"state": {"v": v, "count": inner["count"] + spikes, "spikes": (spikes, inner["spikes"][1] + 1)},
            "key": key}


def test_a_tree_restores_bit_for_bit_with_its_control(tmp_path):
    checkpoints = Checkpoints(str(tmp_path))
    written = tree()
    checkpoints.save(3, written, control={"dt": .1, "trials": None})
    checkpoints.wait()
    reread = Checkpoints(str(tmp_path))
    assert reread.latest == 3
    assert reread.control(3) == {"dt": .1, "trials": None}
    assert [checkpoint.kind for checkpoint in reread.kept()] == ["tree"]
    restored = reread.restore(template(written))[0]
    same(restored, written)
    assert isinstance(restored["state"]["spikes"], tuple)


def test_a_tree_reads_as_host_arrays_without_a_template(tmp_path):
    checkpoints = Checkpoints(str(tmp_path))
    written = {"v": jnp.arange(6.).reshape(2, 3), "n": jnp.int32(4)}
    checkpoints.save(1, written)
    checkpoints.wait()
    restored, _ = checkpoints.restore()
    assert isinstance(restored["v"], np.ndarray)
    same(restored, written)


def test_an_interrupted_run_resumes_to_the_uninterrupted_state(tmp_path):
    whole = tree()
    for _ in range(10):
        whole = advance(whole)

    checkpoints = Checkpoints(str(tmp_path))
    state = tree()
    for step in range(1, 7):
        state = advance(state)
        if step % 3 == 0:
            checkpoints.save(step, state)
    state = advance(state)  # the run is interrupted after this unsaved step
    checkpoints.wait()

    resumed = Checkpoints(str(tmp_path))
    start = resumed.latest
    assert start == 6
    state, _ = resumed.restore(template(tree()))
    for _ in range(start, 10):
        state = advance(state)
    same(state, whole)


def test_keep_retains_latest_periodic_and_best_tree_steps(tmp_path):
    checkpoints = Checkpoints(str(tmp_path), keep=Keep(latest=2, every=4))
    for step in range(1, 10):
        loss = abs(step - 3) + 1.
        checkpoints.save(step, {"x": jnp.full((3,), step)}, metrics={"loss": loss},
                         ranking=Ranking("loss", loss))
        checkpoints.wait()
    assert [checkpoint.step for checkpoint in checkpoints.kept()] == [3, 4, 8, 9]
    assert checkpoints.best == 3
    np.testing.assert_array_equal(checkpoints.restore(step="best")[0]["x"], np.full((3,), 3))


def test_a_where_rule_reads_the_direction_of_the_ranking_a_step_is_ranked_by(tmp_path):
    """A step ranked by its save's primary ranking (quality, higher is better) behind a first ranking of the
    other direction (loss) reaches `Keep.where` in the primary's direction (row 15950): a rule keeping an
    old step by its max ranking holds it past the latest and both rankings' best, and a reopened store
    keeps it, restorable, in that direction."""
    def kept_by_quality(kept):
        return kept.step == 1 and kept.ranked_by == "quality" and kept.mode == "max"

    keep = Keep(latest=1, where=kept_by_quality)
    checkpoints = Checkpoints(str(tmp_path), keep=keep)
    for step, (loss, quality) in enumerate(((2.0, 0.5), (1.0, 0.9)), start=1):
        checkpoints.save(step, {"x": jnp.full((3,), step)}, metrics={"loss": loss, "quality": quality},
                         ranking=(Ranking("loss", loss), Ranking("quality", quality, mode="max")),
                         primary="quality")
        checkpoints.wait()
    reopened = Checkpoints(str(tmp_path), keep=keep)
    kept = {checkpoint.step: checkpoint for checkpoint in reopened.kept()}
    assert sorted(kept) == [1, 2] and kept[1].mode == "max"
    np.testing.assert_array_equal(reopened.restore(step=1)[0]["x"], np.full((3,), 1))


@pytest.mark.mesh
def test_a_sharded_tree_restores_onto_another_mesh(tmp_path):
    devices = np.asarray(jax.devices()[:8])
    written_on = jax.make_mesh((8,), ("x",), devices=devices.tolist())
    sharded = NamedSharding(written_on, P(None, "x"))
    written = {"v": jax.device_put(jnp.arange(32., dtype=jnp.float32).reshape(4, 8), sharded),
               "w": jax.device_put(jnp.arange(32, dtype=jnp.int32).reshape(4, 8), sharded)}
    checkpoints = Checkpoints(str(tmp_path))
    checkpoints.save(2, written)
    checkpoints.wait()

    read_on = jax.make_mesh((4, 2), ("a", "b"), devices=devices[::-1].tolist())
    target = NamedSharding(read_on, P("a", "b"))
    restored, _ = Checkpoints(str(tmp_path)).restore(template(written, target))
    for name in written:
        assert restored[name].sharding == target
        np.testing.assert_array_equal(np.asarray(restored[name]), np.asarray(written[name]))


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, jnp.bfloat16, np.int32, np.float64])
def test_a_leaf_marks_the_same_from_the_host_as_on_the_devices(dtype):
    """A frozen digest marks a host leaf on the host and a device leaf on the devices: the two give
    one leaf's stored bytes the same marks, at any chunk the host reads them in, where JAX holds the
    leaf as stored (a float64 leaf with x64 on)."""
    from dew.checkpoints._integrity import _host_marks, _marks

    values = np.abs(np.random.default_rng(0).normal(size=(3, 5, 7))) * 40
    leaf = (values > 30) if dtype is np.bool_ else values.astype(dtype)
    with jax.enable_x64(dtype is np.float64):
        device = np.asarray(jax.device_get(_marks([jnp.asarray(leaf)])))[0]
    for chunk in (1 << 24, 16, 7):
        np.testing.assert_array_equal(_host_marks(leaf, chunk), device)


def test_a_reader_beside_the_run_lists_each_step_as_it_commits(tmp_path):
    """A process that reads a run another saves into, as an evaluation worker does, lists the
    committed steps at each call: a step saved after the reader first looked is listed, a save in
    flight (Orbax's temporary directory) is not, and listing writes nothing to the store."""
    writer = Checkpoints(str(tmp_path))
    writer.save(1, {"x": jnp.full((3,), 1)})
    writer.wait()
    reader = Checkpoints(str(tmp_path))
    assert reader.committed() == [1]
    writer.save(2, {"x": jnp.full((3,), 2)})
    writer.wait()
    (tmp_path / "3.orbax-checkpoint-tmp-1730000000").mkdir()
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    assert reader.committed() == [1, 2]
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
    np.testing.assert_array_equal(reader.restore(step=2)[0]["x"], np.full((3,), 2))


LISTING = textwrap.dedent("""
    import json, os, sys
    import jax.numpy as jnp
    from dew.checkpoints import Checkpoints

    root = os.path.realpath(sys.argv[1])
    writer = Checkpoints(root)
    writer.save(1, {"x": jnp.full((3,), 1)})
    writer.wait()
    reader = Checkpoints(root)
    seen, watching = [], []

    def readable(argument):
        if isinstance(argument, (str, bytes, os.PathLike)):
            return os.fsdecode(argument)
        return argument if isinstance(argument, int) else None

    def audited(event, arguments):
        if watching:
            seen.append((watching[-1], event, [readable(argument) for argument in arguments[:2]]))

    sys.addaudithook(audited)
    watching.append("restore")
    reader.restore(step=1)
    watching.pop()
    reader.close()
    watching.append("listing")
    listed = reader.committed()
    watching.pop()
    print(json.dumps({"listed": listed, "root": root, "seen": seen}))
""")
"""A process that saves a step, restores it, closes and lists, every filesystem event of the restore
and of the listing recorded at the interpreter's boundary (its audit events: an `open` by path or by
descriptor, a listing, a move's both paths, a truncation, a removal), its hook its own."""

LISTS = frozenset({"os.listdir", "os.scandir"})
"""The filesystem audit events a listing is: it reads directories' entries and nothing else."""


def touches(event: str) -> bool:
    """Whether an audit event reaches a file or changes a filesystem beyond listing a directory: an
    `open`, or any `os.` or `shutil.` event but LISTS (a timestamp's change, a move, an attribute's
    write and a removal among them)."""
    return event == "open" or (event.startswith(("os.", "shutil.")) and event not in LISTS)


def test_a_listing_after_a_restore_and_close_opens_nothing(tmp_path):
    """A reader that restored a step and closed lists the committed steps without reopening the store:
    observed at the interpreter's filesystem boundary in a process of its own (`LISTING`), the listing
    lists directories and opens no file anywhere, by path or by descriptor, and writes, moves or removes
    nothing anywhere, as the restore before it did open the step's files. A file's metadata read (a
    stat) is no audit event and no part of the claim."""
    import dew

    # The child imports the Dew this process imports, from this checkout's sources.
    source = str(pathlib.Path(dew.__file__).resolve().parents[1])
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [source, *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))])}
    finished = subprocess.run([sys.executable, "-c", LISTING, str(tmp_path)], capture_output=True,
                              text=True, timeout=600, check=False, env=environment)
    assert finished.returncode == 0, finished.stderr
    report = json.loads(finished.stdout.splitlines()[-1])
    assert report["listed"] == [1]
    restored = [(event, paths) for phase, event, paths in report["seen"] if phase == "restore"]
    assert any(event == "open" and isinstance(paths[0], str) and paths[0].startswith(report["root"])
               for event, paths in restored)
    listing = [(event, paths) for phase, event, paths in report["seen"] if phase == "listing"]
    changed = [entry for entry in listing if touches(entry[0])]
    assert listing and not changed, listing
    # The classification refuses what a listing must not do, without an open.
    assert all(touches(event) for event in ("os.utime", "os.chown", "os.setxattr", "os.rename",
                                            "os.truncate", "shutil.move"))


def test_a_steps_rollout_tree_restores_alone_and_a_step_without_one_holds_none(tmp_path):
    """A train state saved with its rollout's tree (`save(rollout=)`) holds it: read alone at the step
    (`rollout_state`), placed as its template asks, it is the tree saved, bit for bit, and the train state
    restores as the step saved without one does. A step saved without one holds none, and a weights-only
    snapshot, which resumes nothing, or a mapping saved in a train state's place takes none."""
    import optax
    from affine_run import Regression, dataset

    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0)).fit(dataset(), steps=1, log_every=1)
    checkpoints = Checkpoints(str(tmp_path), keep=Keep(latest=2))
    held = tree(3)
    checkpoints.save(1, state, rollout=held)
    checkpoints.save(2, state.replace(step=jnp.int32(2)))
    checkpoints.wait()
    same(checkpoints.rollout_state(1, template(held)), held)
    assert checkpoints.rollout_state(2, template(held)) is None
    shapes = jax.eval_shape(lambda: state)
    restored = (checkpoints.restore(shapes, step)[0] for step in (1, 2))
    same(next(restored).replace(step=jnp.int32(2)).variables, next(restored).variables)
    with pytest.raises(ValueError):
        checkpoints.save(3, state.replace(step=jnp.int32(3)), weights_only=True, rollout=held)
    with pytest.raises(ValueError):
        checkpoints.save(3, held, rollout=held)


def test_two_keys_of_one_data_and_two_implementations_are_told_apart():
    """The exact-leaf check (`assert_same_leaf`) reads a typed PRNG key's implementation apart from its words:
    two keys of one key data, one `rbg` and one `unsafe_rbg`, which a check of their data alone took for
    one (row 12999), are refused; and the same key is taken."""
    data = jax.random.key_data(jax.random.key(0, impl="rbg"))
    rbg, unsafe = (jax.random.wrap_key_data(data, impl=impl) for impl in ("rbg", "unsafe_rbg"))
    assert_same_leaf(rbg, jax.random.wrap_key_data(data, impl="rbg"))
    with pytest.raises(AssertionError):
        assert_same_leaf(rbg, unsafe)
    # Equal values in other words are told apart: a zero's sign (row 13061: compared by value, they passed).
    with pytest.raises(AssertionError):
        assert_same_leaf(jnp.zeros((2,)), -jnp.zeros((2,)))
