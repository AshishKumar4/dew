"""Load the native inference task for a saved run or published checkpoint.

A run directory holds run.json and checkpoints; sources load through
`dew.interop.Pretrained.load`. Causal text uses TextGeneration, native MDLM
uses MaskedGeneration, DiffusionGemma uses BlockGeneration, and image
diffusion uses TextToImage. Weights are placed once on a mesh
under a layout, the way the trainer places a train state. The default mesh
uses the current pool's devices. A just-trained state needs no reload; its objective's
`pipeline(state)` binds it in place.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from etils import epath
from jax.typing import DTypeLike

from dew._cache import persist_compilations
from dew.batch import Variables
from dew.checkpoints import PYTHON_RUN, RUN_FILE
from dew.inference.images import TextToImage
from dew.inference.tasks import BlockGeneration, MaskedGeneration, TextGeneration, pinned_kernels
from dew.interop.source_options import SourceOptions
from dew.nn.numerics import Numerics
from dew.objectives.base import SavedTask
from dew.registry import dtype_name, import_trusted

if TYPE_CHECKING:
    import numpy as np
    from jax.sharding import Mesh
    from jax.tree_util import KeyPath

    from dew.distributed.placement import Layout, MeshSpec
    from dew.inference.tasks import SavedRun


def pipeline(
    source: str,
    *,
    mesh: MeshSpec | Mesh | None = None,
    layout: Layout | None = None,
    dtype: DTypeLike | None = None,
    param_dtype: DTypeLike | Literal["auto"] | None = None,
    ema: bool | None = None,
    step: int | str | None = None,
    revision: str | None = None,
    trust: Sequence[str] = (),
    options: SourceOptions | None = None,
    precision: Numerics | str | None = None,
) -> TextToImage | TextGeneration | BlockGeneration | MaskedGeneration | SavedTask:
    """Load the inference task for `source`, with its weights placed once.

    `source` is a run directory, a source checkpoint directory or a Hub
    repository holding either. A run loads as the task its recorded objective declares
    (`Objective.saved_task`), including a plugin objective's own task.
    `mesh` places the weights on that mesh under `layout`, or under the
    trainer's default layout when `layout` is None. Without `mesh`, data
    parallelism uses the current pool's devices.

    `dtype` sets the computation dtype, given as a dtype (`jnp.bfloat16`) or
    its name. `param_dtype` sets parameter storage. None and `'auto'` keep
    each tensor's stored dtype, a run's or a source's (a quantized source's
    packed weights decode to the dtype it declares); `jnp.float32` gives a
    source FP32 masters. `ema`
    selects a run's averaged weights: None reads them when the run kept them
    and its live weights otherwise, and True always reads them. `step`
    selects a run's checkpoint and `revision` pins a Hub source; passing
    `revision` for a run directory, or `step` or `ema` for a source, raises
    `ValueError`: they select nothing of it. `trust` names the packages outside Dew a run's record may
    import, and the sources whose own code a load may run (a media processor's,
    LFM3-VL's), as `trust_remote_code` does in transformers. `options` selects
    what a source builds, as a run's `--source` options do (`SourceOptions`:
    a wrapper's language model alone, the prediction depths kept, each layer
    kind's attention, and the dtype its parameters are stored in, where
    `param_dtype` states none); a run's record selects its own, so passing
    them for a run directory raises `ValueError`. `precision` gives a source's task its
    numerics (`Pretrained.load(precision=...)`: its dtypes, and the precision and
    forms its calls trace under); a run's record names its own, so passing it for
    a run directory raises `ValueError`.

    Loading a task also points XLA at the on-disk executable cache, unless a
    cache directory is already set, so a restarted process reuses what it
    already compiled.
    """
    persist_compilations()
    # What the caller trusts, a package a run's record names or a source whose own code its load runs
    # (`dew.registry.trusts_source`), the process trusts from here on.
    import_trusted(None, trust)
    dtype = dtype_name(dtype)
    param_dtype = _stored_dtype(param_dtype)
    if options is not None and (stated := _stored_dtype(options.param_dtype)) is not None:
        if param_dtype not in (None, stated):
            raise ValueError(f"param_dtype is {param_dtype!r} and the source options' is {stated!r}: state "
                             "the storage once")
        param_dtype = stated
    root = epath.Path(source)
    if not root.is_dir():
        # A Hub source is read at the commit its metadata resolved; one holding
        # a run (`HfApi().upload_folder`) or a native model release is pulled whole and loads as it does.
        from dew.interop import sources
        from dew.interop.saved_sources import release_snapshot
        metadata = sources.snapshot(source, revision, weights=False)
        if (metadata / RUN_FILE).is_file() or released_model(epath.Path(metadata)):
            root, revision = epath.Path(release_snapshot(source, metadata)), None
        else:
            revision = metadata.name
    if root.is_dir() and not (root / RUN_FILE).is_file() and any(path.name.isdecimal()
                                                                for path in root.iterdir()):
        raise ValueError(f"{source} holds checkpoint steps but no {RUN_FILE}, the record at the root of "
                         f"every run; a run saved without one gains it at its next save, or write "
                         f"{json.dumps(PYTHON_RUN)} there for a run defined in Python")
    if root.is_dir() and (root / RUN_FILE).is_file():
        if revision is not None:
            raise ValueError("revision pins a Hub source; a run directory has checkpoints, selected by step")
        if options is not None and options != SourceOptions():
            raise ValueError("source options select what a source builds; a run's record selects its own "
                             "model")
        if precision is not None:
            raise ValueError("precision gives a source's task its numerics; a run's record names its own")
        return _from_run(root, mesh=mesh, layout=layout, dtype=dtype,
                         param_dtype=None if param_dtype == "auto" else param_dtype, ema=ema, step=step,
                         trust=trust)
    # A step or an EMA choice beside a source that is no saved run selects nothing of it, a release's
    # recorded average included (`pinned_run`, every saved-run loader's rule).
    from dew.interop.saved_sources import pinned_run

    pinned_run(str(root), step=step, ema=ema)
    if root.is_dir() and released_model(root):
        if revision is not None or (options is not None and options != SourceOptions()) or (
                precision is not None):
            raise ValueError("a native release records its own model, numerics and average: `dtype` and "
                             "`param_dtype` are what a load may set of them")
        from dew.inference.models import ReleasedRun

        return _from_saved(ReleasedRun.of(str(root), trust), mesh=mesh, layout=layout, dtype=dtype,
                           param_dtype=None if param_dtype == "auto" else param_dtype, ema=None)
    if precision is not None and (dtype is not None or param_dtype is not None):
        raise ValueError("precision sets a source's dtype and param_dtype; pass the numerics or the dtypes, "
                         "not both")
    return _from_source(source, mesh=mesh, layout=layout, dtype=dtype, param_dtype=param_dtype,
                        revision=revision, options=SourceOptions() if options is None else options,
                        precision=precision)


def _stored_dtype(dtype: DTypeLike | Literal["auto"] | None) -> str | None:
    """A parameter storage by its name, `auto` for each tensor's own, None where none is stated."""
    return "auto" if isinstance(dtype, str) and dtype == "auto" else dtype_name(dtype)


def released_model(root: epath.Path) -> bool:
    """Whether `root` holds a native release (`dew.interop.releases.native_plan`): a release record
    that states the run it was written of, which a source's own files never state."""
    from dew.interop.release_record import Release

    release = Release.load(str(root))
    return release is not None and release.task is not None and "run" in release.task


def _from_run(root: epath.Path, *, mesh: MeshSpec | Mesh | None, layout: Layout | None,
              dtype: str | None, param_dtype: str | None, ema: bool | None,
              step: int | str | None, trust: Sequence[str]) -> SavedTask:
    """The task the run's recorded objective declares (`Objective.saved_task`), built from the checkpoint
    pinned here (`SavedRun.pinned`, its task's default step where none is asked), which nothing pins
    again."""
    from dew.inference.tasks import SavedRun

    return _from_saved(SavedRun.pinned(str(root), step, trust, mesh=mesh, layout=layout), mesh=mesh,
                       layout=layout, dtype=dtype, param_dtype=param_dtype, ema=ema)


def _from_saved(run: SavedRun, *, mesh: MeshSpec | Mesh | None, layout: Layout | None, dtype: str | None,
                param_dtype: str | None, ema: bool | None) -> SavedTask:
    """The task `run`'s recorded objective declares (`Objective.saved_task`), built from it: a run's pinned
    step or a release of one (`ReleasedRun`)."""
    task = run.objective.saved_task
    if task is None:
        raise TypeError(f"a run of {run.objective.__name__} loads as no task: its class declares no "
                        "`saved_task`")
    # A Dew task loads and traces in the form its run trained in (`SavedRun.formed`).
    return run.formed(lambda: task.from_saved(run, ema=ema, mesh=mesh, layout=layout, dtype=dtype,
                                              param_dtype=param_dtype))


def _from_source(source: str, *, mesh: MeshSpec | Mesh | None, layout: Layout | None,
                 dtype: str | None, param_dtype: str | None,
                 revision: str | None, options: SourceOptions, precision: Numerics | str | None) -> SavedTask:
    from dew.distributed.placement import MeshSpec as DefaultMesh
    from dew.interop import Pretrained, PretrainedPipeline
    from dew.nn.coded_rows import laid_fp8_shares
    from dew.nn.projections import packed_owned, staged_owned

    storage = "auto" if param_dtype is None else param_dtype
    placement = DefaultMesh() if mesh is None else mesh
    # What the source builds, as a run's source loads it (`SourceOptions.keywords`), in the numerics
    # asked for, which set its dtypes.
    loaded = (Pretrained.load(source, revision=revision, mesh=placement, layout=layout, precision=precision,
                              **options.keywords())
              if precision is not None else
              Pretrained.load(source, revision=revision, param_dtype=storage, mesh=placement, layout=layout,
                              **options.keywords())
              if dtype is None else
              Pretrained.load(source, revision=revision, dtype=dtype, param_dtype=storage, mesh=placement,
                              layout=layout, **options.keywords()))
    if not isinstance(loaded, PretrainedPipeline):
        # The task owns the weights it loaded: their projections pack once, where they were placed, their
        # runs stack as its decode's scan reads them (`staged_owned`), and each FP8 release's matrix split
        # inside its steps lies laid for its devices, the one copy it holds (`laid_fp8_shares`, row 21779).
        # (Public bundle.pipeline borrows weights; packing here may relinquish the unpacked device
        # buffers without invalidating a caller's tree.)
        with pinned_kernels(loaded.kernels):
            loaded = replace(loaded, variables=laid_fp8_shares(staged_owned(
                loaded.model, packed_owned(loaded.model, loaded.variables))))
    return loaded.pipeline()


def place(variables: Variables, mesh: MeshSpec | Mesh | None, layout: Layout | None, *,
          dtypes: Callable[[KeyPath, np.dtype], np.dtype] | None = None) -> Variables:
    """Place `variables` on `mesh`, a native mesh or the one a `MeshSpec`
    describes, one leaf at a time, each host leaf cast to the dtype `dtypes(path, dtype)` gives where given
    as it is placed, its placement chosen and checked at that dtype before any leaf moves
    (`dew.distributed.host.HostPlacement`).

    The sharding is the one the trainer gives a train state's parameters under
    `layout`; `dew.distributed.host.stream` places the leaves, updating the
    dict nodes of `variables` in place and rebuilding a frozen one, which a
    task holds, as a dict over the same leaves. Each leaf's logical axes are
    those the tree's own boxes carry (a model's `init` returns them) or the
    table in context (`dew.nn.sharding.boxed`, as a load holds its model's,
    `dew.nn.sharding.drawn_axes`); a plain tree with neither is split over
    fsdp by its shapes alone, and a tensor or expert split needs the table.
    """
    from dew.distributed.host import HostPlacement
    from dew.distributed.placement import MeshSpec as DefaultMesh, device_mesh

    placement = HostPlacement(device_mesh(DefaultMesh() if mesh is None else mesh), layout)
    return placement.place(variables, dtypes=dtypes, in_place=True)
