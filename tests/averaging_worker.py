"""One process of a real pool averaging runs (`dew.checkpoints.averaged`).

Driven by tests/test_multiprocess.py. The runs are the small decoder of
`multiprocess_worker`, trained or saved here; each mode records what it saw
into --out, and the test reads it back.

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool
joins before any JAX backend opens.
"""

from __future__ import annotations


from multiprocess_worker import TINY, dump_params, token_data, token_trainer
from process_support import serve_mode, worker_parser

from dew.data import Loading


def averaged_runs(args) -> dict:
    """Two runs of the small decoder from one start, one step and two, averaged in the pool
    (`dew.checkpoints.averaged`), its runs read onto the pool's mesh: each process takes the mean of
    the shards it holds, which every process then gathers whole."""
    import jax

    from dew.checkpoints import averaged
    from dew.training import Layout, MeshSpec

    runs = []
    for name, steps in (("one", 1), ("two", 2)):
        trainer = token_trainer(name, args.run_dir, args.fsdp_size, args.seq_len)
        trainer.fit(token_data(args, packed=False, loading=Loading(workers=0)), steps=steps, log_every=100,
                    checkpoint_every=steps)
        assert trainer.checkpoints is not None
        trainer.checkpoints.wait()
        runs.append(trainer.checkpoints.directory)
    average = averaged(runs, ema=False, mesh=MeshSpec(fsdp=args.fsdp_size), layout=Layout(min_shard=TINY))
    dump_params(args.out.with_suffix(".npz"), average.variables)
    def split(leaf) -> bool:
        # Whether this process holds only part of the leaf: its distinct blocks hold fewer values.
        blocks = {tuple((part.start, part.stop) for part in shard.index): shard.data.size
                  for shard in leaf.addressable_shards}
        return sum(blocks.values()) < leaf.size

    return {"runs": runs, "read": [list(entry) for entry in average.runs],
            "split": any(isinstance(leaf, jax.Array) and split(leaf)
                         for leaf in jax.tree.leaves(average.variables))}


MODES = {"averaged": averaged_runs}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--run-dir")
    parser.add_argument("--tokens", help="the committed token store the runs train on")
    parser.add_argument("--held-tokens")
    parser.add_argument("--seq-len", type=int, default=8)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
