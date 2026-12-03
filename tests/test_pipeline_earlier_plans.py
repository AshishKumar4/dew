"""Earlier data plans: positions a main saved under plan 14, which described each stage of its order in place,
read by this Dew as its own; and one of 7, which it reads none of."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import Checkpointable, Closeable, DataPartition, Loading
from dew.data.pipeline import Pipeline


def _ids(stream, batches: int) -> list[list[int]]:
    return [np.asarray(next(stream)["id"]).tolist() for _ in range(batches)]


SAVED_BEFORE_THE_MOVE = Path(__file__).with_name("fixtures") / "positions" / "main-cdc45f8f9"
"""Positions main saved at cdc45f8f9, before the condition encoders moved to dew.interop (row 5996), of
chains whose steps depend on one (`conditioned_step.Conditioned`)."""


SAVED_UNDER_15 = Path(__file__).with_name("fixtures") / "positions" / "main-966b2031c"
"""Positions main saved at 966b2031c, under plan 15, which described a step without the fields its repr
hides, of the chains `hidden_field_positions` builds: a read and phases through such a step
(`Remapped`), and a global order and phases of global orders batched by such a function (`Stacked`)."""

SAVED_UNDER_16 = Path(__file__).with_name("fixtures") / "positions" / "main-47a76d52d"
"""A position main saved at 47a76d52d, under plan 16, before a phases' position's version was read from its
phase's reader: phases through a step whose table its repr hides (`hidden_field_positions`)."""

SAVED_BY_GRAINS_PACKER = Path(__file__).with_name("fixtures") / "positions" / "main-45131ca01"
"""Positions main saved at 45131ca01, while Grain's concatenating packer laid a concatenating pack's windows
(row 9059): its own position, the remainder it held a slice of its document, a window emitted after it, its
cuts overlapped or not (`concatenated_positions`)."""


@pytest.mark.parametrize(("saved_at", "module", "name"), [
    (SAVED_BEFORE_THE_MOVE, "saved_positions_support", "conditioned_phases"),
    (SAVED_BEFORE_THE_MOVE, "saved_positions_support", "conditioned_mixture"),
    (SAVED_UNDER_15, "hidden_field_positions", "hidden"),
    (SAVED_UNDER_15, "hidden_field_positions", "hidden_phases"),
    (SAVED_UNDER_15, "hidden_field_positions", "hidden_global"),
    (SAVED_UNDER_15, "hidden_field_positions", "hidden_global_phases"),
    (SAVED_UNDER_16, "hidden_field_positions", "hidden_phases"),
    (SAVED_BY_GRAINS_PACKER, "concatenated_positions", "concatenated"),
    (SAVED_BY_GRAINS_PACKER, "concatenated_positions", "concatenated_overlapped"),
    (SAVED_BY_GRAINS_PACKER, "concatenated_positions", "concatenated_overlapped_later")])
def test_a_position_an_earlier_dew_saved_resumes_where_it_stopped(saved_at, module, name):
    """A position an earlier Dew saved resumes onto the rows a read of the same chain stopped where it
    stopped reads next. Saved while a step's encoder was dew.inputs's: a phased read past its first phase,
    whose finished phase's identity hashed its steps, and a mix whose member holding the step is kept by its
    digest, each holding the class's earlier path, which this Dew reads as its path now and hashes as the
    path it had (`dew._records.MOVED_PATHS`). Saved under plan 15, which described a step without the fields
    its repr hides: a read and phases through such a step, and a global order and phases of global orders
    batched by such a function, read by the plan, and compared with the order, as 15 described its steps
    (`Plan.under`, `Plan.order_under`), where the record of a run saved since plan 15 hit PlanChanged on its
    steps (train 1013's review, F3) and a global order's position on its order (train 1016's review, F1;
    phases of them, train 1018's, F2). Saved under plan 16 with no version of its own, phases through such a
    step, read as its phase's reader's plan records (train 1018's review, F3). Saved while Grain's
    concatenating packer laid a pack's windows, its position Grain's, cut through a document or not, its
    cuts overlapped or not: Dew's packer reads it (row 9059)."""
    import importlib

    from resumed_support import resumed_as_read

    loader, steps = importlib.import_module(module).SAVED[name]
    stopped, restored = resumed_as_read(loader, steps, (saved_at / f"{name}.position").read_bytes(),
                                        lambda batch: np.asarray(batch["id"]).tolist(), 3)
    assert restored == stopped and stopped


def _saved(chain, **options) -> tuple[bytes, list[list[int]]]:
    """A streamed per-share read of `chain`, saved after two batches, and the two it reads next."""
    stream = compile(chain, read="streamed", loading=Loading(workers=0), **options).train(DataPartition())
    try:
        _ids(stream, 2)
        return stream.get_state(), _ids(stream, 2)
    finally:
        stream.close()


def _edited(state: bytes, edit) -> bytes:
    """`state`, a per-share position, with `edit` applied to its decoded record."""
    decoded = json.loads(state)
    edit(decoded)
    return json.dumps(decoded).encode()


@dataclasses.dataclass(frozen=True)
class Unopened(Memory):
    """A store whose records refuse to open once `refused` holds the error (a store whose manifest a later
    write left unreadable), an error of its own whatever position is restored."""

    refused: list[ValueError] = dataclasses.field(default_factory=list, compare=False)

    def records(self, read):
        if self.refused:
            raise self.refused[0]
        return super().records(read)


def test_a_position_another_grain_wrote_whose_read_fails_to_open_raises_that_failure():
    """A position another Grain wrote is refused as that Grain's only where its iterators refuse its
    state: a read that fails to open (its store's own error) raises that error, never a version's refusal
    naming Grains that read alike (row 12178: every open's failure was refused as the other Grain's)."""
    from dew.data.plan import PlanChanged

    refused: list[ValueError] = []
    chain = Pipeline(Unopened({"id": np.arange(1, 25, dtype=np.int32)}, identity="ids", refused=refused)
                     ).repeat().batch(2)
    saved, _ = _saved(chain)

    def other_grain(decoded):
        decoded["dew_data_plan"]["rules"]["grain"] = "0.0.1"

    stream = compile(chain, read="streamed", loading=Loading(workers=0)).train(DataPartition())
    assert isinstance(stream, Checkpointable) and isinstance(stream, Closeable)
    unreadable = ValueError("the store's manifest is unreadable")
    refused.append(unreadable)
    try:
        with pytest.raises(ValueError) as raised:
            stream.set_state(_edited(saved, other_grain))
        assert raised.value is unreadable and not isinstance(raised.value, PlanChanged), raised.value
    finally:
        stream.close()
