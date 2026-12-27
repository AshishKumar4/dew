"""How a server's prompts lie in lanes in a mixed call (`dew.nn.inputs.Admitted.laned`): end to end, each
prompt's lanes after each other and before the next prompt's, so its pieces go on from one another within
the call. A layer that holds a state of each row's own (`dew.nn.linear`) runs each prompt's lanes as one
document, and its row keeps what the last of them leaves."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.inputs import Admitted
from dew.nn.paged_entries import GroupedRows


class Lanes(NamedTuple):
    """Which of each group's `L` lanes go on from the one before them, each `[groups, L]`. A prompt's lanes
    are a document, numbered from 1 in their order; a lane that pads the call is one of its own."""

    follows: jax.Array
    """Whether each lane goes on from the one before it, its prompt's next."""
    last: jax.Array
    """Whether each lane is the last of its document's."""

    @classmethod
    def of(cls, slots: jax.Array, group: int, groups: int) -> Lanes:
        """Those of an admission's pieces at `slots`, group by group, each counted within its group of
        `group` rows, one past them padding."""
        each, none = slots.reshape(groups, -1), jnp.zeros((groups, 1), bool)
        follows = (each[:, 1:] == each[:, :-1]) & (each[:, 1:] < group)
        return cls(jnp.concatenate([none, follows], axis=1), ~jnp.concatenate([follows, none], axis=1))

    @property
    def documents(self) -> jax.Array:
        """Each lane's document."""
        return jnp.cumsum(~self.follows, axis=1, dtype=jnp.int32)

    @property
    def ranks(self) -> jax.Array:
        """How many lanes of its own document lie before each."""
        lane = jnp.arange(self.follows.shape[1], dtype=jnp.int32)
        return lane - jax.lax.cummax(jnp.where(self.follows, 0, lane), axis=1)

    def places(self, marked: jax.Array) -> jax.Array:
        """For each document in turn, one past the place of its one lane `marked`, 0 past a group's last
        document: its first lane, whose state it enters, or its last, whose state it leaves."""
        places = jnp.where(marked, jnp.arange(1, marked.shape[1] + 1, dtype=jnp.int32), 0)
        return jax.vmap(lambda at, place: jnp.zeros_like(place).at[at].max(place))(self.documents - 1, places)

    def leaving(self, slots: jax.Array, group: int) -> jax.Array:
        """Only the last lane of each prompt writes its slot."""
        return jnp.where(self.last.reshape(-1), slots, group)


def seats(admitted: Admitted, group: int) -> GroupedRows:
    """The row each piece of a mixed call leaves its state at, in groups of `group` rows: its slot, or past
    the group's rows where another lane of its prompt follows it in the call."""
    slots = admitted.slots
    if admitted.laned:
        slots = Lanes.of(slots, group, admitted.groups).leaving(slots, group)
    return GroupedRows(slots, admitted.groups)
