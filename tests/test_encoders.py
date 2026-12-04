"""The conditioning seam: an encoder's value reaches the model under one
keyword, and the text mask it carries is what the pooling weighs by, so a
padded row moves nothing.
"""


import json

import jax.numpy as jnp
import numpy as np
import pytest

from dew.inputs import Condition, ConditionEncoder, Field, InputSpec
from dew.nn.dit import TextContext
from dew.registry import to_record

############################################################################################################
# Text pooling reads the mask (T23)
############################################################################################################


def test_a_caption_condition_holds_its_captions_at_the_widths_its_encoder_tokenizes_them():
    """A condition that reads captions holds them as its encoder tokenizes them, each field a row as wide as
    its context: a batch whose captions an encoder of another context tokenized is refused as the run admits
    it, before a step, and one its own encoder tokenized passes (row 9063: only the field's presence was
    checked, and the encoder read captions at whatever width they came). The widths are derived once a
    spec, however many batches it checks (row 10564: a tokenize, or a chat template's render, every step)."""
    from dew.inputs import CharTable

    tokenized = []

    class Counted(CharTable):
        """A character table that counts the captions it tokenizes."""

        def tokenize(self, texts):
            tokenized.append(texts)
            return super().tokenize(texts)

    spec = InputSpec(sample=Field("image", (8, 8, 3)),
                     conditions={"textcontext": Condition(Counted.from_pretrained(tokens=8))})
    image, captions = np.zeros((2, 8, 8, 3), np.float32), ["a cat", "a dog"]
    own = {"image": image, "text": CharTable.from_pretrained(tokens=8).tokenize(captions)}
    for _ in range(3):
        spec.check(own)
    with pytest.raises(ValueError):
        spec.check({"image": image, "text": CharTable.from_pretrained(tokens=4).tokenize(captions)})
    assert len(tokenized) == 1, tokenized


class Echo(ConditionEncoder[str, TextContext]):
    """A user's encoder that is no dataclass, which records its checkpoint alone."""

    def __init__(self, checkpoint: str, params):
        self.checkpoint, self.params = checkpoint, params

    @classmethod
    def from_pretrained(cls, checkpoint: str, *, params=None):
        return cls(checkpoint, {"table": np.ones((4, 2), np.float32)} if params is None else params)

    def tokenize(self, texts):
        return {"ids": np.zeros((len(texts), 1), np.int32)}

    def encode(self, params, tokens):
        ids = tokens["ids"]
        return TextContext(jnp.take(params["table"], ids, axis=0), jnp.ones(ids.shape, bool))

    def recorded_fields(self) -> dict:
        return {"checkpoint": self.checkpoint}


def test_a_users_plain_encoder_binds_back_into_its_condition_around_its_weights():
    """An encoder of the user's own, no dataclass, records its checkpoint and binds back into its
    condition around the weights it is given, which it keeps as they are."""
    weights = {"table": np.full((4, 2), 3.0, np.float32)}
    condition = Condition(Echo("mine", weights), field="caption", unconditional="none")
    rebuilt = Condition.bound(json.loads(json.dumps(to_record(condition, Condition))), params=weights)
    assert type(rebuilt.encoder) is Echo and rebuilt.encoder.params is weights
    assert (rebuilt.encoder.checkpoint, rebuilt.field, rebuilt.unconditional) == ("mine", "caption", "none")


