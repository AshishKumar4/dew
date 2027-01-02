"""Constructor-checked records that keep only the fields a translator states."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping

from dew import _records
from dew.registry import Configured, configured, from_record


class NativeFields[Value](dict[str, Configured]):
    """A native value's supplied fields, without its unmentioned defaults.

    The record keeps checkpoint serialization independent of constructor
    defaults. Its typed value is rebuilt from the current record, so edits
    to a field are read against the same native declarations. A copy made
    as a plain dict (`dict(record)`, `{**record}`) has no `.value`: edit the
    record itself, or build its value first.
    """

    def __init__(self, owner: type[Value], fields: Mapping[str, object]):
        super().__init__((name, configured(value)) for name, value in fields.items())
        self._owner = owner

    def copy(self) -> NativeFields[Value]:
        """Keep the native owner when a caller edits a shallow record copy."""
        return NativeFields(self._owner, self)

    @property
    def value(self) -> Value:
        """Build the native value from the fields this record currently holds."""
        return from_record(self._owner, self)


def native_fields[**Fields, Value](constructor: Callable[Fields, Value]
                                 ) -> Callable[Fields, NativeFields[Value]]:
    """Use the native constructor's signature to check a translated record."""
    if not isinstance(constructor, type):
        raise TypeError("a native record names its value class")

    def recorded(*args: Fields.args, **kwargs: Fields.kwargs) -> NativeFields[Value]:
        if args:
            raise TypeError("a constructor record states its fields by name")
        return NativeFields(constructor, kwargs)

    return recorded


@functools.cache
def declared_section(wrapper: str, section: str, *, default: bool = False) -> str | None:
    """The one type transformers' config class of `wrapper` reads its nested `section` (`vision_config`) as
    (`sub_configs`); for a section that takes any (`AutoConfig`), None, or the type it has where the config
    states none with `default`. None too where transformers has no such class, or the class no such section.
    It imports the wrapper's config module, which a stated type never needs."""
    from transformers import CONFIG_MAPPING, PretrainedConfig

    if wrapper not in CONFIG_MAPPING or section not in CONFIG_MAPPING[wrapper].sub_configs:
        return None
    held = CONFIG_MAPPING[wrapper].sub_configs[section]
    if isinstance(held, type) and issubclass(held, PretrainedConfig):
        return held.model_type or None
    built = getattr(CONFIG_MAPPING[wrapper](), section, None) if default else None
    return built.model_type or None if isinstance(built, PretrainedConfig) else None


def flag(config: Mapping[str, object], name: str, *, default: bool) -> bool:
    """One boolean diffusers config field, read as diffusers reads it: a
    missing field is the class's default, and a null one is False, since
    diffusers only tests the value's truth (a null `flip_sin_to_cos` embeds
    sin first although the default is True). SDXL's UNets store
    `upcast_attention: null`."""
    if name not in config:
        return default
    value = config[name]
    return False if value is None else _records.boolean(value, name)


# written from transformers' base config (tools/gen_hf_metadata.py)
HF_METADATA = frozenset({
    "_name_or_path",
    "architectures",
    "chunk_size_feed_forward",
    "dtype",
    "id2label",
    "is_encoder_decoder",
    "label2id",
    "model_type",
    "output_attentions",
    "output_hidden_states",
    "problem_type",
    "return_dict",
    "torch_dtype",
    "transformers_version",
})
"""The fields every Hugging Face config serializes that describe no computation: what transformers' base
config writes (`PretrainedConfig().to_dict()`: its classes and release, its output and return flags, its label
maps and task), and `torch_dtype`, the name transformers 4 wrote `dtype` under, which its configs still read.
A translator that refuses fields it does not read leaves these out, beside its own. Written from the pinned
transformers by tools/gen_hf_metadata.py, where reading them off transformers at import imported it, 6.6 s of
a fresh process that translates a config on armada."""
