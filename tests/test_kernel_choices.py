"""A run's and a block's kernel choices (`dew.kernels.Kernels`): one field an op, each holding exactly the
kernels that op's selectors serve and a site's own kernels, so a command line offers every kernel and no
other (api03), and a block naming them runs them."""

import dataclasses
import typing

import pytest

from dew import kernels
from dew.nn.kernels import generation
from tools import gen_kernel_choices as kernel_choices


def test_the_kernels_type_names_every_choice_with_exactly_its_kernels():
    """`Kernels`' fields are the kernel choices (`generation.CHOICES`), each a choice among exactly the
    kernels its op's selectors hold (the production modules' every `selection.Op`, the generic path among
    them) or a site decides by name (`generation.SITE_KERNELS`), as `tools.gen_kernel_choices` writes them:
    a command line offers each, and a block names each (`generation.chosen`)."""
    served = {choice: set(names) for choice, names in kernel_choices.served().items()}
    hints = typing.get_type_hints(kernels.Kernels)
    offered = {field.name: {value for member in typing.get_args(hints[field.name])
                            for value in typing.get_args(member)}
               for field in dataclasses.fields(kernels.Kernels)}
    assert set(offered) == set(generation.CHOICES)
    assert offered == {choice: served.get(choice, set()) for choice in offered}


def test_a_block_runs_the_kernels_its_choices_name_and_its_names_over_them():
    """`use(Kernels(...), **names)` names each field it sets and each name over it (`generation.chosen`), the
    choices a dispatch then reads (`dew._cache.KERNEL_CHOICES`); a field left None names nothing."""
    from dew import _cache

    with kernels.use(kernels.Kernels(attention="xla", narrow_copies="on"), attention="reference"):
        assert dict(_cache.KERNEL_CHOICES.value) == {"attention": "reference", "narrow_copies": "on"}
    assert kernels.Kernels().named() == {}
    with pytest.raises(ValueError), kernels.use(narrow_copies="sideways"):
        pass
