"""A run's and a block's kernel choices (`dew.kernels.Kernels`): one field an op, each holding exactly the
kernels that op's selectors serve and a site's own kernels, so a command line offers every kernel and no
other (api03), and a block naming them runs them."""

import dataclasses
import typing

from dew import kernels
from dew.nn.kernels import generation


def test_the_kernels_type_names_every_choice_with_exactly_its_kernels():
    """`Kernels`' fields are the kernel choices (`generation.CHOICES`), each a choice among exactly the
    kernels its op's selectors hold (`tools/kernel_choices.served`, the production modules' every
    `selection.Op`, the generic path among them) or a site decides by name (`generation.SITE_KERNELS`), and
    its block is the one `tools/kernel_choices.py` writes from them (row 12776): a kernel added to an op, or
    a choice added, without its field fails here."""
    from tools import kernel_choices

    served = kernel_choices.served()
    text = kernel_choices.MODULE.read_text()
    first, last = kernel_choices.block(text)
    wanted = kernel_choices.rendered(served, kernel_choices.keyword_only_now())
    assert text.splitlines()[first:last + 1] == wanted
    hints = typing.get_type_hints(kernels.Kernels)
    offered = {field.name: frozenset(value for member in typing.get_args(hints[field.name])
                                     for value in typing.get_args(member))
               for field in dataclasses.fields(kernels.Kernels)}
    assert set(offered) == set(map(str, generation.CHOICES)) and offered == served


def test_an_ops_bound_call_is_stated_by_its_choice_whatever_its_declared_cells_hold():
    """An op's call bound to its named choice (`selection.Op.bound`, a pullback run outside its forward's
    scope) holds that choice and its kernel's name alone, what it reads: an identity states it (a marked
    span's key, `dew._stated`) whatever the op's declared cells hold, one no statement holds among them, where
    it walked every cell at each span (the grouped GEMM's 0.26 s a span: 29 of a ternary product's 53 s, and
    143 of a wide MLP contract's 167 s)."""
    from dew._stated import stated
    from dew.nn.kernels import grouped_matmul

    (scope, _), cell = next(iter(grouped_matmul.GROUPED.declared.items()))
    op = dataclasses.replace(grouped_matmul.GROUPED,
                             declared={**grouped_matmul.GROUPED.declared, (scope, object()): cell})

    def doubled(x):
        return 2 * x

    with generation.chosen(grouped_matmul="xla"):
        bound, plain = op.bound(doubled), grouped_matmul.GROUPED.bound(doubled)
    assert bound is not doubled
    assert stated(bound, "an op's bound call") == stated(plain, "its op's own bound call")
