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


def test_a_selector_asks_each_kernel_once_and_none_past_the_one_taking_the_call():
    """An op that names no preference runs its first kernel taking a call, its native kernels first, each
    kernel's requirements asked once and none past the one taking it (`selection.decided`): a requirement
    may derive a launch's plan, and the selector asked every native kernel to name the one it preferred, then
    that one again to run it (row 15605: an ordinary grouped GEMM's Triton and CUTLASS requirements derived
    where Mosaic GPU's took it). Where no native kernel takes the call, the first of them is the one
    preferred, its refusal the route's, and the generic kernel runs, each kernel asked once. A declared
    cell's kernel taking its call is the only one asked, its receipt naming the kernel the op's order
    prefers unasked (an A100's declared CUTLASS forward asked Mosaic's and Triton's requirements for its
    report); one refusing it is not asked again as the op's order passes it."""
    import collections
    import dataclasses

    from dew.nn.kernels import selection

    asked: collections.Counter[str] = collections.Counter()

    @dataclasses.dataclass(frozen=True)
    class Call:
        taking: frozenset[str]
        cell: tuple[str, str] = ("sm80", "forward")

    def kernel(name: str, *, generic: bool = False) -> selection.Kernel:
        def holds(case: Call) -> bool:
            asked[name] += 1
            return name in case.taking

        return selection.Kernel(name, (selection.Requirement(f"{name} takes it", holds,
                                                             row=generation.INHERENT),), generic=generic)

    kernels = (kernel("first"), kernel("second"), kernel("third"), kernel("portable", generic=True))
    choice = generation.Choice("grouped_matmul")
    op = selection.Op(choice, kernels)
    taken = selection.decided(op, Call(frozenset({"second", "third", "portable"})))
    assert (taken.kernel, taken.preferred, taken.refusal) == ("second", "second", None)
    assert asked == {"first": 1, "second": 1}
    asked.clear()
    generic = selection.decided(op, Call(frozenset({"portable"})))
    assert (generic.kernel, generic.preferred) == ("portable", "first")
    assert generic.refusal is not None and generic.refusal.code == "first takes it"
    assert asked == {"first": 1, "second": 1, "third": 1, "portable": 1}
    asked.clear()
    declaring = {name: selection.Op(choice, kernels, declared={Call.cell: (declared, "a receipt")})
                 for name, declared in (("third", kernels[2]), ("first", kernels[0]))}
    measured = selection.decided(declaring["third"], Call(frozenset({"first", "second", "third"})))
    assert (measured.kernel, measured.preferred) == ("third", "first")
    assert measured.refusal is not None and measured.refusal.kind == "measured"
    assert asked == {"third": 1}
    asked.clear()
    passed = selection.decided(declaring["first"], Call(frozenset({"second"})))
    assert (passed.kernel, passed.preferred, passed.refusal) == ("second", "second", None)
    assert asked == {"first": 1, "second": 1}
