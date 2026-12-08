"""Dew's correctly rounded fp32 division as a primitive of its own (`correctly_rounded_divide_p`), the object
alone: its rules, its lowerings and its software form are `dew.nn.division`'s, which registers them, so a
reader that recognises the operation (a count of a kernel's work, `templates.operation_work`; a rounding
model) reads it without the division's closure."""

from jax.extend import core

correctly_rounded_divide_p = core.Primitive("correctly_rounded_divide")
"""The correctly rounded fp32 division of two arrays (`correctly_rounded_divide`), an operation of its own so
that its derivatives divide as it does. Its operands broadcast as a binary operation's do: the function
gives it two of one shape, and a batching of one of them leaves the other a scalar or of unit axes
(`batching.defbroadcasting`). Its rounding is a selection among neighbours, so its
tangent is the division's, each quotient in it correctly rounded: `g / d` in the numerator and
`-g * (n / d) / d` in the denominator, the order PyTorch's backward divides in, and its transpose in the
numerator `ct / d`. As `jnp.divide`'s, they divided as XLA does: by the divisor's rounded reciprocal where it
is a constant or a broadcast on a CPU (openxla/xla#51148) and off IEEE on 30 to 50% of quotients on a GPU, so
a quantizer's scale or a rate's gradient left the reference's by an ulp on a third of its entries (row
5277). It is entrywise (`dew.nn.programs.register_entrywise`), which the analyses of a program's entries
read. Run eagerly it is one dispatch of its lowering, as JAX's own operations are: its software form run
eagerly was a program for each of its operations (row 14078: 1,964 programs compiled for one eager loss)."""

exactly_divided_p = core.Primitive("exactly_divided")
"""A division its program asks the GPU's own divider to round to the nearest float (`divided_exactly`): the
quotient XLA's division gives, its StableHLO division marked (`EXACTLY_DIVIDED`) so that its program
compiles for a CUDA GPU with fp32 division rounded to nearest (`-nvptx-prec-divf32=2`,
`templates.compiling.targeted`), where XLA:GPU's own is `div.full`, up to 2 ulps off. The mark rides the
program's StableHLO, which a nested jit's cached trace, a derivative, a batching, a scan's body and a
rematerialization each carry, as no flag a trace sets does. Its operands broadcast as a binary operation's
do (`batching.defbroadcasting`), its tangent and transpose are its own divisions, and it is entrywise
(`dew.nn.programs.register_entrywise`)."""

EXACTLY_DIVIDED = "dew_exactly_divided"
"""The frontend attribute marking a StableHLO division `exactly_divided_p` lowered to."""

