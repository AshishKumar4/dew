"""The vocabulary head's check-1 matrix (tests/kernel_matrix.py): a decode step's or a serving slot's fp32
states over a tied bf16 embedding through the head's route (`precision.head_product`, its selector
`head_product.HEAD`, row 14390), its launch reading the table as stored on par with XLA's widened fp32
product, its logits and both cotangents, from the same product in float64.

The kernel under test is the head's launch, named where the cells run it (no receipt yet qualifies it, so its
selector takes it by name alone): the cells' `CHOICES` are `head`.

What the route serves is read from the head's own selector: the product traced for its shapes as the case's
generation with the launch named, the route its choice reports the launch.
"""



VOCAB, DEPTH = 4096, 1024
"""The head's vocabulary and its states' depth."""
CHOICES = frozenset({"head"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run `head`
`pallas` and every choice outside `CHOICES` at XLA."""
