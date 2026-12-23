"""Confident-label rows and a label's loss derivative, for the categorical and head tests.

A label's loss derivative is Barron, Gnanapragasam and Tschannen's eq. 7 (arXiv:2610.31642): each
other class's probability, and the label's own entry the other classes' summed and negated, so every
row sums to 0. The tests hold each derivative to it from float64, a confident label's included.
"""

