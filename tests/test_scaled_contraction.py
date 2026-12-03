"""The scaled contraction (`scaled_contraction_p`): a sum of contractions of products and quotients formed
apart from their binades, its every order the primitive again."""


from dew.nn.kernels.templates.scaled_contraction import Form

DIVIDED = Form(("", ""), ((1, (((0, 1),),)),), "", divisor=((1, (((1, 1),),)),), divided="")
"""`x / y`, `y` the divisor's own sum."""


SPREAD = [[2.0 ** 127], [-(2.0 ** 127)], [2.0 ** -30], [0.0]]
"""Values that cancel past fp32's range beside a part far beneath them (row 12452's witness)."""


