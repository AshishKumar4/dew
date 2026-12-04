"""LPIPS against REPA-E's own perceptual loss (`tools/lpips_reference.py`):
its `LPIPS` on VGG16, run as published, on drawn weights and on the
published ones."""


from tool_support import load

drawn_weights = load("lpips_weights").drawn_weights


