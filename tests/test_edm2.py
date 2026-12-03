"""EDM2's magnitude-preserving U-Net and forced weight normalization.

The recording is NVlabs/edm2's own `UNet` on a tiny configuration
(`tools/edm2_reference.py`) over drawn weights, every zero-initialized gain
drawn so that no branch is switched off, and inputs: its output (`unet`), and
a few steps of its training in train mode, where each forward writes the
normalized weights back (`train`), each seed's inputs drawn again here.
"""



