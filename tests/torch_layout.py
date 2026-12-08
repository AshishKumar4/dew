"""A torch transformer's parameters in Dew's layout and its gradients back, for the parity tests that
load a torch reference's weights and compare gradients in its own names: kernels as [in, out], the output
projection read per head."""

import numpy as np


def output_heads(value: np.ndarray, heads: int) -> np.ndarray:
    """A torch [out, heads * head] output projection as Dew's [heads, head, out] kernel."""
    return value.T.reshape(heads, -1, value.shape[0])


def output_merged(value: np.ndarray) -> np.ndarray:
    """`output_heads`'s inverse."""
    return value.reshape(-1, value.shape[-1]).T


def dew_kernel(value: np.ndarray) -> np.ndarray:
    """A torch linear weight [out, in] as [in, out], or a conv's [out, in, h, w] as [h, w, in, out]."""
    return value.transpose(2, 3, 1, 0) if value.ndim == 4 else value.T


def torch_kernel(value: np.ndarray) -> np.ndarray:
    """`dew_kernel`'s inverse."""
    return value.transpose(3, 2, 0, 1) if value.ndim == 4 else value.T


def dew_leaf(path: tuple[str, ...], value: np.ndarray, heads: int) -> np.ndarray:
    """A torch tensor other than a fused qkv in Dew's layout at Dew `path`: the output projection per
    head, any other kernel as [in, out], the rest as stored."""
    if path[-2:] == ("to_out_0", "kernel"):
        return output_heads(value, heads)
    return dew_kernel(value) if path[-1] == "kernel" else value


def torch_leaf(path: tuple[str, ...], value: np.ndarray) -> np.ndarray:
    """`dew_leaf`'s inverse."""
    if path[-2:] == ("to_out_0", "kernel"):
        return output_merged(value)
    return torch_kernel(value) if path[-1] == "kernel" else value


def node(tree, path: tuple[str, ...]):
    """The node at `path` in a nested tree."""
    for key in path:
        tree = tree[key]
    return tree
