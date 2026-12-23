"""A torch transformer's parameters in Dew's layout and its gradients back, for the parity tests that
load a torch reference's weights and compare gradients in its own names: kernels as [in, out], the output
projection read per head."""


def node(tree, path: tuple[str, ...]):
    """The node at `path` in a nested tree."""
    for key in path:
        tree = tree[key]
    return tree
