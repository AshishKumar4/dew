"""`compiling.compiled`'s step-down (row 2384): a spilling launch's config refused and its program lowered
afresh at the next, what the run keeps the program lowered then; a program of no template launch
compiles as jit does."""




from dew import _devices
from dew.nn.kernels import assembled


def test_the_compile_gate_reads_machine_code_or_fails_a_kernel_it_could_not_read():
    """The gate's disassembler (nvdisasm, the ci extra's) is in every suite lock, and a kernel whose machine
    code went unread fails the gate as an unread register count does (row 4071)."""
    import kernel_compile as kc

    assert _devices.nvdisasm() is not None
    unread = assembled.Binary("product", None, 168, 0, "triton", 1024, sass=None, uses_tmem=False)
    assert kc.resource_failures([unread], 232448)
