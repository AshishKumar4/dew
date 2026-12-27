"""A process whose emulated GPU failed does not vouch for its tests (tools/nvgpu_lean_run.sh's
NVGPU_LEAN_EXIT_STATUS): CUDA launches return before they run, so one that faults after a test's last
read fails the context with every test green and pytest's report written. The wait that learns of it, a
runtime's as it is torn down, tells nobody, and where nothing waits the process ends before it is known."""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
from tool_support import load

pytestmark = [
    pytest.mark.gpu(reason="an emulated GPU's own driver, whose context a kernel fails"),
    pytest.mark.generations("sm90"),
    pytest.mark.compiles_at_run(reason="its kernel is PTX its own process loads: no check-1 site")]

UNREAD = '''
import ctypes

PTX = b"""
.version 8.0
.target sm_90
.address_size 64
.visible .entry fault() {
  .reg .b64 %address;
  .reg .b32 %value;
  mov.b64 %address, 16;
  mov.b32 %value, 1;
  st.global.u32 [%address], %value;
  ret;
}
"""


def test_a_launch_nothing_reads():
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    context, module, function = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    assert [cuda.cuInit(0), cuda.cuDeviceGet(ctypes.byref(device), 0),
            cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device), cuda.cuCtxSetCurrent(context),
            cuda.cuModuleLoadData(ctypes.byref(module), PTX),
            cuda.cuModuleGetFunction(ctypes.byref(function), module, b"fault")] == [0] * 6
    cuda.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, None, None, None)
'''
WAIT = "    cuda.cuCtxSynchronize()\n"


@pytest.mark.skipif("NVGPU_LEAN_GPU" not in os.environ, reason="a GPU that nvgpu-lean emulates")
@pytest.mark.parametrize("last", [WAIT, ""], ids=["waited", "unwaited"])
def test_a_context_that_fails_after_a_green_report_reddens_its_row(tmp_path, last):
    """The launcher this lane runs in names the status, so the child ends with it: its report says one test
    and no failure, and its row is red for its exit alone."""
    (tmp_path / "test_unread.py").write_text(UNREAD + last)
    report = tmp_path / "report.xml"
    ended = subprocess.run([sys.executable, "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider",
                            f"--rootdir={tmp_path}", f"--junitxml={report}", "test_unread.py"], cwd=tmp_path,
                           capture_output=True, text=True, timeout=600)
    [case] = ET.parse(report).iter("testcase")
    assert not list(case), ended.stdout
    assert ended.returncode == 70, ended.stderr
    red, failed, _ = load("grading", "tools/armada").graded(
        "test_unread.py", [case], [case], {"collected": 1, "deselected": 0}, reported=True,
        returncode=ended.returncode, expired=None, running=None)
    assert red == ["pytest exited 70"]
    assert not failed
