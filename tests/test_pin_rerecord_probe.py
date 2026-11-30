import os
from pathlib import Path
import shutil
import subprocess
import sys

import test_inkling2_draft as ink


def test_rerecord_and_compare(monkeypatch, tmp_path):
    repo = Path(__file__).resolve().parents[1]
    package = tmp_path / 'transformers'
    cached = tmp_path / 'uv'
    install = subprocess.run(['uv', 'pip', 'install', '--target', str(package), '--cache-dir', str(cached), '--no-deps',
                              'transformers @ git+https://github.com/huggingface/transformers@3a96649547593bacad4b65d43442ccdf15d0ae0f'],
                             capture_output=True, text=True)
    assert install.returncode == 0, install.stdout + install.stderr
    tiny = tmp_path / 'tests' / 'fixtures' / 'inkling2-tiny'
    shutil.copytree(ink.TINY, tiny)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(map(str, (package, repo/'src', repo/'tools', repo/'tests')))}
    script = """
import sys
from functools import partial
from pathlib import Path
import inkling2_fixture as rec
import recorded_references as records

root = Path.cwd()
rec.TINY = Path(sys.argv[1])
records.save = partial(records.save, root=root)
rec.write_draft_recording()
"""
    subprocess.run([sys.executable, '-c', script, str(tiny)], env=env, cwd=tmp_path, check=True)
    recording = tiny / 'recorded_draft.npz'
    if 'ARMADA_ARTIFACTS' in os.environ:
        shutil.copyfile(recording, Path(os.environ['ARMADA_ARTIFACTS']) / recording.name)
        print(f'run_tests: evidence {recording.name}', flush=True)
    monkeypatch.setattr(ink, 'RECORDED', recording)
    source = ink.source.__wrapped__()
    for leaf in ('context', 'logits'):
        ink.test_its_taps_and_draft_are_on_par_with_the_releases(source, 'draft', 'float32', leaf)
        print(f'INKLING FP32 {leaf} GREEN', flush=True)
