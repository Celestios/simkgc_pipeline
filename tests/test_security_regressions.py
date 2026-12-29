"""Security regression tests: secrets must never reach argv, shell
strings, pushed kernel source, or logs. Grep-based, no imports of the
modules under test (they may pull torch/kaggle)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHED = [
    "simkgc_kaggle.py",
    "scripts/kaggle_watch.py",
    "scripts/upload_to_hf.py",
    "src/export.py",
    "src/train.py",
    "src/train_core.py",
    "src/train_embedder.py",
    "src/train_joint.py",
    "src/utils/checkpoint.py",
    "src/demo_inference.py",
]

def _text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")

def test_no_token_cli_args():
    for rel in PATCHED:
        assert "--hf-token" not in _text(rel), rel
        assert '"--token"' not in _text(rel), rel

def test_no_shell_true_in_patched():
    for rel in PATCHED:
        assert "shell=True" not in _text(rel), rel

def test_no_token_prefix_printing():
    for rel in PATCHED:
        assert not re.search(r"token\[:\d+\]", _text(rel), re.I), rel

def test_no_token_injection_into_kernel_source():
    text = _text("scripts/kaggle_watch.py")
    assert "injected_code" not in text
    assert "write_text" not in text

def test_torch_load_weights_only():
    for rel in PATCHED:
        for m in re.finditer(r"torch\.load\(([^)]*)\)", _text(rel)):
            assert "weights_only=True" in m.group(1), (rel, m.group(0))
