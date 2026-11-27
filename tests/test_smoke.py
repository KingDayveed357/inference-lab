"""M0 smoke tests: the environment is wired up correctly. Replaced by real tests from M2 onward."""

import sys


def test_python_version_is_pinned():
    # PyTorch wheels don't exist for very new Pythons; the project pins 3.12 (.python-version).
    assert sys.version_info[:2] == (3, 12)


def test_packages_import():
    import inferbench
    import tinyinfer

    assert tinyinfer.__version__
    assert inferbench.__version__


def test_torch_is_cpu_build_and_computes():
    import torch

    a = torch.ones(2, 3)
    b = torch.ones(3, 4)
    assert (a @ b).shape == (2, 4)
    assert float((a @ b)[0, 0]) == 3.0
    # This laptop has no NVIDIA GPU; GPU work happens in Week 11 on cloud notebooks.
    assert not torch.cuda.is_available()
