"""Regression: _load_extension must create the build directories.

torch.utils.cpp_extension.load() does not create build_directory:
its FileBaton opens <build_directory>/lock and raises
FileNotFoundError when the directory does not exist yet (observed
on Kaggle, PACKBOOST_BUILD_DIR=/kaggle/working/pb_build).
"""
import os

import packboost.cuda as cuda_pkg


def test_load_extension_creates_build_directories(tmp_path, monkeypatch):
    build_dir = tmp_path / "nested" / "pb_build"
    ext_dir = tmp_path / "nested" / "torch_extensions"
    assert not build_dir.exists()
    assert not ext_dir.exists()

    monkeypatch.setenv("PACKBOOST_BUILD_DIR", str(build_dir))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(ext_dir))

    captured = {}

    def fake_load(**kwargs):
        captured.update(kwargs)
        # Simulate torch's FileBaton: opening the lock must not raise.
        fd = os.open(os.path.join(kwargs["build_directory"], "lock"),
                     os.O_CREAT | os.O_EXCL)
        os.close(fd)
        return object()

    monkeypatch.setattr(cuda_pkg, "load", fake_load)
    cuda_pkg._load_extension()

    assert build_dir.is_dir()
    assert ext_dir.is_dir()
    assert captured["build_directory"] == str(build_dir)
    assert captured["name"] == "packboost_cuda_kernels"
