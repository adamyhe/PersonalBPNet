"""Tests for CLIPNET_TF Hugging Face autodownload and path resolution."""

import builtins
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from personal_bpnet import CLIPNET_TF
from personal_bpnet.clipnet_tensorflow import (
    DEFAULT_HF_REPO,
    _parse_hf_spec,
    is_hf_source,
    resolve_pretrained_paths,
)


def _write_dummy_clipnet_h5(path, counts_head_only=False):
    """Write a minimal valid CLIPNET TensorFlow-format HDF5 weight file."""

    def add_bn(grp, name, channels):
        g = grp.create_group(f"{name}/{name}")
        g.create_dataset("gamma:0", data=np.ones(channels, dtype=np.float32))
        g.create_dataset("beta:0", data=np.zeros(channels, dtype=np.float32))
        g.create_dataset("moving_mean:0", data=np.zeros(channels, dtype=np.float32))
        g.create_dataset("moving_variance:0", data=np.ones(channels, dtype=np.float32))

    def add_conv(grp, name, kernel_size, in_ch, out_ch):
        g = grp.create_group(f"{name}/{name}")
        # TF Conv1D kernel shape is (kernel_size, in_channels, out_channels)
        g.create_dataset(
            "kernel:0",
            data=np.zeros((kernel_size, in_ch, out_ch), dtype=np.float32),
        )
        g.create_dataset("bias:0", data=np.zeros(out_ch, dtype=np.float32))

    def add_dense(grp, name, in_features, out_features):
        g = grp.create_group(f"{name}/{name}")
        # TF Dense kernel shape is (in_features, out_features)
        g.create_dataset(
            "kernel:0",
            data=np.zeros((in_features, out_features), dtype=np.float32),
        )
        g.create_dataset("bias:0", data=np.zeros(out_features, dtype=np.float32))

    with h5py.File(path, "w") as h5:
        w = h5.create_group("model_weights")
        add_bn(w, "batch_normalization", 4)
        add_conv(w, "conv1d", 8, 4, 64)
        add_bn(w, "batch_normalization_1", 64)
        add_conv(w, "conv1d_1", 4, 64, 64)
        add_bn(w, "batch_normalization_2", 64)
        add_conv(w, "conv1d_2", 1, 64, 64)
        for i in range(1, 10):
            add_conv(w, f"conv1d_{i + 2}", 3, 64, 64)
            add_bn(w, f"batch_normalization_{(2 * i - 1) + 2}", 64)
            add_bn(w, f"batch_normalization_{(2 * i - 1) + 3}", 64)
        if counts_head_only:
            add_dense(w, "new_dense", 64, 1)
            add_bn(w, "new_batch_normalization", 1)
        else:
            add_dense(w, "dense", 7872, 1000)
            add_bn(w, "batch_normalization_21", 1000)
            add_dense(w, "dense_1", 64, 1)
            add_bn(w, "batch_normalization_22", 1)


@pytest.fixture
def fake_hf_hub(monkeypatch, tmp_path):
    """Install a fake `huggingface_hub` module whose `hf_hub_download` records
    calls and writes/returns real dummy `.h5` files in `tmp_path`."""
    calls = []
    h5_full = tmp_path / "cached_full.h5"
    h5_counts = tmp_path / "cached_counts.h5"
    _write_dummy_clipnet_h5(h5_full, counts_head_only=False)
    _write_dummy_clipnet_h5(h5_counts, counts_head_only=True)

    def fake_download(
        repo_id,
        filename,
        revision=None,
        cache_dir=None,
        token=None,
        local_files_only=False,
    ):
        calls.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "revision": revision,
                "cache_dir": cache_dir,
                "token": token,
                "local_files_only": local_files_only,
            }
        )
        return str(h5_counts if "counts" in repo_id else h5_full)

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)
    return calls


class TestHFSpecParsing:
    def test_is_hf_source_recognizes_repos_and_uris(self):
        assert is_hf_source("adamyhe/clipnet")
        assert is_hf_source("adamyhe/clipnet@v1.0")
        assert is_hf_source("hf://adamyhe/clipnet")
        assert is_hf_source("hf://adamyhe/clipnet/fold_1.h5")
        assert is_hf_source("hf://adamyhe/clipnet@main/sub/fold_1.h5")

    def test_is_hf_source_rejects_local_and_invalid_paths(self, tmp_path, monkeypatch):
        local_file = tmp_path / "fold_1.h5"
        local_file.write_bytes(b"")
        assert not is_hf_source(str(local_file))
        assert not is_hf_source(str(tmp_path))
        assert not is_hf_source(Path("adamyhe/clipnet"))

        # Even a local directory shaped like "owner/repo" must win as local
        monkeypatch.chdir(tmp_path)
        (tmp_path / "adamyhe" / "clipnet").mkdir(parents=True)
        assert not is_hf_source("adamyhe/clipnet")

        # Missing local paths / weight files should not be treated as HF repos
        assert not is_hf_source("./missing_dir")
        assert not is_hf_source("/abs/missing")
        assert not is_hf_source("~/missing")
        assert not is_hf_source("missing_dir/fold_1.h5")
        assert not is_hf_source("fold_1.h5")
        assert not is_hf_source("model.torch")
        assert not is_hf_source("adamyhe/clipnet@")
        assert not is_hf_source("a/b/c")

    def test_parse_hf_spec(self):
        assert _parse_hf_spec("adamyhe/clipnet") == ("adamyhe/clipnet", None, None)
        assert _parse_hf_spec("adamyhe/clipnet@v2") == ("adamyhe/clipnet", None, "v2")
        assert _parse_hf_spec("hf://adamyhe/clipnet/") == (
            "adamyhe/clipnet",
            None,
            None,
        )
        assert _parse_hf_spec("hf://adamyhe/clipnet/fold_3.h5") == (
            "adamyhe/clipnet",
            "fold_3.h5",
            None,
        )
        assert _parse_hf_spec("hf://adamyhe/clipnet@abc/sub/fold_3.h5") == (
            "adamyhe/clipnet",
            "sub/fold_3.h5",
            "abc",
        )

        for bad in ("hf://onlyone", "adamyhe/clipnet@", "hf://owner/@rev", "hf://"):
            with pytest.raises(ValueError):
                _parse_hf_spec(bad)


class TestResolvePretrainedPaths:
    def test_default_downloads_nine_folds(self, fake_hf_hub):
        paths = resolve_pretrained_paths()
        assert len(paths) == 9
        assert [c["filename"] for c in fake_hf_hub] == [
            f"fold_{i}.h5" for i in range(1, 10)
        ]
        assert all(c["repo_id"] == DEFAULT_HF_REPO for c in fake_hf_hub)

    def test_hf_single_file_uri(self, fake_hf_hub):
        paths = resolve_pretrained_paths("hf://adamyhe/clipnet@rev1/fold_4.h5")
        assert len(paths) == 1
        assert fake_hf_hub == [
            {
                "repo_id": "adamyhe/clipnet",
                "filename": "fold_4.h5",
                "revision": "rev1",
                "cache_dir": None,
                "token": None,
                "local_files_only": False,
            }
        ]

    def test_conflicting_revision_raises(self, fake_hf_hub):
        with pytest.raises(ValueError, match="Conflicting revisions"):
            resolve_pretrained_paths("adamyhe/clipnet@rev1", revision="rev2")

    def test_folds_with_single_file_uri_raises(self, fake_hf_hub):
        with pytest.raises(ValueError, match="single file"):
            resolve_pretrained_paths("hf://adamyhe/clipnet/fold_1.h5", folds=[1, 2])

    def test_local_directory_and_file_bypass_hub(self, fake_hf_hub, tmp_path):
        d = tmp_path / "models"
        d.mkdir()
        assert resolve_pretrained_paths(str(d), folds=[1, 2]) == [
            str(d / "fold_1.h5"),
            str(d / "fold_2.h5"),
        ]
        f = d / "fold_1.h5"
        f.write_bytes(b"")
        assert resolve_pretrained_paths(str(f)) == [str(f)]
        assert fake_hf_hub == []


class TestCLIPNETTFPretrained:
    def test_from_pretrained_default_and_options(self, fake_hf_hub):
        model = CLIPNET_TF.from_pretrained()
        assert isinstance(model, CLIPNET_TF)
        assert fake_hf_hub[-1]["repo_id"] == DEFAULT_HF_REPO
        assert fake_hf_hub[-1]["filename"] == "fold_1.h5"

        model.eval()
        with torch.no_grad():
            prof, counts = model(torch.zeros(1, 4, 1000))
        assert prof.shape == (1, 1000)
        assert counts.shape == (1, 1)

        CLIPNET_TF.from_pretrained(
            "adamyhe/clipnet",
            fold=5,
            revision="v1",
            cache_dir="/tmp/cache",
            token="tok",
            local_files_only=True,
        )
        assert fake_hf_hub[-1] == {
            "repo_id": "adamyhe/clipnet",
            "filename": "fold_5.h5",
            "revision": "v1",
            "cache_dir": "/tmp/cache",
            "token": "tok",
            "local_files_only": True,
        }

    def test_from_pretrained_hf_uri_and_filename_conflict(self, fake_hf_hub):
        CLIPNET_TF.from_pretrained("hf://adamyhe/clipnet/fold_7.h5")
        assert fake_hf_hub[-1]["filename"] == "fold_7.h5"

        with pytest.raises(ValueError, match="Conflicting filenames"):
            CLIPNET_TF.from_pretrained(
                "hf://adamyhe/clipnet/fold_7.h5", filename="fold_8.h5"
            )

    def test_from_pretrained_counts_head_only(self, fake_hf_hub):
        model = CLIPNET_TF.from_pretrained("adamyhe/clipnet_counts", counts_head_only=True)
        model.eval()
        with torch.no_grad():
            counts = model(torch.zeros(1, 4, 1000))
        assert counts.shape == (1, 1)

    def test_from_pretrained_local_dir_and_file(self, fake_hf_hub, tmp_path):
        d = tmp_path / "local_models"
        d.mkdir()
        f2 = d / "fold_2.h5"
        _write_dummy_clipnet_h5(f2)

        m_dir = CLIPNET_TF.from_pretrained(str(d), fold=2)
        m_file = CLIPNET_TF.from_pretrained(str(f2))
        assert isinstance(m_dir, CLIPNET_TF)
        assert isinstance(m_file, CLIPNET_TF)
        assert fake_hf_hub == []

    def test_from_pretrained_ensemble(self, fake_hf_hub, tmp_path):
        models = CLIPNET_TF.from_pretrained_ensemble()
        assert len(models) == 9
        assert all(isinstance(m, CLIPNET_TF) for m in models)
        assert [c["filename"] for c in fake_hf_hub] == [
            f"fold_{i}.h5" for i in range(1, 10)
        ]

        fake_hf_hub.clear()
        subset = CLIPNET_TF.from_pretrained_ensemble(folds=[2, 4])
        assert len(subset) == 2
        assert [c["filename"] for c in fake_hf_hub] == ["fold_2.h5", "fold_4.h5"]

        # Rejects single-file HF URI or local file
        with pytest.raises(ValueError):
            CLIPNET_TF.from_pretrained_ensemble("hf://adamyhe/clipnet/fold_1.h5")

        local_file = tmp_path / "fold_1.h5"
        _write_dummy_clipnet_h5(local_file)
        with pytest.raises(ValueError):
            CLIPNET_TF.from_pretrained_ensemble(str(local_file))

        # Accepts local directory
        fake_hf_hub.clear()
        local_models = CLIPNET_TF.from_pretrained_ensemble(str(tmp_path), folds=[1])
        assert len(local_models) == 1
        assert fake_hf_hub == []

    def test_from_tf_accepts_hf_file_uri(self, fake_hf_hub):
        model = CLIPNET_TF.from_tf("hf://adamyhe/clipnet/fold_3.h5")
        assert isinstance(model, CLIPNET_TF)
        assert fake_hf_hub[-1]["filename"] == "fold_3.h5"

        with pytest.raises(ValueError, match="file path"):
            CLIPNET_TF.from_tf("hf://adamyhe/clipnet")

    def test_missing_huggingface_hub_gives_clear_error(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
        real_import = builtins.__import__

        def block_hf(name, *args, **kwargs):
            if name == "huggingface_hub":
                raise ImportError("No module named 'huggingface_hub'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_hf)
        with pytest.raises(ImportError, match="personalbpnet\\[tf\\]"):
            CLIPNET_TF.from_pretrained()
