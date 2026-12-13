from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from lmserver import reference


def test_model_download_and_runtime_share_the_exact_pin(monkeypatch, tmp_path):
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    assert reference.model_snapshot(download=True) == tmp_path
    assert reference.model_snapshot() == tmp_path
    first, second = calls
    assert first["revision"] == second["revision"] == reference.MODEL_REVISION
    assert first["repo_id"] == second["repo_id"] == reference.MODEL_REPO
    assert first["local_files_only"] is False and second["local_files_only"] is True
    assert first["token"] is second["token"] is False


def test_build_keeps_the_research_tree_unchanged_and_reuses_finished_map(monkeypatch, tmp_path):
    calls = []
    target = tmp_path / "cache" / "map"
    model = tmp_path / "snapshot"

    def run(argv, *, cwd, env, check):
        calls.append(argv[1])
        assert check and env["HF_HUB_OFFLINE"] == "1"
        assert Path(cwd).is_relative_to(tmp_path)
        if argv[1] == "collect_states.py":
            assert argv[2:] == ["v1", "--model", str(model)]
            assert (cwd / "data" / "corpus_v1.jsonl").read_bytes() == (
                reference.ROOT / "basemap" / "data" / "corpus_v1.jsonl"
            ).read_bytes()
        elif argv[1] == "build_map.py":
            assert argv[2:] == ["v1", "--block", "block2"]
            bundle = cwd / "bundle_v1"
            bundle.mkdir()
            (bundle / "block2.npz").write_bytes(b"projection")
            (bundle / "block2.json").write_text("{}")
        else:
            assert argv[1:] == ["build_norms.py", "v1"]
            (cwd / "norms_v1.json").write_text("{}")

    monkeypatch.setattr(reference.subprocess, "run", run)
    reference.build_reference_map(model, target)
    reference.build_reference_map(model, target)
    assert calls == ["collect_states.py", "build_map.py", "build_norms.py"]
    assert reference.map_ready(target)
    assert list(target.parent.iterdir()) == [target]


def test_failed_build_does_not_install_partial_map(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise reference.subprocess.CalledProcessError(1, "collect_states.py")

    monkeypatch.setattr(reference.subprocess, "run", fail)
    target = tmp_path / "cache" / "map"
    with pytest.raises(reference.subprocess.CalledProcessError):
        reference.build_reference_map(tmp_path / "snapshot", target)
    assert not target.exists()
    assert not list(target.parent.iterdir())
