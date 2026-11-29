import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("modal")
hub = pytest.importorskip("huggingface_hub")

from training.scripts import modal_eval


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_eval, "VOL_PATH", str(tmp_path))
    directory = tmp_path / "train" / "clean1" / "checkpoints" / "003000" / "pretrained_model"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"weights")
    (directory / "train_config.json").write_text(json.dumps({
        "dataset": {"repo_id": "org/data", "revision": "dataset-commit"},
    }))
    (directory.parent.parent / "last").symlink_to(directory.parent)
    return directory


def test_upload_tags_returned_commit_and_records_eval(tmp_path, monkeypatch, checkpoint):
    sha = "a" * 40
    repo_id = "org/smolvla"
    git = {"sha": "b" * 40, "dirty": True}
    monkeypatch.setenv("RC_POLICY_GIT", json.dumps(git))
    evaluated = {"eval_id": "round-1", "source": modal_eval._checkpoint_source("clean1", "last"),
                 "model": None, "settings": {"seeds": "0-3"}, "result": {"returncode": 0}}
    eval_dir = tmp_path / "evals" / "round-1"
    eval_dir.mkdir(parents=True)
    (eval_dir / "run.json").write_text(json.dumps(evaluated))
    backbone = tmp_path / ("c" * 40)
    backbone.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(modal_eval, "tempfile", SimpleNamespace(mkdtemp=lambda **_: str(stage)))
    monkeypatch.setattr(hub, "snapshot_download", Mock(return_value=str(backbone)))
    monkeypatch.setattr(modal_eval.subprocess, "run", Mock(return_value=SimpleNamespace(stdout="ALL PASS", stderr="")))
    monkeypatch.setattr(modal_eval, "volume", Mock())
    api = Mock()
    api.upload_folder.return_value.oid = sha
    monkeypatch.setattr(hub, "HfApi", lambda: api)

    modal_eval.upload.local("clean1", repo_id, eval_name="round-1")

    provenance = json.loads((stage / "provenance.json").read_text())
    tag = provenance["tag"]
    assert tag.startswith("clean1-") and tag.endswith("Z-step3000")
    assert provenance["policy_git"] == git
    assert provenance["dataset"] == {"repo_id": "org/data", "revision": "dataset-commit", "root": None}
    assert provenance["source_volume_path"] == str(checkpoint)
    assert json.loads(api.upload_folder.call_args.kwargs["commit_description"]) == provenance
    api.create_tag.assert_called_once_with(repo_id=repo_id, revision=sha, tag=tag, repo_type="model")
    record = json.loads((eval_dir / f"publication-{sha}.json").read_text())
    assert record["model"] == f"{repo_id}@{sha}"
    assert record["tag"] == tag
    assert record["eval"] == evaluated

    (checkpoint / "model.safetensors").write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="did not use this volume checkpoint"):
        modal_eval.upload.local("clean1", repo_id, eval_name="round-1")
    api.upload_folder.assert_called_once()


def test_evaluating_pinned_model_does_not_upload(tmp_path, monkeypatch):
    sha = "a" * 40
    pinned_model = f"org/smolvla@{sha}"
    monkeypatch.setattr(modal_eval, "VOL_PATH", str(tmp_path))
    monkeypatch.setattr(modal_eval, "volume", Mock())
    snapshot = tmp_path / sha
    snapshot.mkdir()
    download = Mock(return_value=str(snapshot))
    monkeypatch.setattr(hub, "snapshot_download", download)
    api = Mock()
    monkeypatch.setattr(hub, "HfApi", api)
    monkeypatch.setattr(modal_eval, "_wait_http", Mock())
    monkeypatch.setattr(modal_eval, "_videos", Mock(return_value=[]))
    monkeypatch.setattr(modal_eval.subprocess, "Popen", Mock())
    monkeypatch.setattr(modal_eval.subprocess, "run",
                        Mock(return_value=SimpleNamespace(stdout="score", stderr="", returncode=0)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"entry_point": "policy"}')
    paths = {"/submission/manifest.json": manifest, "/tmp/run_practice.py": tmp_path / "run_practice.py"}
    monkeypatch.setattr(modal_eval, "Path", lambda *args: paths.get(args[0], Path(*args)))

    evaluate = modal_eval.evaluate.local
    with pytest.raises(ValueError, match="full HF commit SHA"):
        evaluate(model="org/smolvla@main")
    for name in ("round-1", "round-2"):
        evaluate(model=pinned_model, name=name, seeds="1")
        out = tmp_path / "evals" / name
        record = json.loads((out / "run.json").read_text())
        assert record["eval_id"] == name
        assert record["model"] == pinned_model
        assert record["settings"]["seeds"] == "1"
        assert record["result"] == {"returncode": 0, "runner_output": "runner.txt"}
        assert "score" in (out / "runner.txt").read_text()
    assert download.call_count == 2
    download.assert_called_with("org/smolvla", revision=sha)
    api.assert_not_called()
