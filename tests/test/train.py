"""Exercise the YAML command through real CPU training and checkpoint resume."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from eegx.runner import read_config
from tests.test.pipeline.data import prepared_fixture


ROOT = Path(__file__).resolve().parents[2]


def test_all_paper_configs_use_the_selected_gpu_recipe():
    from eegx.compute import compute_policy

    paths = sorted((ROOT / "configs").glob("*.yaml"))
    stages = {"pretrain": 0, "finetune": 0, "linear_probe": 0}
    for path in paths:
        settings = read_config(path)
        assert settings["purpose"] == "paper"
        assert settings["device"] == "cuda:0"
        assert Path(settings["budget"]).name == "gpu0"
        stages[settings["stage"]] += 1
        assert settings["normalization_backend"] == "triton"
        assert compute_policy(settings)["fill_uninitialized_memory"] is False
        assert settings.get("deterministic", True) is True
        if settings["stage"] == "pretrain":
            assert settings["dictionary_backend"] == "triton"
            assert (settings["microbatch"], settings["logical_batch"]) == (256, 256)
        else:
            assert (settings["microbatch"], settings["logical_batch"]) == (64, 64)
    assert stages == {"pretrain": 9, "finetune": 12, "linear_probe": 4}


def invoke(config, cwd):
    return subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "train", "--config", str(config)],
        cwd=cwd,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("normalization_backend", [None, "triton"])
def test_yaml_command_resumes_a_model_from_an_older_source(tmp_path, normalization_backend):
    prepared_fixture(tmp_path / "data")
    path = tmp_path / "train.yaml"
    settings = {
        "dataset": "data.h5",
        "purpose": "engineering",
        "output": "first",
        "device": "cpu",
        "seed": 242,
        "epochs": 1,
        "warmup_epochs": 0,
        "precision": "fp32",
        "logical_batch": 256,
        "microbatch": 7,
        "workers": 0,
        "probe_interval": 0,
        "objective": None,
        "optimizer": {"lr": 0.0004, "eps": 1e-8, "weight_decay": 0.0},
        "scheduler": {"minimum_lr": 0.0002},
        "gradient_clip_norm": 2.0,
    }
    if normalization_backend is not None:
        settings["normalization_backend"] = normalization_backend
    path.write_text(yaml.safe_dump(settings))
    completed = invoke(path, ROOT)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    output = tmp_path / "first"
    assert (output / "training" / "best.pth").is_file()
    assert (output / "training" / "last.pth").is_file()
    assert not (output / "plan.json").exists()
    split = json.loads((output / "split.json").read_text())
    assert split["split_seed"] == 242
    receipt = json.loads((output / "training" / "run.json").read_text())
    assert receipt["resolved"]["optimizer"]["defaults"]["lr"] == 0.0004
    assert receipt["resolved"]["scheduler"]["minimum_lr"] == 0.0002
    assert receipt["resolved"]["gradient_clip_norm"] == 2.0
    payload = torch.load(output / "training" / "last.pth", weights_only=True)
    assert payload["contract"]["config"]["logical_batch"] == 28
    assert payload["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.0002)
    assert payload["contract"]["config"]["size"] == "d8w64"
    if normalization_backend is not None:
        assert payload["contract"]["config"]["normalization_backend"] == normalization_backend
        assert payload["model"]["_extra_state"]["normalization_backend"] == normalization_backend

    for filename in ("last.pth", "best.pth"):
        checkpoint = output / "training" / filename
        saved = torch.load(checkpoint, weights_only=True)
        saved["contract"].update(source="older-source", torch="older-torch")
        torch.save(saved, checkpoint)

    # Launch from another directory to ensure YAML-relative paths stay stable.
    resumed = yaml.safe_load((output / "config.yaml").read_text())
    resumed.update(output=str(tmp_path / "resumed"), resume=str(output / "training" / "last.pth"))
    path.write_text(yaml.safe_dump(resumed))
    command = [sys.executable, str(ROOT / "main.py"), "train", "--config", str(path)]
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
        },
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    right = torch.load(tmp_path / "resumed" / "training" / "last.pth", weights_only=True)
    assert payload["state"] == right["state"]
    for name, value in payload["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, right["model"][name], rtol=0, atol=0)
    assert (
        json.loads((tmp_path / "resumed" / "training" / "result.json").read_text())["status"]
        == "complete"
    )


def test_main_script_logs_real_offline_wandb_metrics_and_evaluates(tmp_path):
    prepared_fixture(tmp_path / "data")
    config = tmp_path / "train.yaml"
    settings = {
        "dataset": "data.h5",
        "purpose": "engineering",
        "output": "pretrain",
        "device": "cpu",
        "precision": "fp32",
        "epochs": 1,
        "warmup_epochs": 0,
        "workers": 0,
        "depth": 2,
        "width": 32,
        "objective": None,
        "probe_interval": 0,
        "wandb": {"enabled": True, "project": "eegx-test", "mode": "offline"},
    }
    config.write_text(yaml.safe_dump(settings))
    command = [sys.executable, "main.py", "train", "--config", str(config)]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (tmp_path / "pretrain" / "wandb.json").is_file()
    assert list((tmp_path / "pretrain" / "wandb").glob("offline-run-*/run-*.wandb"))
    settings.update(
        stage="linear_probe", checkpoint="pretrain/training/best.pth", output="evaluation"
    )
    config.write_text(yaml.safe_dump(settings))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads((tmp_path / "evaluation" / "training" / "result.json").read_text())
    assert result["selection"]["status"] == "locked_before_test"
    assert {
        "acc",
        "balanced_accuracy",
        "auroc",
        "auprc",
        "f1_score_micro",
        "f1_score_macro",
    } <= result["test"].keys()
    settings.update(seed=242, output="wrong-seed")
    config.write_text(yaml.safe_dump(settings))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    assert completed.returncode != 0
    assert "must match the configured seed and model" in completed.stderr
    assert not (tmp_path / "wrong-seed").exists()


def test_yaml_command_accepts_data_without_upstream_rasr_evidence(tmp_path):
    from eegx.data.dataset import read_metadata

    dataset = prepared_fixture(tmp_path / "data")
    assert "non_rasr_evidence" not in read_metadata(dataset)
    config = tmp_path / "train.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset": "data.h5",
                "purpose": "engineering",
                "output": "run",
                "device": "cpu",
                "precision": "fp32",
                "epochs": 1,
                "warmup_epochs": 0,
                "depth": 1,
                "width": 16,
                "workers": 0,
                "objective": None,
                "probe_interval": 0,
                "optimizer": {"weight_decay": 0.0},
            }
        )
    )
    completed = invoke(config, ROOT)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (tmp_path / "run/training/best.pth").exists()
    saved = json.loads((tmp_path / "run/split.json").read_text())
    assert "non_rasr_evidence" not in saved
    assert not list(tmp_path.rglob("status.json"))


def test_one_main_command_runs_seed_list_locally_with_separate_wandb_runs(tmp_path):
    prepared_fixture(tmp_path / "data")
    config = tmp_path / "seeds.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset": "data.h5",
                "purpose": "engineering",
                "output": "seeds",
                "seeds": [241, 242],
                "device": "cpu",
                "precision": "fp32",
                "epochs": 1,
                "warmup_epochs": 0,
                "workers": 0,
                "depth": 2,
                "width": 32,
                "objective": None,
                "probe_interval": 0,
                "wandb": {"enabled": True, "mode": "offline", "project": "eegx-test"},
            }
        )
    )
    completed = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "train", "--config", str(config)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipts = []
    assignments = []
    for seed in (241, 242):
        output = tmp_path / "seeds" / f"seed-{seed}"
        payload = torch.load(output / "training" / "last.pth", weights_only=True)
        assert payload["contract"]["config"]["seed"] == seed
        receipts.append(json.loads((output / "wandb.json").read_text()))
        assignments.append(json.loads((output / "split.json").read_text())["subjects"])
    assert receipts[0]["id"] != receipts[1]["id"]
    assert receipts[0]["group"] == receipts[1]["group"]
    assert assignments[0] != assignments[1]
    assert completed.stdout.index("Running seed 241 locally") < completed.stdout.index(
        "Running seed 242 locally"
    )


@pytest.mark.parametrize(
    "content, message",
    [
        ("[]", "mapping"),
        ("dataset: data.h5\noutput: run\ndevice: cpu\nshared_gpu: true", "requires a CUDA"),
        ("dataset: data.h5\noutput: run\ndevice: cpu\nshared_gpu: yesplease", "must be boolean"),
        ("dataset: data.h5\noutput: run\ndevice: cpu\nconcurrent_gpu_runs: 0", "positive integer"),
        (
            "dataset: data.h5\noutput: run\ndevice: cpu\nconcurrent_gpu_runs: 4",
            "requires shared_gpu",
        ),
        ("dataset: data.h5\noutput: run\ndevice: cpu\npurpose: research", "purpose must"),
        ("dataset: data.h5\noutput: run\nepoches: 3", "Unknown training settings"),
        ("dataset: data.h5\noutput: run\ndevice: cuda:1", "shared budget"),
        ("dataset: data.h5\noutput: run\nseed: 241\nseeds: [241, 242]", "not both"),
        ("dataset: data.h5\noutput: run\nseeds: [241, 241]", "duplicates"),
        ("dataset: data.h5\noutput: run\nseeds: []", "nonempty list"),
    ],
)
def test_invalid_yaml_fails_before_training(tmp_path, content, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_config(path)
