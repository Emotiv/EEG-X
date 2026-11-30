"""Train one EEG-X configuration directly from YAML."""

from contextlib import nullcontext
from pathlib import Path
import re
import subprocess
import sys

import yaml


RUN_KEYS = {
    "dataset",
    "output",
    "device",
    "budget",
    "resume",
    "wandb",
    "stage",
    "checkpoint",
    "source_dataset",
    "seeds",
    "purpose",
    "shared_gpu",
    "concurrent_gpu_runs",
}
TRAINING_KEYS = {
    "model",
    "size",
    "depth",
    "width",
    "heads",
    "dropout",
    "seed",
    "split_seed",
    "epochs",
    "warmup_epochs",
    "precision",
    "logical_batch",
    "microbatch",
    "workers",
    "probe_interval",
    "diagnostic_test_probes",
    "early_stopping",
    "objective",
    "compile",
    "dictionary_backend",
    "normalization_backend",
    "deterministic",
    "compute",
    "optimizer",
    "scheduler",
    "gradient_clip_norm",
    "pretraining_scope",
    "linear_probe",
}


def experiment_domain(settings):
    """Use one domain rule for training, source routing and memory admission."""
    return settings.get("wandb", {}).get("domain") or (
        "cross_domain" if settings.get("pretraining_scope") == "tuab_source" else "in_domain"
    )


def read_config(path):
    """Resolve paths beside the YAML file and reject misspelled settings."""
    path = Path(path).resolve()
    settings = yaml.safe_load(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError("Training YAML must contain a mapping")
    unknown = settings.keys() - RUN_KEYS - TRAINING_KEYS
    if unknown:
        raise ValueError(f"Unknown training settings: {', '.join(sorted(map(str, unknown)))}")
    if "seeds" in settings:
        seeds = settings["seeds"]
        if "seed" in settings:
            raise ValueError("Use seed for one run or seeds for a list, not both")
        if (
            not isinstance(seeds, list)
            or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
        ):
            raise ValueError("seeds must be a nonempty list of nonnegative integers")
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must not contain duplicates")
        resume = settings.get("resume")
        if len(seeds) > 1 and resume and "{seed}" not in str(resume):
            raise ValueError("Multiple seeds require {seed} in the resume path")
    for name in ("dataset", "output"):
        if not isinstance(settings.get(name), str) or not settings[name].strip():
            raise ValueError(f"Training YAML requires {name}")
    for name in ("dataset", "output", "budget", "resume", "checkpoint", "source_dataset"):
        value = settings.get(name)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a path or null")
            settings[name] = str((path.parent / value).resolve())
    device = settings.setdefault("device", "cuda:1")
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:[0-9]+", device):
        raise ValueError("device must be cpu or cuda:<physical GPU index>")
    if device != "cpu" and not settings.get("budget"):
        raise ValueError("CUDA training requires the existing shared budget path")
    stage = settings.setdefault("stage", "pretrain")
    if stage not in {"pretrain", "finetune", "linear_probe"}:
        raise ValueError("stage must be pretrain, finetune or linear_probe")
    if stage != "pretrain" and not settings.get("checkpoint"):
        raise ValueError("finetune and linear_probe require a pretraining checkpoint")
    if stage == "pretrain" and settings.get("checkpoint"):
        raise ValueError("Pretraining starts from scratch; use resume for an interrupted run")
    if stage == "linear_probe" and settings.get("resume"):
        raise ValueError("Linear probing starts a fresh classifier fit")
    if settings.setdefault("purpose", "paper") not in {"paper", "engineering"}:
        raise ValueError("purpose must be paper or engineering")
    if type(settings.setdefault("shared_gpu", False)) is not bool:
        raise ValueError("shared_gpu must be boolean")
    if settings["shared_gpu"] and device == "cpu":
        raise ValueError("shared_gpu requires a CUDA device")
    concurrency = settings.setdefault("concurrent_gpu_runs", 1)
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrent_gpu_runs must be a positive integer")
    if concurrency > 1 and not settings["shared_gpu"]:
        raise ValueError("concurrent_gpu_runs greater than one requires shared_gpu")
    scope = settings.get("pretraining_scope", "subject_holdout")
    if scope not in {"subject_holdout", "tuab_source"}:
        raise ValueError("pretraining_scope must be subject_holdout or tuab_source")
    if scope == "tuab_source":
        if stage != "pretrain" or "seeds" in settings:
            raise ValueError("Shared TUAB pretraining uses stage pretrain and one scalar seed")
        settings.setdefault("wandb", {}).setdefault("domain", "cross_domain")
    from pretrain.tracking import validate_settings

    validate_settings(settings.get("wandb", {}))
    if settings.get("source_dataset") and (
        stage == "pretrain" or experiment_domain(settings) != "cross_domain"
    ):
        raise ValueError("source_dataset applies only to cross-domain downstream evaluation")
    return settings


def resolve_run_config(settings, metadata):
    """Resolve the same stage recipe for training, profiling and queue validation."""
    from pretrain.pipeline.training import resolve_training_config

    stage = settings["stage"]
    defaults = (
        {
            "epochs": 20,
            "warmup_epochs": 5,
            "logical_batch": 64,
            "gradient_clip_norm": 1.0,
            "early_stopping": {"patience": 5, "min_delta": 0.0},
        }
        if stage != "pretrain"
        else {}
    )
    supplied = {key: value for key, value in settings.items() if key not in RUN_KEYS}
    if stage != "pretrain":
        supplied["optimizer"] = {
            "lr": 1e-3,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
            **supplied.get("optimizer", {}),
        }
        supplied["scheduler"] = {"minimum_lr": 1e-6, **supplied.get("scheduler", {})}
    resolved = resolve_training_config(
        {
            **defaults,
            **supplied,
            "input_samples": metadata["window_samples"],
            "purpose": f"{settings['purpose']}_{stage}",
            "domain": experiment_domain(settings),
        }
    )
    if settings.get("source_dataset"):
        from pretrain.pipeline.dataset import DatasetReference, read_metadata
        from pretrain.pipeline.checkpoint import dataset_identity
        from pretrain.pipeline.splits import validate_run_dataset

        source = read_metadata(DatasetReference(settings["source_dataset"], 241, "tuab_source"))
        validate_run_dataset(
            {"purpose": f"{settings['purpose']}_pretrain", "pretraining_scope": "tuab_source",
             "seed": 241, "split_seed": 241}, source,
        )
        resolved["pretraining_source_identity"] = dataset_identity(source)
    return resolved


def run_config(path):
    """Prepare one seed split, then call the existing training loop in this process."""
    settings = read_config(path)
    if "seeds" in settings:
        return run_seeds(settings)
    device = settings["device"]
    gpu = None
    if device != "cpu":
        from pretrain.gpu import TrainingGpu

        gpu = TrainingGpu.select(
            device, shared=settings["shared_gpu"], concurrent_runs=settings["concurrent_gpu_runs"]
        )
        device = "cuda:0"

    from pretrain.pipeline.budget import NoGpuBudget
    from pretrain.pipeline.dataset import DatasetReference, Windows, open_dataset
    from pretrain.pipeline.splits import select_split, validate_prepared_input, validate_run_dataset
    from pretrain.tracking import track

    split_seed = settings.get("split_seed", settings.get("seed", 241))
    reference = DatasetReference(
        settings["dataset"], split_seed, settings.get("pretraining_scope", "subject_holdout")
    )
    dataset = open_dataset(reference)
    train = Windows(dataset, "train", verify_signals=False)
    validate_prepared_input(train.metadata)
    stage = settings["stage"]
    config = resolve_run_config(settings, train.metadata)
    if gpu is not None:
        config["gpu_policy"] = gpu.policy()
    elif config["precision"] != "fp32":
        raise ValueError("CPU training requires precision: fp32")
    root = Path(settings["output"])
    if root.exists():
        raise FileExistsError(f"Output already exists; choose a fresh output directory: {root}")
    resume = settings.get("resume")
    checkpoint = settings.get("checkpoint")
    if resume and not Path(resume).is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume}")
    if checkpoint:
        from pretrain.pipeline.downstream import pretraining_metadata

        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Pretraining checkpoint does not exist: {checkpoint}")
        config.update(pretraining_metadata(checkpoint, config, train.metadata, stage=stage))
    validate_run_dataset(config, train.metadata)
    budget = gpu.open_budget(settings["budget"]) if gpu is not None else NoGpuBudget()

    root.mkdir(parents=True, exist_ok=False)
    select_split(dataset, root)
    config["logical_batch"] = min(config["logical_batch"], len(train))
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                **settings,
                **{key: value for key, value in config.items() if key in TRAINING_KEYS},
            },
            sort_keys=False,
        )
    )
    signals = budget.stop_on_signals() if gpu is not None else nullcontext()
    lease = budget.lease() if gpu is not None else nullcontext()
    with (
        signals,
        lease,
        track(
            settings.get("wandb", {}),
            config,
            train.metadata,
            root,
            stage=stage,
            resume=resume,
        ) as tracker,
    ):
        monitoring = gpu.monitor(root, tracker) if gpu is not None else nullcontext()
        with monitoring:
            kwargs = {"device": device, "budget": budget, "tracker": tracker}
            output = root / "training"
            if stage == "pretrain":
                from pretrain.pipeline import training

                return training.run(config, dataset, output, resume=resume, **kwargs)
            if stage == "finetune":
                from pretrain.pipeline import finetuning

                return finetuning.run(config, dataset, checkpoint, output, resume=resume, **kwargs)
            from pretrain.pipeline import linear_probe

            return linear_probe.run(config, dataset, checkpoint, output, **kwargs)


def run_seeds(settings):
    """Run the configured seeds sequentially in fresh local processes."""
    root = Path(settings["output"])
    root.mkdir(parents=True, exist_ok=False)
    entrypoint = Path(__file__).resolve().parents[1] / "Main.py"
    outputs = {}
    for seed in settings["seeds"]:
        selected = {**settings, "seed": seed, "output": str(root / f"seed-{seed}")}
        del selected["seeds"]
        for name in ("checkpoint", "resume"):
            if selected.get(name):
                selected[name] = selected[name].replace("{seed}", str(seed))
        config = root / f"seed-{seed}.yaml"
        config.write_text(yaml.safe_dump(selected, sort_keys=False))
        print(f"Running seed {seed} locally", flush=True)
        subprocess.run([sys.executable, str(entrypoint), "--config", str(config)], check=True)
        outputs[seed] = selected["output"]
    return outputs
