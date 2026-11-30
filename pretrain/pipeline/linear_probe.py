"""Linear probing with a fixed encoder and selection before test access."""

from pathlib import Path

import torch

from pretrain.channel_identity import sha256_file
from pretrain.pipeline.budget import NoGpuBudget
from pretrain.pipeline.checkpoint import contract, source_revision
from pretrain.pipeline.dataset import Windows, open_dataset
from pretrain.pipeline.downstream import load_encoder, record_test_result, validate_pretraining_source
from pretrain.pipeline.readout import encode_windows, fit_readout
from pretrain.pipeline.selection import selection_metadata
from pretrain.pipeline.splits import validate_run_dataset
from pretrain.metadata import atomic_json


def run(config, dataset, checkpoint, output, *, device="cpu", budget=None, tracker=None):
    budget = budget or NoGpuBudget()
    device = torch.device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    encoder, payload = load_encoder(
        checkpoint, normalization_backend=config.get("normalization_backend")
    )
    dataset = open_dataset(dataset)
    train, validation = Windows(dataset, "train"), Windows(dataset, "validation")
    validate_run_dataset(config, train.metadata)
    validate_pretraining_source(payload, config, train.metadata, mode="linear_probe")
    encoder.to(device)
    encoder.requires_grad_(False)
    provenance = contract(config, train.metadata, device=device)
    atomic_json(
        output / "run.json",
        {
            "contract": provenance,
            "source_revision": source_revision(),
            "resolved": {
                "classifier": "linear",
                "optimizer": "AdamW",
                "epochs": config.get("epochs", 20),
                "early_stopping": config.get("early_stopping", {"patience": 5, "min_delta": 0.0}),
                "scaler": "train_only_standard_scaler",
                "selection": selection_metadata("linear_probe"),
            },
        },
    )
    train_x, train_y, _ = encode_windows(encoder, train, config, device, budget)
    val_x, val_y, _ = encode_windows(encoder, validation, config, device, budget)
    stopping = config.get("early_stopping", {"patience": 5, "min_delta": 0.0})
    probe = fit_readout(
        train_x,
        train_y,
        val_x,
        val_y,
        config,
        output,
        budget,
        tracker=tracker,
        settings={
            "epochs": config.get("epochs", 20),
            **stopping,
            "lr": config.get("optimizer", {}).get("lr", 1e-3),
        },
    )
    if tracker:
        tracker.parameters(encoder, classifier_parameters=probe.parameter_count)
        tracker.summary(
            {
                "selected/epoch": probe.selected_epoch,
                "best_epoch": probe.selected_epoch,
                "completed_epochs": len(probe.history),
                **{f"selected/val/{key}": value for key, value in probe.validation.items()},
            }
        )
    validation_scores = probe.validation
    artifact = output / "best.pth"
    source_sha256 = sha256_file(checkpoint)
    probe.save(
        artifact,
        metadata={
            "config": config,
            "contract": provenance,
            "source_checkpoint_sha256": source_sha256,
        },
    )
    selection = {
        "checkpoint_sha256": source_sha256,
        "probe_sha256": sha256_file(artifact),
        "dataset": train.metadata["fingerprint"],
        "config": config,
        "validation": validation_scores,
        "pretraining_contract": payload["contract"],
        "contract": provenance,
        "status": "locked_before_test",
        "criterion": selection_metadata("linear_probe"),
    }
    atomic_json(output / "selection.json", selection)
    if tracker:
        tracker.checkpoint(
            artifact,
            metadata={"selected/epoch": probe.selected_epoch, "validation": validation_scores},
        )
    # No test view or features exist before the selected encoder and probe are saved.
    test = Windows(dataset, "test")
    x, y, window_ids = encode_windows(encoder, test, config, device, budget)
    if tracker:
        tracker.summary({f"val/{key}": value for key, value in validation_scores.items()})
    return record_test_result(
        output, encoder, selection, (y, probe.predict_proba(x), window_ids),
        tracker=tracker, history=probe.history,
    )
