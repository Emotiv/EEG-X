"""Checkpoint-owned encoders and audited supervised optimizer groups."""

import copy
import json
from pathlib import Path
import re

import numpy as np
import torch

from pretrain.metadata import atomic_json, fingerprint
from pretrain.pipeline.checkpoint import dataset_identity, set_seed, stream_seed
from pretrain.pipeline.metrics import classification
from pretrain.models.factory import Classifier, attention_backends, create_model, resolve_model_config


def validate_pretraining_model(payload, config):
    """A selected encoder must use the requested model and training seed."""
    expected = resolve_model_config(config)
    pretrained = payload["config"]
    keys = ("model", "depth", "width", "heads")
    if config.get("domain", "in_domain") == "in_domain":
        keys += ("seed",)
    if any(pretrained.get(key) != expected.get(key) for key in keys):
        raise ValueError("The pretraining checkpoint must match the configured seed and model")


def validate_pretraining_source(payload, config, manifest, *, mode):
    """Enforce in-domain pairing and the agreed TUAB transfer source."""
    validate_pretraining_model(payload, config)
    source = payload["contract"].get("dataset_identity")
    if not isinstance(source, dict) or any(
        not isinstance(source.get(key), str) or not source[key]
        for key in ("task", "release_sha256", "split_sha256")
    ):
        raise ValueError(
            "The pretraining checkpoint lacks source dataset provenance; train a fresh model"
        )
    target = dataset_identity(manifest)
    if mode not in {"linear_probe", "finetune"}:
        raise ValueError("Downstream mode must be linear_probe or finetune")
    if (
        config.get("purpose", "").startswith("paper_")
        and payload["contract"]["config"].get("purpose") != "paper_pretrain"
    ):
        raise ValueError("Paper evaluation requires a checkpoint from verified paper pretraining")
    transfer = config.get("domain", "in_domain") == "cross_domain"
    if transfer:
        if source["task"] != "tuab" or source.get("scope") != "tuab_source":
            raise ValueError("Cross-domain evaluation requires the shared TUAB source checkpoint")
        expected_source = config.get("pretraining_source_identity")
        if config.get("purpose", "").startswith("paper_") and expected_source is None:
            raise ValueError("Paper cross-domain evaluation requires source_dataset to pin its source")
        if expected_source is not None and source != expected_source:
            raise ValueError("Cross-domain source release or saved split differs from source_dataset")
        return
    if source != target or payload["contract"]["dataset"] != manifest["fingerprint"]:
        raise ValueError(
            "In-domain evaluation requires the same dataset and subject split as pretraining"
        )


def pretraining_metadata(checkpoint, config, manifest, *, stage):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_pretraining_source(payload, config, manifest, mode=stage)
    recipe = copy.deepcopy(payload["config"])
    for key in ("seed", "split_seed", "gpu_policy"):
        recipe.pop(key, None)
    if recipe.get("objective"):
        recipe["objective"].pop("seed", None)
    metadata = {
        "pretraining_recipe_id": fingerprint(recipe)[:12],
        "source_task": payload["contract"]["dataset_identity"]["task"],
    }
    receipt = Path(checkpoint).parent.parent / "wandb.json"
    if receipt.exists():
        metadata["source_run_id"] = json.loads(receipt.read_text())["id"]
    return metadata


def load_encoder(checkpoint, *, normalization_backend=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = create_model(payload["config"])
    model.load_state_dict(payload["model"], strict=True)
    if normalization_backend is not None:
        model.encoder.set_normalization_backend(normalization_backend)
    return model.encoder, payload


def classifier(checkpoint, classes, seed, *, normalization_backend=None):
    encoder, payload = load_encoder(checkpoint, normalization_backend=normalization_backend)
    set_seed(stream_seed(seed, "supervised_head"))
    return Classifier(encoder, classes), payload


def record_test_result(output, model, selection, predictions, *, tracker=None, history=None):
    labels, probabilities, window_ids = predictions
    scores = classification(labels, probabilities)
    if tracker:
        tracker.final_test(scores)
        tracker.confusion(labels, probabilities)
    atomic_json(output / "attention.json", attention_backends(model))
    np.savez_compressed(
        output / "test_predictions.npz",
        labels=labels,
        probabilities=probabilities,
        window_ids=np.asarray(window_ids),
    )
    result = {"status": "complete", "selection": selection, "test": scores}
    if history is not None:
        result["history"] = history
    atomic_json(output / "result.json", result)
    return scores


def optimizer_groups(model):
    """Every parameter is assigned once; unknown names are an audit failure."""
    depth = len(model.encoder.contex_encoder.TRMs)
    maximum = depth + 2
    grouped = {}
    names = {}
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError("A supervised parameter appears in multiple groups")
        seen.add(id(parameter))
        if name.startswith("head."):
            layer = maximum
        elif name.startswith(("encoder.raw_projection.", "encoder.spectral_projection.")):
            layer = 0
        elif match := re.match(r"encoder\.contex_encoder\.TRMs\.(\d+)\.", name):
            layer = int(match[1]) + 1
        elif name.startswith("encoder.norm."):
            layer = depth + 1
        else:
            raise ValueError(f"Unmapped supervised parameter: {name}")
        decay = 0.01 if parameter.ndim > 1 else 0.0
        key = (layer, decay)
        grouped.setdefault(key, []).append(parameter)
        names.setdefault(key, []).append(name)
    groups, audit = [], []
    for (layer, decay), parameters in sorted(grouped.items()):
        scale = 0.75 ** (maximum - layer)
        groups.append(
            {"params": parameters, "weight_decay": decay, "lr": 1e-3 * scale, "lr_scale": scale}
        )
        audit.append(
            {
                "layer": layer,
                "weight_decay": decay,
                "lr_scale": scale,
                "names": names[(layer, decay)],
                "elements": sum(p.numel() for p in parameters),
            }
        )
    if len(seen) != sum(1 for p in model.parameters() if p.requires_grad):
        raise ValueError("Incomplete supervised optimizer routing")
    return groups, audit
