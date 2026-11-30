"""Native TUEV events with a binary map verified against archived labels."""

import re
from pathlib import Path

import mne
import numpy as np

from pretrain.channel_identity import sha256_file
from pretrain.pipeline.adapters.tuab import CHANNELS


NATIVE_MAP = {1: 1, 2: 1, 3: 1, 6: 0}


def native_identity(root, path):
    """Retain the source folder ID across native numeric and alphabetic releases."""
    relative = path.relative_to(root)
    parts = relative.parts
    if (
        len(parts) != 3
        or parts[0] not in {"train", "eval"}
        or re.fullmatch(r"(?:[a-z]{8}|[0-9]{3})", parts[1]) is None
    ):
        raise ValueError(f"Unknown native TUEV participant layout: {relative}")
    return {
        "subject": parts[1],
        "recording": str(relative),
        "official_split": "test" if parts[0] == "eval" else "train",
    }


def annotations(path):
    rows = [
        [float(value) for value in line.split(",")]
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
    values = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    if (
        not np.isfinite(values).all()
        or (values[:, 1] < 0).any()
        or (values[:, 2] < values[:, 1]).any()
        or not np.isin(values[:, 3], [1, 2, 3, 4, 5, 6]).all()
    ):
        raise ValueError("Invalid native TUEV annotation")
    return values


class Tuev:
    task, window_samples, channels = "tuev_binary", 256, CHANNELS

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.paths = sorted(self.root.rglob("*.edf"))
        if not self.paths:
            raise ValueError("TUEV contains no native EDF recordings")
        self.sources = [(path, native_identity(self.root, path)) for path in self.paths]
        self.label_evidence = {
            "status": "verified",
            "kind": "native_rec_annotations_and_selected_binary_map",
            "source": "https://isip.piconepress.com/projects/tuh_eeg/html/downloads.shtml",
            "native_map": {str(key): value for key, value in NATIVE_MAP.items()},
            "classes": {"0": "background", "1": "epileptiform"},
            "excluded_native_classes": [4, 5],
        }

    def recordings(self):
        for path, identity in self.sources:
            rows = annotations(path.with_suffix(".rec"))
            rows = rows[np.isin(rows[:, 3], list(NATIVE_MAP))]
            if not len(rows):
                continue
            events = [
                (int((row[1] if row[1] < 0.5 else row[1] - 0.5) * 128), NATIVE_MAP[int(row[3])])
                for row in rows
            ]
            with mne.io.read_raw_edf(path, preload=False, verbose=False) as raw:
                picks = ["EEG " + channel.upper() + "-REF" for channel in self.channels]
                yield {
                    "volts": raw.get_data(picks=picks),
                    "sample_rate": raw.info["sfreq"],
                    **identity,
                    "events": events,
                    "source": {
                        "path": str(path),
                        "sha256": sha256_file(path),
                        "annotation_sha256": sha256_file(path.with_suffix(".rec")),
                        "native_units": "volts",
                        "version": "native_TUEV_EDF_REC",
                    },
                }
