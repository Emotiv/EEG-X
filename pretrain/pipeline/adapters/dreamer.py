"""Native DREAMER arousal ratings with the selected greater-than-three rule."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from pretrain.channel_identity import sha256_file


class Dreamer:
    task, window_samples = "dreamer_arousal", 256

    def __init__(self, raw_path):
        self.path = Path(raw_path)
        self.raw = loadmat(self.path, simplify_cells=True)["DREAMER"]
        self.channels = [str(name) for name in self.raw["EEG_Electrodes"]]
        self.label_evidence = {
            "status": "verified",
            "kind": "native_ratings_and_selected_study_rule",
            "field": "ScoreArousal",
            "rule": "greater_than",
            "threshold": 3,
            "classes": {"0": "low_arousal", "1": "high_arousal"},
            "source": "https://zenodo.org/records/546113",
            "scope": "threshold selected by user; not an asserted manuscript threshold",
        }
        self.source = {
            "path": str(self.path.resolve()),
            "sha256": sha256_file(self.path),
            "version": str(self.raw.get("Version", "source_mat")),
            "native_units": "microvolts",
        }

    def recordings(self):
        threshold = self.label_evidence["threshold"]
        for subject, participant in enumerate(self.raw["Data"], 1):
            for video, (signal, rating) in enumerate(
                zip(participant["EEG"]["stimuli"], participant["ScoreArousal"], strict=True), 1
            ):
                if not np.isfinite(rating) or int(rating) != rating or not 1 <= int(rating) <= 5:
                    raise ValueError("Invalid native DREAMER arousal rating")
                yield {
                    "volts": np.asarray(signal).T * 1e-6,
                    "sample_rate": float(self.raw["EEG_SamplingRate"]),
                    "subject": str(subject),
                    "recording": f"subject-{subject}/video-{video}",
                    "source": self.source,
                    "label": int(rating > threshold),
                }
