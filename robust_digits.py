"""Reusable inference component for 8x8 handwritten digits.

The model is trained once (see run_experiment.py) and saved to disk.
DigitReader only LOADS it and predicts, so nothing is retrained per prediction.

    reader = DigitReader.load("models/proposed.joblib")
    reader.predict(image_8x8)  ->  {"digit": 3, "confidence": 0.97, "decision": "ACCEPT"}

Rules:
  * input must be an 8 x 8 array of numbers in [0, 1] (pixels already divided by 16)
  * confidence = highest class probability from the model
  * decision = ACCEPT if confidence >= threshold, otherwise REVIEW (a human checks it)
  * invalid input raises ValueError with a clear message (never a silent guess)
"""
import json
import sys

import joblib
import numpy as np


def validate_image(image):
    """Return a float array of shape (8, 8), or raise ValueError."""
    try:
        arr = np.asarray(image, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("input must be numeric (an 8x8 array of numbers)")
    if arr.shape != (8, 8):
        raise ValueError(f"input must have shape (8, 8), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input contains NaN or infinite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            "pixel values must be normalized to [0, 1] "
            f"(got min={arr.min():.3f}, max={arr.max():.3f})"
        )
    return arr


class DigitReader:
    def __init__(self, model, threshold):
        self.model = model
        self.threshold = float(threshold)

    @classmethod
    def load(cls, path):
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["threshold"])

    def save(self, path):
        joblib.dump({"model": self.model, "threshold": self.threshold}, path)

    def predict(self, image):
        arr = validate_image(image)
        probs = self.model.predict_proba(arr.reshape(1, -1))[0]
        best = int(np.argmax(probs))
        confidence = float(probs[best])
        return {
            "digit": int(self.model.classes_[best]),
            "confidence": round(confidence, 4),
            "decision": "ACCEPT" if confidence >= self.threshold else "REVIEW",
        }


def main(argv):
    """CLI: python robust_digits.py models/proposed.joblib '[[...8 rows of 8 numbers...]]'"""
    if len(argv) != 3:
        print(main.__doc__)
        return 2
    try:
        image = json.loads(argv[2])
        print(json.dumps(DigitReader.load(argv[1]).predict(image)))
    except (ValueError, json.JSONDecodeError) as err:
        print(f"INVALID INPUT: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
