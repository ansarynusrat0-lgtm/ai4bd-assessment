"""Demo of the reusable inference component (no retraining; loads models/proposed.joblib).

Run:  python demo.py        (output is also saved in results/demo_output.txt)
"""
import json
from pathlib import Path

import numpy as np

from data import add_noise, get_splits
from robust_digits import DigitReader, main as cli_main

reader = DigitReader.load("models/proposed.joblib")
X_va, y_va, id_va = get_splits()["val"]
X_va_noisy = add_noise(X_va)
out = [f"loaded models/proposed.joblib, review threshold = {reader.threshold}", ""]


def show(title, image, truth=None, case_id=None):
    res = reader.predict(image.reshape(8, 8))
    extra = f" | case ID {case_id}, true label {truth}" if truth is not None else ""
    out.append(f"{title}{extra}\n  -> {json.dumps(res)}")


# 1) normal prediction: a clean validation image
show("NORMAL (clean image)", X_va[0], int(y_va[0]), int(id_va[0]))

# 2) REVIEW case: first noisy validation image the component is unsure about
conf = reader.model.predict_proba(X_va_noisy).max(axis=1)
review_idx = int(np.where(conf < reader.threshold)[0][0])
show("UNCERTAIN -> REVIEW (noisy image)", X_va_noisy[review_idx],
     int(y_va[review_idx]), int(id_va[review_idx]))

# 3) invalid inputs: each must fail with a clear message, never a silent guess
good = X_va[0].reshape(8, 8)
bad_inputs = {
    "flat vector of 64 numbers": good.reshape(-1),
    "wrong size 7x8": np.zeros((7, 8)),
    "contains NaN": np.where(np.arange(64).reshape(8, 8) == 0, np.nan, good),
    "not normalized (raw 0-16 pixels)": good * 16,
    "text instead of numbers": "not an image",
    "None": None,
}
out.append("")
for name, bad in bad_inputs.items():
    try:
        reader.predict(bad)
        out.append(f"INVALID ({name}) -> UNEXPECTEDLY ACCEPTED")
    except ValueError as err:
        out.append(f"INVALID ({name}) -> ValueError: {err}")

# 4) command-line use
out.append("")
out.append("CLI example: python robust_digits.py models/proposed.joblib '<8x8 json>'")
cli_main_args = ["robust_digits.py", "models/proposed.joblib", json.dumps(good.tolist())]
import contextlib, io
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    cli_main(cli_main_args)
out.append("  -> " + buf.getvalue().strip())
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    cli_main(["robust_digits.py", "models/proposed.joblib", "[[0.5]]"])
out.append("  (bad input via CLI) -> " + buf.getvalue().strip())

text = "\n".join(out)
print(text)
Path("results").mkdir(exist_ok=True)
Path("results/demo_output.txt").write_text(text + "\n")
