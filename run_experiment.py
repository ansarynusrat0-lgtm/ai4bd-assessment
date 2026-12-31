"""AI4BD assessment: noise-augmented training vs baseline on sklearn Digits.

Run:  python run_experiment.py
Writes: results/results.json, results/results.md, results/cases.txt, models/*.joblib
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from data import SEED, SIGMA, add_noise, get_splits
from robust_digits import DigitReader

AUG_SEED = 7       # DIFFERENT seed, used only to create training-time noise
TARGET_ACC = 0.98  # accepted cases on noisy validation should be >= 98% correct
OUT = Path("results")
OUT.mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)


splits = get_splits()
X_tr, y_tr, id_tr = splits["train"]
X_va, y_va, id_va = splits["val"]
X_te, y_te, id_te = splits["test"]
print("split sizes (train/val/test):", len(y_tr), len(y_va), len(y_te))

X_va_noisy = add_noise(X_va)   # identical noisy images for both models
X_te_noisy = add_noise(X_te)

# ---------- baseline ----------
baseline = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr, y_tr)

# ---------- proposed: ONE change = add a noisy copy of the training set ----------
# (training data only; validation/test are never used for fitting)
X_aug = np.vstack([X_tr, add_noise(X_tr, AUG_SEED)])
y_aug = np.concatenate([y_tr, y_tr])
proposed = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_aug, y_aug)


def acc(model, Xs, ys):
    return float((model.predict(Xs) == ys).mean())


results = {"setup": {"n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te),
                     "noise_sigma": SIGMA, "seed": SEED, "aug_seed": AUG_SEED,
                     "train_size_proposed": len(y_aug)}}
for name, m in [("baseline", baseline), ("proposed", proposed)]:
    results[name] = {
        "val_clean": acc(m, X_va, y_va), "val_noisy": acc(m, X_va_noisy, y_va),
        "test_clean": None, "test_noisy": None,  # filled after threshold is frozen
    }

# ---------- choose review threshold on NOISY VALIDATION only ----------
probs_va = proposed.predict_proba(X_va_noisy)
conf_va = probs_va.max(axis=1)
correct_va = proposed.classes_[probs_va.argmax(axis=1)] == y_va
sweep = []
chosen = None
for thr in np.round(np.arange(0.30, 1.0, 0.01), 2):
    accepted = conf_va >= thr
    n_acc = int(accepted.sum())
    acc_acc = float(correct_va[accepted].mean()) if n_acc else None
    sweep.append({"threshold": float(thr), "accepted": n_acc,
                  "review": int(len(y_va) - n_acc), "accepted_accuracy": acc_acc})
    if chosen is None and n_acc and acc_acc >= TARGET_ACC:
        chosen = float(thr)  # lowest threshold meeting the target = most coverage
assert chosen is not None, "no threshold reached the target on validation"
reader = DigitReader(proposed, chosen)
reader.save("models/proposed.joblib")
DigitReader(baseline, 0.0).save("models/baseline.joblib")

# validation numbers at the chosen threshold
acc_mask = conf_va >= chosen
results["proposed"]["threshold"] = chosen
results["proposed"]["val_noisy_review_count"] = int((~acc_mask).sum())
results["proposed"]["val_noisy_accepted_count"] = int(acc_mask.sum())
results["proposed"]["val_noisy_incorrect_among_accepted"] = int((~correct_va[acc_mask]).sum())

# ---------- threshold + method are now FROZEN: evaluate test ----------
for name, m in [("baseline", baseline), ("proposed", proposed)]:
    results[name]["test_clean"] = acc(m, X_te, y_te)
    results[name]["test_noisy"] = acc(m, X_te_noisy, y_te)

probs_te = proposed.predict_proba(X_te_noisy)
conf_te = probs_te.max(axis=1)
correct_te = proposed.classes_[probs_te.argmax(axis=1)] == y_te
acc_te = conf_te >= chosen
results["proposed"]["test_noisy_review_count"] = int((~acc_te).sum())
results["proposed"]["test_noisy_incorrect_among_accepted"] = int((~correct_te[acc_te]).sum())
results["proposed"]["test_noisy_accepted_accuracy"] = (
    float(correct_te[acc_te].mean()) if acc_te.any() else None)

# ---------- paired comparison: how many images changed outcome? ----------
def paired(Xs, ys):
    b_ok = baseline.predict(Xs) == ys
    p_ok = proposed.predict(Xs) == ys
    return {"both_correct": int((b_ok & p_ok).sum()),
            "only_baseline_correct": int((b_ok & ~p_ok).sum()),
            "only_proposed_correct": int((~b_ok & p_ok).sum()),
            "both_wrong": int((~b_ok & ~p_ok).sum())}


results["paired_val_noisy"] = paired(X_va_noisy, y_va)
results["paired_test_noisy"] = paired(X_te_noisy, y_te)

# ---------- latency: first 20 clean validation images, one at a time ----------
imgs = X_va[:20].reshape(20, 8, 8)


def time_one_pass(fn):
    for im in imgs[:5]:          # warm-up
        fn(im)
    times = []
    for im in imgs:
        t0 = time.perf_counter()
        fn(im)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def repeat_mean(fn, reps=10):
    return float(np.mean([time_one_pass(fn) for _ in range(reps)]))


base_fn = lambda im: baseline.predict(im.reshape(1, -1))
prop_fn = lambda im: reader.predict(im)
results["baseline"]["latency_ms"] = time_one_pass(base_fn)
results["proposed"]["latency_ms"] = time_one_pass(prop_fn)
results["baseline"]["latency_ms_10_pass_avg"] = repeat_mean(base_fn)
results["proposed"]["latency_ms_10_pass_avg"] = repeat_mean(prop_fn)

# ---------- three validation cases (original row index = case ID) ----------
def ascii_img(v):
    chars = " .:-=+*#%@"
    return "\n".join("".join(chars[min(int(p * 9.99), 9)] * 2 for p in row)
                     for row in v.reshape(8, 8))


def row(model, Xs, i):
    p = model.predict_proba(Xs[i:i + 1])[0]
    top = np.argsort(p)[::-1][:2]
    return int(model.classes_[top[0]]), float(p[top[0]]), int(model.classes_[top[1]]), float(p[top[1]])


b_pred_clean = baseline.predict(X_va)
b_pred_noisy = baseline.predict(X_va_noisy)
err_clean = np.where(b_pred_clean != y_va)[0]
err_noisy = np.where(b_pred_noisy != y_va)[0]
ok = np.where((b_pred_clean == y_va) & (b_pred_noisy == y_va))[0]
picks = []
if len(err_clean): picks.append(("baseline ERROR on clean image", int(err_clean[0]), False))
if len(err_noisy): picks.append(("baseline ERROR on noisy image", int(err_noisy[0]), True))
picks.append(("correct on both clean and noisy", int(ok[0]), True))
lines = []
cases = []
for label, i, show_noisy in picks:
    entry = {"why": label, "case_id": int(id_va[i]), "true_label": int(y_va[i])}
    lines.append(f"=== case ID {id_va[i]} | true label {y_va[i]} | {label} ===")
    for kind, Xs in [("clean", X_va), ("noisy", X_va_noisy)]:
        lines.append(f"--- {kind} image ---\n{ascii_img(Xs[i])}")
        for nm, m in [("baseline", baseline), ("proposed", proposed)]:
            a, pa, b2, pb = row(m, Xs, i)
            lines.append(f"{nm:9s} {kind}: predicts {a} (p={pa:.3f}), runner-up {b2} (p={pb:.3f})")
            entry[f"{nm}_{kind}"] = {"pred": a, "confidence": round(pa, 4)}
    lines.append("")
    cases.append(entry)
results["validation_cases"] = cases
(OUT / "cases.txt").write_text("\n".join(lines))
(OUT / "threshold_sweep.json").write_text(json.dumps(sweep, indent=1))
(OUT / "results.json").write_text(json.dumps(results, indent=2))

b, p = results["baseline"], results["proposed"]
md = f"""| Method | Val acc clean / noisy | Test acc clean / noisy | Mean latency (ms/image) |
|---|---|---|---|
| Baseline | {b['val_clean']:.4f} / {b['val_noisy']:.4f} | {b['test_clean']:.4f} / {b['test_noisy']:.4f} | {b['latency_ms']:.4f} |
| Proposed | {p['val_clean']:.4f} / {p['val_noisy']:.4f} | {p['test_clean']:.4f} / {p['test_noisy']:.4f} | {p['latency_ms']:.4f} |

Selected threshold: {p['threshold']}
Noisy validation cases sent to REVIEW: {p['val_noisy_review_count']} of {len(y_va)}
Incorrect predictions among ACCEPTED noisy validation cases: {p['val_noisy_incorrect_among_accepted']} of {p['val_noisy_accepted_count']}
Test (frozen): noisy cases to REVIEW {p['test_noisy_review_count']} of {len(y_te)}; incorrect among accepted {p['test_noisy_incorrect_among_accepted']}
"""
(OUT / "results.md").write_text(md)
print(md)
print(json.dumps({k: results[k] for k in ("baseline", "proposed")}, indent=2))
