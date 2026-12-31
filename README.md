# Robust digit recognition under noise: AI4BD Student Research Intern assessment

## Research question
How can a lightweight AI model remain reliable when its input becomes noisy? I study this with handwritten digit recognition (scikit-learn Digits, 8x8 images) and turn what I learn into a small reusable inference component that either accepts a prediction or sends it for human review.

## Source and key idea
- Bishop, C. M. (1995). *Training with Noise is Equivalent to Tikhonov Regularization.* Neural Computation 7(1), 108-116. https://doi.org/10.1162/neco.1995.7.1.108
- Hendrycks, D. & Dietterich, T. (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019. https://arxiv.org/abs/1903.12261

**Idea (Bishop 1995).** Adding small, zero-mean random noise to the training inputs is, to second order in the noise amplitude, equivalent to adding a regularization term to the error function (Section 2, eq. 10). Bishop shows this for sum-of-squares error and also for cross-entropy error (the loss used in logistic regression), and notes that nothing in the analysis is specific to neural networks. The regularizer penalizes large derivatives of the model output with respect to the input, so a trained model changes less when pixels change slightly. The result assumes noise that is **small** and has **zero mean**.
**Problem it addresses.** Classifiers trained only on clean images can lose accuracy when their inputs are corrupted. Hendrycks & Dietterich (2019) define corruption robustness as average-case accuracy on corrupted inputs and benchmark 15 corruption types in ImageNet-C, one of which is Gaussian noise (their Fig. 1). They also report that fine-tuning on noisy images can lead to underfitting (Related Work) and that their stability-training experiment with noisy images did not improve robustness (Appendix F), so a gain is not guaranteed.
**Hypothesis.** Adding one noisy copy of the training images (Gaussian noise, std 0.20, clipped to [0, 1]) will raise accuracy on noisy validation images, with little or no loss on clean images.

## Method
- **Data:** scikit-learn Digits (1,797 samples), pixels divided by 16, flattened to 64 features. Case ID = original row index. Stratified 60/20/20 split (first 20% test, then 25% of the rest as validation, seed 42), case IDs sorted inside each split. Train/val/test sizes: 1077/360/360.
- **Noise for evaluation:** Gaussian, mean 0, std 0.2, clipped to [0, 1], fresh NumPy generator with seed 42 for each split. Both models see exactly the same noisy images.
- **Baseline:** LogisticRegression(max_iter=1000, random_state=42) fitted on the clean training set.
- **Proposed (the ONE controlled change):** the same LogisticRegression settings, fitted on the training set plus one noisy copy of itself (2154 rows). The training noise uses a different seed (7) from the evaluation noise. Only training data is used for fitting.
- **Review decision:** confidence = highest class probability. ACCEPT if confidence >= threshold, otherwise REVIEW. The threshold is chosen on the *noisy validation set only*: the lowest threshold (searched from 0.30 to 0.99 in steps of 0.01) at which the accepted validation cases are at least 98% correct. This rule was fixed before looking at test data. The test set was evaluated only after the method and threshold were frozen.

## Results (actual measurements from `python run_experiment.py`)
| Method | Validation accuracy clean / noisy | Test accuracy clean / noisy | Mean latency ms/image |
|---|---|---|---|
| Baseline | 0.9722 / 0.9139 | 0.9556 / 0.9222 | 0.0724 |
| Proposed | 0.9722 / 0.9222 | 0.9528 / 0.9194 | 0.0738 |

Latency is the mean over the first 20 clean validation images, one at a time, after a 5-image warm-up, on CPU (Intel Xeon, Python 3.13, scikit-learn 1.9.1). Averaged over 10 passes: baseline 0.0711 ms, proposed 0.0729 ms. The baseline timing is the bare `model.predict`; the proposed timing is the full component (input validation + probabilities + decision), so it includes slightly more work. Timing varies a little between runs and machines.

**Proposed method with review (threshold = 0.64):**
- Noisy validation cases sent to REVIEW: 59 of 360
- Incorrect predictions among ACCEPTED noisy validation cases: 6 of 301
- Frozen test check (noisy test set): 42 of 360 sent to REVIEW; 11 incorrect among the 318 accepted (accepted accuracy 0.9654).

## Failure analysis: three validation cases
Full pixel pictures and probabilities are in `results/cases.txt`. Format: prediction (confidence) on clean / noisy image.

| Case ID | True label | Why chosen | Baseline | Proposed |
|---|---|---|---|---|
| 77 | 2 | baseline ERROR on clean image | 1 (0.78) / 7 (0.45) | 1 (0.90) / 1 (0.42) |
| 17 | 7 | baseline ERROR on noisy image | 7 (0.83) / 4 (0.42) | 7 (0.88) / 7 (0.44) |
| 1 | 1 | correct on both clean and noisy | 1 (0.99) / 1 (0.98) | 1 (1.00) / 1 (0.99) |

- Case 77 (a "2") is misread as "1" even without noise by both models, so this is an error that noise did not cause. The proposed model is even more confident in the wrong answer (0.90 vs 0.78).
- Case 17 (a "7") is read correctly when clean, but the noisy version flips the baseline to "4". The proposed model keeps "7", but with low confidence (0.44), so the review rule would send it to a human.
- Case 1 (a "1") is easy and stable for both models.

## Experiment: what the results support
Paired comparison on the noisy images (same images for both models):

| Split | Both correct | Only baseline correct | Only proposed correct | Both wrong |
|---|---|---|---|---|
| Validation noisy | 326 | 3 | 6 | 25 |
| Test noisy | 329 | 3 | 2 | 26 |

On validation the proposed model is better by 3 images (0.9222 vs 0.9139). On the frozen test set it is worse by 1 image (0.9194 vs 0.9222). These differences are a few images out of 360 and point in different directions, so **the hypothesis is not clearly supported**: noise augmentation gave no reliable gain for this model. Clean accuracy stayed about the same. I only tried one noise level, one extra copy and one seed, so I cannot tell whether a larger effect exists. Possible reasons (not tested): logistic regression is a linear model with little capacity to become robust, and one noisy copy may be too little augmentation. About 26 of 360 noisy test images are wrong for both models, so most noisy errors are shared.

**Link to the sources.** Bishop's result assumes small zero-mean noise. My evaluation noise has std 0.20 and is clipped to [0, 1], so it is not exactly zero-mean (pixel values near 0 or 1 are pushed back), and 0.20 may not count as small. scikit-learn's LogisticRegression also applies L2 regularization by default (C=1.0), so extra noise-based regularization may add little. Hendrycks & Dietterich report a similar non-improvement when training with noisy images (Appendix F), and they find that more capacity helped large ImageNet CNNs (Section 5.2), which fits the idea that a linear model has little room to improve. I did not test any of these explanations.

## Reusable inference component
`robust_digits.py` provides `DigitReader`. It loads the already-trained model from `models/proposed.joblib` (no retraining per prediction) and takes an 8x8 array normalized to [0, 1]:

```python
from robust_digits import DigitReader
reader = DigitReader.load("models/proposed.joblib")
reader.predict(image_8x8)   # {"digit": 1, "confidence": 0.9977, "decision": "ACCEPT"}
```
Invalid input (wrong shape, NaN/inf, values outside [0, 1], non-numeric, None) raises `ValueError` with a clear message. CLI: `python robust_digits.py models/proposed.joblib '<8x8 json>'`.

## Evaluation of the implementation
`python demo.py` prints a normal prediction (ACCEPT), an uncertain case (REVIEW), invalid inputs and a CLI call. The saved output is in `results/demo_output.txt`.

## Trade-offs and limitations
- **Review costs human time:** at threshold 0.64, 16% of noisy validation images go to review. A higher threshold sends more to people but lets fewer errors through.
- **The threshold did not transfer perfectly:** it reached 98% accepted accuracy on validation (6 wrong of 301) but only 96.5% on the test set. With 360 images per split, this estimate is noisy.
- **Confidence is not calibrated probability.** Logistic regression can be confidently wrong (case 77).
- **Speed:** both versions take well under 1 ms per image on CPU; the extra wrapper work is small.
- **Not tested:** other noise types or levels (training and test noise had the same type and std, which is the easiest case; Hendrycks & Dietterich warn that directly fitting the test corruption makes robustness look better than it is, Appendix B), other seeds, other models, real scanned documents, or calibration. This 8x8 benchmark does not show real-world OCR performance.

## AI-use disclosure
I used an AI assistant (Claude, by Anthropic) to plan the experiment, write the code and draft this README. I ran the code myself in Google Colab; the accuracy values, threshold and review counts matched the results reported here. The latency figures in the table come from the assistant's run; my Colab latency was different because timing depends on the machine.

## Reproduce
```bash
pip install -r requirements.txt
python run_experiment.py   # trains both models, picks the threshold, writes results/ and models/
python demo.py             # normal / REVIEW / invalid-input demo
```
Files: `data.py` (split and noise), `run_experiment.py`, `robust_digits.py` (inference component), `demo.py`, `results/` (results.json, results.md, cases.txt, threshold_sweep.json, demo_output.txt), `models/`.
