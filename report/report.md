---
title: "Does the LLM know when it's wrong? Calibration and conformal prediction for small open LLMs on MMLU"
---

## Abstract

We measure how well the stated confidence of four Qwen2.5-Instruct models matches their
accuracy on all 14,042 MMLU test questions. The models are 0.5B, 1.5B and 3B in bf16, and
7B in 4-bit.
- **Calibration.** All four are over-confident by about 0.2: expected calibration error
  (ECE) is 0.20–0.22. Larger models don't fix this.
- **Temperature scaling** lowers ECE to 0.03–0.06. That is still two to four times the
  finite-sample noise floor, so some miscalibration remains.
- **Conformal prediction.** Split conformal sets with the LAC score reach their 90% target
  exactly, as theory predicts, and shrink from 2.87 to 1.79 answers as the model grows.
- **Shift.** The guarantee holds only on average. Calibrating on STEM and testing on
  humanities lowers coverage to 0.81–0.86.
- **Abstention.** Answering only when the set holds a single option lifts 7B accuracy from
  0.71 to 0.91 at a 49% answer rate. But a plain confidence threshold does slightly
  better, for a reason specific to the LAC score.

All numbers come from `results/tables/`, and the figures are in `results/figures/`.

## 1. Questions

A model is *calibrated* if, among questions where it says "70% sure", it is right 70% of
the time. We ask four questions:
1. How calibrated are small open LLMs on multiple choice, and does it change with size?
2. Does temperature scaling fix it?
3. Can split conformal prediction give answer sets with 90% coverage, and does that
   survive a subject shift?
4. What does abstaining on ambiguous sets buy?

## 2. Setup

**Models.** Qwen2.5-Instruct 0.5B, 1.5B and 3B (bf16) and 7B (NF4 4-bit, via bitsandbytes),
run locally on an 8 GB RTX 3070 Laptop GPU. The 7B row confounds size with quantisation.

**Data.** The MMLU test split: 57 subjects and 14,042 questions, grouped into STEM,
humanities, social sciences and other by MMLU's official mapping.

**Prompt and probabilities.**
- The standard zero-shot MMLU prompt ends in `Answer:`.
- The model's probability for each option is the softmax of the next-token logits for
  ` A`… ` D`, computed in fp32 from the bf16 hidden state.
- We also store the full-vocabulary log-normaliser. From it we get the *letter mass*: the
  share of next-token probability that falls on A–D at all.
- The prompt format was chosen on the validation split by letter mass, not by calibration.
  The plain chat template gave the 0.5B model a letter mass of only 0.37.
- A chat-template prompt prefilled with "The answer is" is the robustness check.

**Sanity check.** Zero-shot accuracy is 0.459, 0.602, 0.656 and 0.711. Qwen reports
0.475, 0.609, 0.656 and 0.742 for the base models with 5-shot prompts
(`inference_summary.csv`, `published_reference.csv`).

**Splits.**
- For each of 20 seeds, the pool is randomly shuffled into three parts: 20% to fit the
  temperature, 30% to calibrate conformal sets and 50% for testing.
- We report the test part as mean ± std over seeds.
- No question is used for two purposes within a seed.

## 3. Methods

**Calibration metrics.** Let $\hat p_i$ be the top-answer probability and $c_i$ indicate
whether that answer is correct.
- **ECE** groups the $\hat p_i$ into 15 equal-width bins $B_b$:
  $\mathrm{ECE}=\sum_b \frac{|B_b|}{n}\,|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|$.
  We also report an equal-mass variant; it never differed by more than 0.003.
- **Brier score and NLL** are *proper* scoring rules: they can't be gamed by always
  predicting the base rate, which ECE can.
- **Noise floor.** ECE is biased upwards on finite samples. So for each split we compute
  the ECE that the same probabilities would get against labels drawn from them, which are
  perfectly calibrated by construction. An observed ECE near this floor can't be told apart
  from perfect calibration.

**Temperature scaling** (Guo et al., 2017) replaces the logits $z$ with $z/T$. T is chosen
to minimise NLL on the temperature part, by a bounded search over $\log T$. NLL is convex in
$1/T$, so there is one minimum. Dividing by T never changes which answer is on top, so
accuracy is unchanged.

**Split conformal prediction.**
- Each option $y$ of a question $x$ gets a nonconformity score $s(x,y)$.
- On the calibration part ($n$ questions), take the correct answers' scores. Set
  $\hat q$ to the $\lceil (n+1)(1-\alpha)\rceil$-th smallest of them.
- The prediction set is $C(x)=\{y: s(x,y)\le\hat q\}$.
- If calibration and test questions are exchangeable, $P(y\in C(x))\ge 1-\alpha$. More
  precisely:
  - Conditional on the calibration set, coverage follows a
    $\mathrm{Beta}(k,\,n+1-k)$ distribution with $k=\lceil (n+1)(1-\alpha)\rceil$.
  - Measuring it on a finite test set adds binomial noise.
  - Together these predict both the mean coverage and its split-to-split std. We test the
    observed values against that prediction.
- Two scores:
  - **LAC**: $s=1-p_y$ (Sadinle et al., 2019).
  - **APS**, non-randomised: $s=\sum_j p_j\,\mathbb 1[p_j\ge p_y]$ (Romano et al., 2020).

**Shift and abstention.**
- **Shift:** the same splits, but T and $\hat q$ come from one category and testing is done
  on another.
- **Abstention:** answer only when $|C(x)|=1$; sweeping $\alpha$ traces accuracy against
  answer rate.

## 4. Results

![Reliability diagrams, raw prompt, one test split. Blue: raw model. Orange: after temperature scaling. Histograms show where the questions sit.](../results/figures/reliability_raw.png)

### 4.1 Calibration and model size (RQ1)

| Model | Accuracy | Mean confidence | ECE | Brier | NLL |
|---|---|---|---|---|---|
| 0.5B | 0.458 | 0.679 | 0.222 ± 0.005 | 0.718 | 1.440 |
| 1.5B | 0.602 | 0.800 | 0.198 ± 0.004 | 0.577 | 1.339 |
| 3B | 0.656 | 0.880 | 0.224 ± 0.003 | 0.543 | 1.507 |
| 7B (4-bit) | 0.709 | 0.911 | 0.202 ± 0.002 | 0.470 | 1.183 |

*Source: `calibration_summary.csv`; test part, 20 splits.*

**Over-confidence is constant across sizes.** Mean confidence exceeds accuracy by 0.20–0.22
for every model. Accuracy rises by 0.25 from 0.5B to 7B, but confidence rises just as fast,
so the gap stays put.

**Where it comes from** (reliability diagrams):
- Most questions sit in the top confidence bin (above 0.93), where accuracy is only about
  0.8.
- For confidences between 0.3 and 0.7, accuracy is almost flat. In that range the model's
  confidence hardly tells right answers from wrong ones.
- The chat-prefill prompt gives the same picture: ECE 0.17–0.25.

### 4.2 Temperature scaling (RQ2)

| Model | Fitted T | ECE after | ECE noise floor | Brier after | NLL after |
|---|---|---|---|---|---|
| 0.5B | 2.62 ± 0.08 | 0.038 ± 0.003 | 0.014 | 0.634 | 1.179 |
| 1.5B | 2.71 ± 0.06 | 0.042 ± 0.004 | 0.016 | 0.507 | 0.966 |
| 3B | 3.60 ± 0.09 | 0.032 ± 0.002 | 0.014 | 0.444 | 0.842 |
| 7B (4-bit) | 2.63 ± 0.04 | 0.055 ± 0.003 | 0.013 | 0.392 | 0.760 |

*Source: `calibration_summary.csv`.*

**Most of the problem goes, but not all.**
- One temperature of roughly 2.6–3.6 removes 73–86% of the ECE and improves both proper
  scores.
- The ECE that remains is two to four times the noise floor, so it is real.
- The reliability curve after scaling is S-shaped: slightly over-confident at low
  confidence and under-confident at high confidence. Dividing all logits by one number
  can't straighten an S.

**The 7B letter-mass check.**
- 7B puts only 0.920 of its next-token probability on A–D. On hard questions it starts to
  reason ("To", "Think").
- The 26% of questions with less than 0.9 on the letters are less accurate (0.610 vs
  0.744).
- After scaling they are equally calibrated (ECE 0.061 vs 0.060;
  `calibration_by_letter_mass.csv`). So renormalising over four letters doesn't hide a
  separate calibration problem.

![Coverage of 90% LAC (top) and APS (bottom) sets per subject, against the model's accuracy on that subject.](../results/figures/conformal_subject_coverage_raw.png)

### 4.3 Conformal prediction and subject shift (RQ3)

**Marginal coverage.**
- The theory for $n=4{,}213$ calibration questions and $7{,}021$ test questions predicts
  coverage 0.900 ± 0.006 at a 90% target.
- LAC achieves 0.899–0.902 with a std of 0.005–0.006 (`conformal_summary.csv`). It is
  equally exact at 80% and 95%.
- The guarantee does not depend on calibration: temperature scaling changes LAC set sizes
  by less than 0.02.
- What a better model buys is *smaller* sets: on average 2.87, 2.35, 2.01 and 1.79 answers,
  with 13%, 26%, 40% and 49% of sets holding a single answer.

**APS ties.**
- APS gives the least likely option a score of exactly 1. We had to divide by the row sum,
  because floating-point rounding put it a few ulps either side of 1.
- When more than α of the correct answers are ranked last, $\hat q=1$ and non-randomised
  APS must return all four options.
- That happens for every model at 95% and for 0.5B at 90%: coverage 1.000 with useless
  4-answer sets.
- Where APS does work, its sets are bigger than LAC's (2.26–2.73 at 90%). Randomised APS
  would avoid the tie. We kept the deterministic version and report the cost.

**Conditional coverage.**
- Coverage is uneven across subjects. Humanities gets 0.84–0.88 and STEM 0.91–0.94
  (`conformal_by_category.csv`).
- `moral_scenarios` (0.50–0.79) and `virology` (0.67–0.77) are the worst subjects.
- From 1.5B up, coverage rises with subject accuracy (correlation 0.38–0.66 across the 57
  subjects).
- Virology's answer key is known to be noisy: MMLU-Redux found errors in 57% of
  re-annotated virology items.

**Shift.**

| Model | Hum. ← Hum. | Hum. ← STEM | … excl. moral_scenarios | STEM ← STEM | STEM ← Hum. |
|---|---|---|---|---|---|
| 0.5B | 0.903 | 0.833 | 0.860 | 0.898 | 0.939 |
| 1.5B | 0.904 | 0.811 | 0.888 | 0.903 | 0.971 |
| 3B | 0.899 | 0.861 | 0.890 | 0.900 | 0.939 |
| 7B (4-bit) | 0.899 | 0.809 | 0.842 | 0.899 | 0.962 |

*LAC, 90% target, "test ← calibration" category; source: `shift_summary.csv`.*

**Results.**
- Calibrating on the target category itself recovers 0.90 in every case, so the method
  works. Only exchangeability is broken.
- A STEM-calibrated threshold is too strict for humanities, where the model is more often
  confidently wrong, so coverage falls to 0.81–0.86.
- In the other direction the threshold is too loose: coverage is 0.94–0.97, and 7B's STEM
  sets grow from 1.86 to 2.50 answers.
- Removing the one oddly formatted subject `moral_scenarios`, where each question pairs two
  scenarios, closes most of the gap at 1.5B and 3B, but not at 7B (0.842).
- The worst pair in the full category matrix is 7B calibrated on social sciences and tested
  on humanities, at 0.759.
- Temperature also transfers badly: for 7B, humanities ECE is 0.106 with STEM's T, against
  0.068 with its own (`shift_temperature.csv`).

![Accuracy on answered questions against the share answered. Line: confidence-threshold baseline. Squares: answer only when the conformal set has one option, one point per α.](../results/figures/selective_raw.png)

### 4.4 Abstaining (RQ4)

**What the rule buys.** Answering only when the 90% LAC set has one option gives:

| Model | Share answered | Accuracy on those | Accuracy, answering everything |
|---|---|---|---|
| 0.5B | 13.0% | 0.853 | 0.458 |
| 1.5B | 26.0% | 0.924 | 0.602 |
| 3B | 39.6% | 0.911 | 0.656 |
| 7B (4-bit) | 48.9% | 0.913 | 0.709 |

*Source: `selective_summary.csv`.*

**Why it isn't the best abstention rule.**
- LAC includes option $k$ when $p_k \ge 1-\hat q$. On MMLU $\hat q$ is 0.75–0.94 (for α from
  0.05 to 0.2), so the bar $1-\hat q$ is below 0.25.
- The top option always has at least 0.25 with four options, so it always clears the bar.
- The set therefore has one answer exactly when the runner-up's probability is below
  $1-\hat q$. We confirmed this on every question for α ≤ 0.2, and it is unit-tested.
- The runner-up is a slightly worse signal than the top answer's own confidence. At equal
  answer rates the conformal rule is 0.3–1.8 points less accurate than a plain confidence
  threshold, averaged over 14 values of α.
- For α ≳ 0.3 the bar exceeds 0.25. Even the top option can then miss it, giving empty
  sets that count as abstentions, and the curve folds back.

So conformal sets don't rank questions better. What they add is a principled,
distribution-free way to choose the cut-off from a coverage target.

## 5. Limitations

- **Scope.** One model family, one benchmark, zero-shot only.
- **7B quantisation.** 7B is 4-bit quantised, so its row isn't a clean size comparison.
- **bf16 noise.** bf16 shifts probabilities by 0.006 on average compared with fp32, and
  changes 2–2.5% of top answers (`numerics_bf16_qwen2.5-0.5b.csv`).
- **Renormalisation.** Softmaxing over the four letters ignores 8% of 7B's next-token
  probability. That leftover probability carries information we discard, although
  calibration didn't differ between the high- and low-mass groups.
- **Benchmark noise.** MMLU has an estimated 6.49% of wrong answer keys, which caps how
  well any model can look calibrated on noisy subjects.
- **Marginal guarantee only.** Conformal coverage is marginal and needs exchangeability.
  Group-conditional (Mondrian) or shift-weighted conformal methods would be the natural
  next step for the subject imbalance.

## 6. Conclusion

- Small Qwen2.5 models do not know when they are wrong: they claim about 20 points more
  confidence than they earn, at every size we tested.
- One temperature largely repairs this.
- Split conformal prediction turns the repaired probabilities into answer sets whose
  average coverage is exactly as promised. But the promise is marginal, so it fails for the
  subjects and subject shifts where the model is most confidently wrong.

## References

1. Hendrycks, D. et al. Measuring Massive Multitask Language Understanding. ICLR 2021.
2. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML 2017.
3. Sadinle, M., Lei, J., Wasserman, L. Least Ambiguous Set-Valued Classifiers with Bounded Error Levels. JASA 2019.
4. Romano, Y., Sesia, M., Candès, E. Classification with Valid and Adaptive Coverage. NeurIPS 2020.
5. Angelopoulos, A. N., Bates, S. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511, 2021.
6. Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.
7. Gema, A. P. et al. Are We Done with MMLU? NAACL 2025. arXiv:2406.04127.

---

*Export to PDF (needs pandoc and a LaTeX engine), run from the repository root:*
`pandoc report/report.md --resource-path=report -o report/report.pdf`
