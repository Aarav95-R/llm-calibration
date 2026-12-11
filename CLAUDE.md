# llm-calibration — "Does the LLM know when it's wrong?"

Research-style GitHub project. This file is the project brief; keep it current.

## Working agreement (read first)
- Work ONE phase at a time. Stop after each phase, explain what was done and
  why, and wait for the user to say "next phase".
- The user must be able to defend every design decision in an interview:
  explain the statistics in plain language as you go.
- Don't invent results: every number in the README/report must come from a
  file in results/. If something fails or looks surprising, say so rather
  than working around it.

## Progress
- [x] Phase 1 — skeleton, environment, metrics + conformal, synthetic tests
      (32 tests pass, ruff clean; venv at .venv, Python 3.12; torch not yet installed)
- [x] Phase 2 — inference: one model, one subject, cache logits, sanity check
      (0.5B on high_school_psychology: raw acc .628, chat_prefill .620; letter
      mass .9998 raw; 42 tests pass. Diagnostics in results/tables/.)
- [x] Phase 3 — full inference, all models (resumable, progress bar)
      0.5B/1.5B/3B/7B-4bit, both formats (raw + chat_prefill), all 14,042 q,
      see results/tables/inference_summary.csv. Raw acc .460/.602/.656/.711 vs
      Qwen base 5-shot 47.5/60.9/65.6/74.2 (7B is NF4-quantised). Validation
      prompt diagnostics in results/tables/prompt_formats_*.csv.
      7B needed other apps closed (first load hit Windows error 1455, commit limit).
      7B raw letter mass is lower (mean .920, 1% of q < .5): on hard questions it
      wants to reason first (" To", " Think", newline); low-mass q are less
      accurate (.608 vs .746). 7B chat_prefill mass .796 (wants ":\n\n").
      Analysis softmaxes over the 4 letters (renormalises) — report as limitation;
      consider mass-stratified check in Phase 4. Logs in cache/logs/.
      NOTE 7B validation: chat_instruction has mass .9998, acc .704 vs raw .920/.700
      — at 7B raw is no longer best on letter mass. DECIDED (user): keep raw for
      all sizes (one prompt for the size comparison; chat_instruction was much
      worse at 0.5B, .385 vs .451). 7B's lower mass is a stated limitation.
- [x] Phase 4 — calibration analysis, temperature scaling, reliability diagrams
      `experiments/calibration_analysis.py --config configs/analysis.yaml`; splits
      from src/llm_calibration/splits.py (fit_t 20% / cal 30% / test 50%, seeds
      0–19, plain random). Raw ECE before .222/.198/.224/.202 (0.5B/1.5B/3B/7B) —
      ~0.2 over-confident at every size, no size trend. T = 2.6/2.7/3.6/2.6.
      After TS ECE .039/.042/.032/.055, still 2–4× the ECE noise floor (~.013,
      metrics.ece_noise_floor) → real residual: reliability curve becomes
      S-shaped (one T can't fix shape). Brier/NLL improve for all. chat_prefill
      same story. 7B low-mass q (26%): ECE after TS .061 vs .060 high-mass —
      renormalisation not a separate problem. Tables results/tables/calibration_*,
      figures results/figures/reliability_{raw,chat_prefill}.png.
- [x] Phase 5 — conformal prediction, coverage/set size, per-subject breakdown
      `experiments/conformal_analysis.py`; T fit on fit_t, q̂ on cal, test on test.
      LAC marginal coverage matches theory (mean & split-to-split std,
      conformal.coverage_theory) for every model/alpha. LAC 90% set size
      2.87/2.35/2.01/1.79, singletons 13/26/40/49% (0.5B→7B). TS barely changes
      LAC sets. BUG FIXED: APS last-option score was 1±ulps → membership by
      rounding; now cum/rowsum (exactly 1.0). Non-randomised APS then returns
      FULL sets whenever >α of true answers are ranked last (all models at 95%,
      0.5B at 90%) — tie cost of non-randomisation; APS also gives empty sets
      (≤2% at 90%, ≤9% at 80%). Conditional coverage uneven: humanities .84–.88
      (moral_scenarios .50–.79), virology .67–.77; coverage rises with subject
      accuracy (r ≈ +.4 to +.7 for LAC, 1.5B+). Tables conformal_*.csv,
      figures conformal_subject_coverage_*.png, conformal_set_sizes_*.png.
- [x] Phase 6 — distribution shift + selective prediction
      `experiments/shift_analysis.py`: same splits restricted by category (T +
      q̂ from source, test on target). No-shift diagonal ≈ .90 everywhere. LAC 90%:
      STEM→humanities .833/.811/.861/.809 (0.5B/1.5B/3B/7B); humanities→STEM
      .939/.971/.939/.962 with bigger sets. Excl. moral_scenarios STEM→hum
      .860/.888/.890/.842 — moral_scenarios drives much of it, but 7B shift
      remains. Worst cell 7B social sciences→humanities .759. Source-T also
      raises 7B humanities ECE .068→.106. Tables shift_*.csv, figure
      shift_coverage_*.png.
      `experiments/selective_analysis.py`: answer iff LAC set has 1 answer.
      90%: answer rate .13/.26/.40/.49, accuracy on answered .853/.924/.911/.913
      (vs full .458/.602/.656/.709). Because q̂ ≈ .76–.94, the rule is
      "runner-up prob < 1−q̂" (agreement 1.0 for α ≤ .2; unit-tested), and it
      is 0–4 pts WORSE than a plain confidence threshold at the same answer
      rate (mean gap −.018/−.007/−.004/−.003). For α ≳ .3 LAC gives EMPTY sets
      (7B α=.5: 43%), so answer rate folds back. Tables selective_*.csv, figure
      selective_*.png. 59 tests pass.
- [x] Phase 7 — README, report, final figures, CI
      `experiments/make_report_assets.py` → results/figures/summary.png +
      results/tables/report_tables.md (all doc tables generated from CSVs).
      External numbers (Qwen published MMLU, MMLU-Redux 57% virology / 6.49%
      overall) stored with sources in results/tables/published_reference.csv.
      README (paper-style) + report/report.md (pandoc export note).
      tests/test_docs_numbers.py fails if README/report contain a decimal not in
      results/. CI: .github/workflows/tests.yml (ubuntu + windows, py3.12, ruff +
      pytest, asserts torch absent); verified in a clean venv. 61 tests pass.

## Design decisions (agreed)
- Cache raw A/B/C/D logits (not probs) + total probability mass on A–D
  (detects format failures where the model wants another token).
- Data pool = MMLU test split (14,042 q); 20 random cal/test splits by seed;
  dev split reserved for optional 5-shot.
- Splits: fit_t 20% / cal 30% / test 50%, plain random permutation per seed
  (exchangeability for conformal), shared by all analysis phases (configs/analysis.yaml).
- When temperature scaling and conformal are combined: three-way split
  (fit T / conformal calibration / test) — don't reuse calibration data.
- Conformal threshold = ceil((n+1)(1-α))-th smallest score (finite-sample
  correction); non-randomised APS (can only over-cover).
  Kept non-randomised APS after Phase 5 (user decision): its tie at score 1
  (full sets when >α of true answers are ranked last) is REPORTED as a finding,
  not fixed with randomisation. LAC is the main score for Phase 6.
- STEM/humanities via MMLU's official category mapping, not hand-picked.
- PROMPT (user decision, Phase 2): main = `prompt_format: raw` (standard MMLU
  text ending "Answer:", no chat template, read " A".." D"); robustness check =
  `chat_prefill` (chat template + assistant prefilled "The answer is"). Chosen on
  the VALIDATION split by letter mass + standard practice, NOT by ECE. Plain chat
  format put only 37% mass on A–D. See results/tables/prompt_formats_*.csv.
  Kept raw for ALL sizes incl. 7B (user decision, Phase 3), even though at 7B
  chat_instruction has higher letter mass (.9998 vs .920) — one prompt across sizes.
- bf16 for all models (Qwen release dtype; fp32 won't fit 3B). bf16 vs fp32:
  mean |Δp| .006, argmax agrees ~98%; batching adds no extra error
  (results/tables/numerics_bf16_*.csv) — report as a limitation.
- Letter logits AND full-vocab logsumexp computed in fp32 (chunked) from the bf16
  hidden state; hub kernels disabled (use_kernels=False); model commit read from
  the local HF cache into _meta.json.
- 7B 4-bit, if included, is labelled as quantised (not a clean size comparison).
- Analysis code (metrics, conformal) has no torch dependency so tests/CI run
  on CPU with no downloads. Commands run via `.venv\Scripts\python.exe`.

## Research questions
1. How well do small open LLMs' confidences match their accuracy on
   multiple-choice questions, and how does that change with model size?
2. Does temperature scaling fix the miscalibration?
3. Can split conformal prediction give answer sets that contain the right
   answer 90% of the time, and does that guarantee survive a shift in
   subject (calibrate on STEM, test on humanities)?
4. If the model abstains whenever its conformal set has more than one
   answer, how does accuracy trade off against how often it answers?

## Constraints
- Machine: Windows laptop, RTX 3070 Mobile (8 GB VRAM). Everything runs
  locally. Qwen2.5-Instruct at 0.5B, 1.5B and 3B (and 7B in 4-bit only if
  it fits). Hugging Face transformers + PyTorch with CUDA.
- Dataset: MMLU (cais/mmlu on the Hugging Face Hub), all 57 subjects.
- Run each model ONCE over the data and cache the logits for A/B/C/D to disk
  (parquet). All analysis reads the cache — fast, reproducible, no GPU.
- Fixed seeds, configs in YAML, one command per experiment.

## Method
- Prompting: zero-shot, standard MMLU format; softmax over the four
  answer-letter logits at the answer position. (Optional later: 5-shot.)
- Calibration metrics: accuracy, ECE (15 equal-width bins and an equal-mass
  variant), Brier score, NLL; reliability diagrams.
- Temperature scaling: fit T on a held-out calibration split by minimising
  NLL; report metrics before/after on the test split.
- Conformal prediction: split conformal with the LAC score (1 - p_true) and
  the APS score; target coverage 90% (also 80/95). Report empirical
  coverage, average set size, and coverage by subject.
- Distribution shift: calibrate on STEM, test on humanities (and reverse).
- Selective prediction: answer only when set size is 1; plot accuracy vs.
  answer-rate curve.
- Repeat random calibration/test splits (e.g. 20 seeds); report mean ± std.

## Engineering
- Layout: src/llm_calibration/ (data, inference, metrics, conformal, plots),
  experiments/, configs/, results/ (figures + CSV tables), tests/, report/.
- Tests proving the maths BEFORE real data:
  * ECE ≈ 0 on synthetic, perfectly calibrated predictions
  * conformal coverage ≥ target on synthetic i.i.d. data
  * temperature scaling recovers a known temperature on synthetic logits
- Type hints, docstrings, ruff, pytest, GitHub Actions running tests on CPU
  (tests must not need a GPU or downloads).
- README written like a short paper: question, method, key figure at top,
  results table, limitations, how to reproduce. Plus a 3–4 page
  report/report.md exportable to PDF.

## Phases
1. Repo skeleton, environment (requirements + CUDA install note for Windows),
   metrics + conformal modules with the synthetic tests passing.
2. Inference script: one model, one subject, cache logits; check accuracy
   looks sane against published MMLU numbers.
3. Full inference for all models (resumable, with a progress bar).
4. Calibration analysis + temperature scaling + reliability diagrams.
5. Conformal prediction + coverage/set-size results + per-subject breakdown.
6. Distribution-shift and selective-prediction experiments.
7. README, report, final figures, CI.
