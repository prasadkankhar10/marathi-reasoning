# Research Log (`LOG.md`)

5 lines a day: what you did, what broke, what you learned.

## Day 1
- Set up repository structure, core scripts (`src/`), unit tests (`tests/test_score.py`, 10/10 passing), and Kaggle notebook (`notebooks/run_marathi_reasoning.ipynb`).
- Built `data/problems_300.jsonl` (`seed=42`) from `sarvamai/gsm8k-indic` (`test` split): `mr` has 1,319 rows, `mr_roman` has 1,310 rows, and 1,310 matched on `original_question`. Matching on row index would silently misalign problems after any missing row.
- Checked `answer` field: it is a full GSM8K solution ending in `#### <number>`, handled by `gold_number()` in `src/score.py`.
- Inspected 10 aligned pairs (`id` 0–9): all 10 preserve the numbers/math, but `mr_deva` has minor awkwardness/grammar slips (`id` 5, 7) and `mr_roman` has transliteration errors including a wrong word (`id` 2: `prayaas` instead of `pravaas`), `kalinda` (`id` 1), `sarajachya`/`dekarun` (`id` 7), and inconsistent names (`id` 8: `Louslees`/`Lewis-ne`/`Chris-laa`/`Kris ne`).
- Next: upload `notebooks/run_marathi_reasoning.ipynb` to Kaggle (`GPU T4 x2`, `HF_TOKEN` secret) and run the 20-problem pilot.

## Day 2–3 (Pilot: `Qwen/Qwen3-4B`, 20 problems × 7 conditions = 140 outputs)
- Pilot ran cleanly on Kaggle `GPU T4 x2` (~39.1 min, ~340k tokens, ~145 tok/s at `batch=20`). Worst-case 300-problem estimate is ~9.8h/model; using `--batch 100` should saturate the 108,544-token KV cache better.
- Pilot accuracy (n=20): `E-free` **95%** (0% trunc, med 1,281 tok), `D-free` **70%** (10% trunc, 1,910 tok), `D-en` **70%** (10% trunc, 1,013 tok), `D-mr` **55%** (10% trunc, 962 tok), `R-free` **20%** (25% trunc, 3,133 tok), `R-en` **20%** (15% trunc, 2,740 tok), `R-mr` **20%** (30% trunc, 1,691 tok). `D-free` vs `R-free` is already significant (`p=0.002`).
- Scorer spot-check (10 outputs: `id` 0 & 3 across 5 conditions): **10/10 exact agreement**.
- Key error/language observations: (1) `D-free` chose **English 20/20** (strong H2 signal); `D-mr` and `R-mr` prefills held **Devanagari 20/20**. (2) Hindi leakage spotted immediately (`कुल` instead of `एकूण` in `D-free`/`D-mr`, `तो` instead of `तर`, `टुकडे` instead of `तुकडे`). (3) Infinite repetition loop in `D-mr` `id=1` (`'ाल निकाल निकाल ...'`). (4) Data-to-error link: `mr_roman` `id=1` mistransliteration `kalinda` (for *kalingad*) caused `R-free` to hallucinate cotton/`khadi`.
- Next: validate `src/langid.py` (with MeLID on Kaggle GPU) against 30 hand-labelled pilot traces, then run full `Qwen/Qwen3-4B` (300 × 7 = 2,100 outputs).

## Day 4 (Step 5: Language-ID Validation with MeLID-RoBERTa)
- Fixed `src/langid.py` label map after inspecting `MeLID id2label`: `{0: 'Marathi', 1: 'English', 2: 'Other'}` (not `MR`/`EN`).
- Validated against 30 hand-labelled pilot traces (`data/langid_hand_labels_30_filled.csv`): **23/30 (76.7%)** exact agreement under the 0.60 dominant-language threshold.
- **100% agreement (23/23)** on all pure `english` and `marathi` traces. All **7 disagreements** were `R-free` (`id` 1, 6, 13) and `R-en` (`id` 2, 4, 10, 17): hand-labelled `mixed` from the 500-char preview (which included a quoted Roman Marathi problem statement), while MeLID measured **83%–94% English** and **6%–17% Roman Marathi** over the full trace.
- Decision: keep `threshold=0.60` so `dominant()` accurately reflects the primary reasoning language (mostly English) while retaining `share_roman_marathi` in `all_scored.csv` to measure code-mixing/quoting. Report both honestly.
- Bonus error-analysis gems from the 30 previews: `R-free` `id` 1 & 6 literally say `"The question is in Hindi"` on Roman Marathi; `D-en` `id=1` mistranslated *कलिंगड* (watermelon) as `"kangaroos"`; `R-mr` `id=5` translated *sugar cubes* as `"साखरेचे कबड्डी"`.

## Day 5 (Full Model 1 Run: `Qwen/Qwen3-4B`, 300 × 7 = 2,100 outputs)
- Verified `data/full_qwen3-4b.zip`: **2,100/2,100 unique rows** (`id` 0–299 across all 7 conditions), zero missing, zero duplicates. Extracted to `outputs/qwen3-4b/`.
- Accuracy (Wilson 95% CI, truncation, median tokens): `E-free` **91.7%** (275/300, [88.0%, 94.3%], 4.3% trunc, 1,642 tok), `D-free` **82.3%** (247/300, [77.6%, 86.2%], 5.3% trunc, 1,520 tok), `D-en` **81.7%** (245/300, [76.9%, 85.6%], 3.0% trunc, 866.5 tok), `D-mr` **69.7%** (209/300, [64.2%, 74.6%], 11.3% trunc, 1,102 tok), `R-free` **26.7%** (80/300, [22.0%, 31.9%], 30.7% trunc, 4,471 tok), `R-en` **27.7%** (83/300, [22.9%, 33.0%], 16.0% trunc, 2,971 tok), `R-mr` **17.0%** (51/300, [13.2%, 21.7%], 37.0% trunc, 1,984 tok).
- All 4 paired exact McNemar tests are **highly significant** (Bonferroni α = 0.00625): `E-free` vs `D-free` +9.3pp (`p=8.37e-6`), `D-free` vs `R-free` +55.7pp (`p=7.63e-43`), `D-en` vs `D-mr` +12.0pp (`p=1.01e-5`), `R-en` vs `R-mr` +10.7pp (`p=1.02e-4`).
- Hindi leakage (H4, marker words): `D-mr` **55/300 (18.3%)** traces contain ≥1 Hindi marker word; `R-mr` **18/300 (6.0%)**; none have more Hindi than Marathi markers (`hi>mr = 0`).
- Bonus finding: `D-en` matches `D-free` accuracy (81.7% vs 82.3%) while cutting median tokens **43%** (1,520 → 866.5) and truncation from 5.3% → 3.0%.
- Next: run **Model 2** (`Qwen/Qwen3.5-4B`, fallback `Qwen/Qwen3-8B`) via a Kaggle background commit.
