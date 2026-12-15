# Complete Report Fact Sheet — *Do Reasoning Models Think in Marathi?*

Every number below is verified directly against `outputs/all_scored.csv` (4,200 rows), `data/problems_300.jsonl`, `data/langid_hand_labels_30_filled.csv`, `data/error_analysis_40_filled_marathi_compatible.csv`, and `data/hindi_check_10_filled.csv`.

---

## 1. Research Questions & Hypotheses
- **Main question:** When an open reasoning model solves grade-school math problems written in Marathi, which language does it reason in, and how does the reasoning language affect accuracy?
- **Sub-questions:** (1) Accuracy gap (EN vs. Marathi), (2) Free choice (language chosen when unconstrained), (3) Forced language (forced Marathi vs. forced English), (4) Script (Roman vs. Devanagari Marathi).
- **Hypotheses & verdicts (nuanced, honest wording):**
  - **H1 (EN > Devanagari MR > Roman MR):** Supported on `Qwen3-4B` (`91.7% > 82.3% > 26.7%`). **Not straightforwardly supported** on `Qwen3.5-4B` under the **primary metric** (all 300 problems, truncated counted wrong): `E-free` (`66.0%`, `33.7%` truncated) falls *below* `D-free` (`78.0%`, `17.3%` truncated), `p = 1.07e-4`. As a **secondary diagnostic** (never replacing the primary metric), **finished-only accuracy** reverses that comparison: `E-free` **99.0%** (197/199) vs. `D-free` **94.0%** (233/248). Across both models and both metrics, **Devanagari >> Roman** holds decisively (`+55.7 pp` and `+59.3 pp` overall).
  - **H2 (Left free, model reasons mostly in English):** Supported **in the dominant-language sense (≥60% word share), not "entirely English"**. On `D-free`, both models are **300/300 English-dominant**, yet `Qwen3.5-4B`'s mean English share is **84.8%** (**13.3% Devanagari**, **1.9% Roman Marathi**) compared to `Qwen3-4B`'s **97.6%**. On `R-free`, English share is **90.3%** (`Qwen3-4B`) and **84.6%** (`Qwen3.5-4B`), with **9.7%** and **15.1%** Roman Marathi respectively.
  - **H3 (Forcing Marathi lowers accuracy vs. forcing English):** Strongly supported on `Qwen3-4B` (`−12.0 pp` Deva, `p=1.01e-5`; `−10.7 pp` Roman, `p=1.01e-4`). Not statistically significant on `Qwen3.5-4B` (`−4.0 pp` Deva, `p=0.111`; `+3.3 pp` Roman, `p=0.253`).
  - **H4 (Some Devanagari reasoning contains Hindi):** Supported as *subtle lexical/grammatical mixing* (`marathi_with_hindi_mix`), not full switches to Hindi. Much more frequent in `Qwen3-4B D-mr` (**55/300 = 18.3%**) than `Qwen3.5-4B D-mr` (**3/300 = 1.0%**).

> **Scoring nuance (`truncated=True` AND `correct=True`):** The PDF's starter `score()` computes `correct` and `truncated` independently. Across all **4,200** outputs, exactly **5 rows (0.12%)** hit `finish_reason == "length"` after closing `</think>` with the gold number still present (`qwen3-4b`: `E-free id=289`, `R-free id=185`, `R-mr id=172`; `qwen3.5-4b`: `D-free id=95`, `E-free id=246`). Strictly marking those 5 wrong shifts each affected condition by **−0.3 pp** (at most 1/300) and changes **zero** significance tests or conclusions. Report this transparently.

---

## 2. Dataset & Manual Quality Check (Step 1)
- **Source:** `sarvamai/gsm8k-indic`, `test` split.
- **Row counts:** `mr` = **1,319** rows; `mr_roman` = **1,310** rows (9 missing in `mr_roman`).
- **Alignment:** Matched on exact `original_question` English string (NOT row index, which would silently misalign rows after missing entries) → **1,310 aligned triples**.
- **Sample:** **300 problems** (`random.seed(42)`) saved in `data/problems_300.jsonl`.
- **Gold field:** Full GSM8K solution string ending in `#### <number>`, parsed by `gold_number()`.
- **Manual inspection (`id` 0–9):** All 10 preserve numbers and mathematical structure, with minor defects:
  - `mr_deva`: awkward/minor grammar slips on `id=5` (gender agreement: *त्याचे मुख्य आहार आहे*) and `id=7` (repeated *मुलांची* + *बाळांची*, missing case ending *साराने*).
  - `mr_roman`: transliteration errors on `id=1` (`kalinda` for *kalingad*), `id=2` (`prayaas` "effort" instead of `pravaas` "travel"), `id=5` (`ghaadyaanna`, `ghutte`), `id=7` (`sarajachya`, `dekarun`), and `id=8` (inconsistent names: `Louslees`, `Lewis-ne`, `Chris-laa`, `Kris ne`).

---

## 3. Models, Inference & Conditions (Steps 2, 3, 6)
- **Models:** `Qwen/Qwen3-4B` (Model 1) and `Qwen/Qwen3.5-4B` (Model 2; loaded cleanly on T4 x2, no fallback needed).
- **Hardware & Engine:** Kaggle `GPU T4 x2`, vLLM (`dtype="half"`, `tensor_parallel_size=2`, `max_model_len=8192`, `gpu_memory_utilization=0.90`, `seed=0`).
- **Sampling params:** `temperature=0.6`, `top_p=0.95`, `top_k=20`, `max_tokens=6144`, `seed=0`.
- **Run times:** `Qwen3-4B` ~7.5h; `Qwen3.5-4B` ~4h 10m (2,100 outputs each; **4,200 total**).
- **7 Conditions:** `E-free`, `D-free`, `D-en`, `D-mr`, `R-free`, `R-en`, `R-mr`. Forced conditions append an English instruction + thinking prefill sentence inside `<think>` (excluded from language-ID counts):
  - `en`: *"Okay, let me solve this step by step in English."*
  - `mr`: *"ठीक आहे, हा प्रश्न टप्प्याटप्प्याने मराठीत सोडवू या."*

---

## 4. Measurement Validation (Steps 4 & 5)
- **Scorer (`src/score.py`):** Splits on `</think>`, translates Devanagari digits (`०–९`), handles commas (`1,250`, `1,00,000`), nested braces inside `\boxed{...}`, fallback last number, and flags truncation (`finish_reason == "length"` or missing `</think>`).
  - Unit tests (`tests/test_score.py`): **10/10 pass**.
  - Pilot manual spot-check (10 outputs, `id` 0 & 3 across 5 conditions): **10/10 exact agreement**.
- **Language ID (`src/langid.py`):** `l3cube-pune/me-lid-roberta` (actual `id2label`: `{0: 'Marathi', 1: 'English', 2: 'Other'}`) for Latin words + Marathi/Hindi marker sets for Devanagari words; `dominant()` threshold = `0.60`.
  - Validated on 30 hand-labelled pilot traces (`data/langid_hand_labels_30_filled.csv`): **23/30 (76.7%)** raw agreement.
  - **23/23 (100%)** on pure `english` and `marathi` traces.
  - All **7 disagreements** were `R-free` (`id` 1, 6, 13) and `R-en` (`id` 2, 4, 10, 17): hand-labelled `mixed` from the 500-char preview (which included a quoted Roman Marathi sentence), while MeLID measured **83%–94% English** and **6%–17% Roman Marathi** over the full trace.

---

## 5. Main Accuracy, Truncation & Token Results (`n = 300` per condition)

| Model | Cond. | Correct | Acc. (%) | 95% Wilson CI | Trunc. (%) | Med. Tok. | Finished-only Acc. (`n_ok / n_fin`) | HI>0 Traces |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-4b` | `E-free` | 275/300 | **91.7%** | [88.0, 94.3] | 4.3% | 1,642.0 | 95.5% (274/287) | 0 |
| `qwen3-4b` | `D-free` | 247/300 | **82.3%** | [77.6, 86.2] | 5.3% | 1,520.0 | 87.0% (247/284) | 0 |
| `qwen3-4b` | `D-en` | 245/300 | **81.7%** | [76.9, 85.6] | 3.0% | 866.5 | 84.2% (245/291) | 0 |
| `qwen3-4b` | `D-mr` | 209/300 | **69.7%** | [64.2, 74.6] | 11.3% | 1,102.0 | 78.6% (209/266) | **55** (18.3%) |
| `qwen3-4b` | `R-free` | 80/300 | **26.7%** | [22.0, 31.9] | 30.7% | 4,471.0 | 38.0% (79/208) | 1 |
| `qwen3-4b` | `R-en` | 83/300 | **27.7%** | [22.9, 33.0] | 16.0% | 2,971.0 | 32.9% (83/252) | 0 |
| `qwen3-4b` | `R-mr` | 51/300 | **17.0%** | [13.2, 21.7] | 37.0% | 1,984.0 | 26.5% (50/189) | **18** (6.0%) |
| `qwen3.5-4b` | `E-free` | 198/300 | **66.0%** | [60.5, 71.1] | **33.7%** | 3,738.5 | **99.0% (197/199)** | 0 |
| `qwen3.5-4b` | `D-free` | 234/300 | **78.0%** | [73.0, 82.3] | 17.3% | 3,041.0 | 94.0% (233/248) | 6 |
| `qwen3.5-4b` | `D-en` | 248/300 | **82.7%** | [78.0, 86.5] | 10.0% | **675.5** | 91.9% (248/270) | 2 |
| `qwen3.5-4b` | `D-mr` | 236/300 | **78.7%** | [73.7, 82.9] | 11.3% | 1,275.5 | 88.7% (236/266) | **3** (1.0%) |
| `qwen3.5-4b` | `R-free` | 56/300 | **18.7%** | [14.7, 23.5] | **70.3%** | **6,144.0** | 62.9% (56/89) | 2 |
| `qwen3.5-4b` | `R-en` | 77/300 | **25.7%** | [21.1, 30.9] | 47.0% | 5,487.5 | 48.4% (77/159) | 0 |
| `qwen3.5-4b` | `R-mr` | 87/300 | **29.0%** | [24.2, 34.4] | 44.3% | 2,628.5 | 52.1% (87/167) | **17** (5.7%) |

*(Note: in 4 conditions, 1 trace boxed the right answer right before truncation: `qwen3-4b E-free/R-free/R-mr` and `qwen3.5-4b E-free/D-free`.)*

---

## 6. All 8 Exact Paired McNemar Tests (Bonferroni α = 0.05 / 8 = 0.00625)

| Model | Comparison | Acc A vs. B | Diff | `p`-value | Significant? |
|---|---|---:|---:|---:|---|
| `qwen3-4b` | `E-free` vs `D-free` | 91.7% vs 82.3% | +9.3 pp | `8.36e-06` | **Yes** |
| `qwen3-4b` | `D-free` vs `R-free` | 82.3% vs 26.7% | +55.7 pp | `7.63e-43` | **Yes** |
| `qwen3-4b` | `D-en` vs `D-mr` | 81.7% vs 69.7% | +12.0 pp | `1.01e-05` | **Yes** |
| `qwen3-4b` | `R-en` vs `R-mr` | 27.7% vs 17.0% | +10.7 pp | `1.01e-04` | **Yes** |
| `qwen3.5-4b` | `E-free` vs `D-free` | 66.0% vs 78.0% | −12.0 pp | `1.07e-04` | **Yes** |
| `qwen3.5-4b` | `D-free` vs `R-free` | 78.0% vs 18.7% | +59.3 pp | `5.43e-51` | **Yes** |
| `qwen3.5-4b` | `D-en` vs `D-mr` | 82.7% vs 78.7% | +4.0 pp | `0.111` | No |
| `qwen3.5-4b` | `R-en` vs `R-mr` | 25.7% vs 29.0% | −3.3 pp | `0.253` | No |

---

## 7. Exact MeLID Thinking-Language Shares (H2)

| Model | Cond. | Dominant Counts (`en` / `mr` / `mixed` / `rmr`) | Mean EN | Mean Deva | Mean Roman-MR |
|---|---|---|---:|---:|---:|
| `qwen3-4b` | `E-free` | 300 / 0 / 0 / 0 | 99.9% | 0.0% | 0.1% |
| `qwen3-4b` | `D-free` | 300 / 0 / 0 / 0 | 97.6% | 2.2% | 0.3% |
| `qwen3-4b` | `D-en` | 300 / 0 / 0 / 0 | 98.6% | 1.1% | 0.3% |
| `qwen3-4b` | `D-mr` | 0 / 300 / 0 / 0 | 0.1% | 99.9% | 0.0% |
| `qwen3-4b` | `R-free` | 300 / 0 / 0 / 0 | 90.3% | 0.0% | 9.7% |
| `qwen3-4b` | `R-en` | 300 / 0 / 0 / 0 | 90.6% | 0.0% | 9.4% |
| `qwen3-4b` | `R-mr` | 0 / 300 / 0 / 0 | 0.2% | 99.3% | 0.6% |
| `qwen3.5-4b` | `E-free` | 300 / 0 / 0 / 0 | 99.7% | 0.0% | 0.3% |
| `qwen3.5-4b` | `D-free` | 300 / 0 / 0 / 0 | **84.8%** | **13.3%** | 1.9% |
| `qwen3.5-4b` | `D-en` | 300 / 0 / 0 / 0 | 95.1% | 4.5% | 0.5% |
| `qwen3.5-4b` | `D-mr` | 0 / 299 / 1 / 0 | 3.8% | 96.0% | 0.2% |
| `qwen3.5-4b` | `R-free` | 298 / 0 / 2 / 0 | 84.6% | 0.3% | **15.1%** |
| `qwen3.5-4b` | `R-en` | 298 / 0 / 1 / 1 | 88.0% | 0.2% | 11.9% |
| `qwen3.5-4b` | `R-mr` | 2 / 286 / 10 / 2 | 6.1% | 87.7% | 6.2% |

---

## 8. Extraction Source (`found_by`)
- **`qwen3-4b`:** `E-free` 287 boxed / 1 last / 12 none; `D-free` 284 / 4 / 12; `D-en` 291 / 2 / 7; `D-mr` 266 / 2 / 32; `R-free` 208 / 7 / 85; `R-en` 252 / 9 / 39; `R-mr` 184 / 18 / 98.
- **`qwen3.5-4b`:** `E-free` 200 boxed / 5 last / 95 none; `D-free` 248 / 5 / 47; `D-en` 270 / 0 / 30; `D-mr` 266 / 0 / 34; `R-free` 89 / 3 / 208; `R-en` 159 / 0 / 141; `R-mr` 167 / 2 / 131.

---

## 9. Step 8 Error Analysis & Hindi Check Examples
- **40 failures (`qwen3-4b`, `E-free` right, `D-free`/`D-mr` wrong — 20 each):**
  - `Cut off`: **16** (40.0% — 8 `D-free`, 8 `D-mr`)
  - `Misread the question`: **14** (35.0% — 10 `D-free`, 4 `D-mr`)
  - `Wrong plan`: **7** (17.5% — **0 `D-free`, 7 `D-mr`** — explains why forcing Marathi hurt `Qwen3-4B`!)
  - `Arithmetic slip`: **1** (2.5% — `D-free id=5`)
  - `Bad translation`: **1** (2.5% — `D-free id=85`: EN *"5 fewer than 3 times as many"* vs. MR *"3 times fewer"*)
  - `Scorer mistake*`: **1** (2.5% — `D-mr id=127`: model thought `410` but boxed `820`; `score.py` extracted `820` faithfully — model self-contradiction)
- **Hindi check (10 high-marker Devanagari traces):** **10/10** were `marathi_with_hindi_mix` (none pure Hindi; Marathi markers outnumbered Hindi markers in every trace):
  - `कुल वजन` (*kula vajan* — "total weight"; Marathi: `एकूण वजन`) — `qwen3-4b D-mr id=44`, `R-mr id=279`
  - `कुल वेळ` (*kula veḷ* — "total time"; Marathi: `एकूण वेळ`) — `qwen3-4b D-mr id=161`, `qwen3.5-4b D-mr id=45`
  - `कुल पैसे` (*kula paise* — "total money"; Marathi: `एकूण पैसे`) — `qwen3.5-4b R-mr id=239`
  - `कितने` (*kitne* — "how many"; Marathi: `किती`) — `qwen3.5-4b D-mr id=3`
- **Additional qualitative examples from pilot / hand-labelling notes:**
  - `R-free id=1` & `id=6`: `Qwen3-4B` literally wrote **`"The question is in Hindi"`** on Roman Marathi.
  - `R-free id=1` (data → error link): `mr_roman` mistransliterated *kalingad* (watermelon) as `kalinda`, and the model hallucinated cotton/`khadi`.
  - `D-en id=1`: mistranslated *कलिंगड* (watermelon) as **`"kangaroos"`**.
  - `R-mr id=5`: mistranslated *sugar cubes* as **`"साखरेचे कबड्डी"`** (*sugar kabaddi*).
  - `D-mr id=1`: infinite repetition loop (`'ाल निकाल निकाल निकाल ...'`).

---

## 10. Figures, References & Limitations
- **3 Charts (`report/figures/`):**
  1. `accuracy_by_condition.png`
  2. `language_mix_by_condition.png`
  3. `token_length_by_condition.png`
- **8 BibTeX keys (`report/references.bib`):** `wei2022chain`, `cobbe2021gsm8k`, `qi2025when`, `barua2026long`, `shi2022mgsm`, `tran2025testtime`, `patil2026beyond`, `chavan2023myboli`.
- **Key limitations to state honestly:**
  1. Single dataset (`GSM8K-Indic`, grade-school math only).
  2. Two small 4B models (`Qwen3-4B`, `Qwen3.5-4B`) — larger or Indic-specific models may behave differently.
  3. Prompt instructions are in English across all conditions (may bias thinking toward English).
  4. Single sample per problem (`seed=0`, no multi-seed variance measured).
  5. `max_tokens=6144` caused heavy truncation on `Qwen3.5-4B` (`33.7%` `E-free`, `70.3%` `R-free`), confounding accuracy with verbosity.
  6. Marker-word Hindi detector only counts explicit lexical items (misses subtler morphological/syntactic interference).
  7. In `D-free`, comparing accuracy of English-reasoned vs. Marathi-reasoned traces is correlational, not causal — only forced conditions (`D-en` vs `D-mr`, `R-en` vs `R-mr`) test cause and effect.
