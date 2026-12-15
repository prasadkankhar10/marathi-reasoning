# Do Reasoning Models Think in Marathi?
### Language Use and Mathematical Reasoning in Qwen3-4B and Qwen3.5-4B

**Research Report — Internship Project**
Nascency Infotech, Chhatrapati Sambhajinagar
**Author:** Prasad Kankhar
**Date:** December 2026
**Repository:** `https://github.com/prasadkankhar10/marathi-reasoning`

---

## Abstract

This study investigates which language open reasoning models use in their generated reasoning traces when solving grade-school mathematical word problems written in Marathi, and how reasoning language and script relate to answer accuracy. Two 4B reasoning models, `Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B`, were evaluated on 300 aligned problems from `sarvamai/gsm8k-indic` (`test` split) across seven experimental conditions (`E-free`, `D-free`, `D-en`, `D-mr`, `R-free`, `R-en`, and `R-mr`), producing 4,200 outputs. Answer accuracy was scored automatically with Devanagari-digit normalization and separate truncation tracking, while reasoning language was measured using `l3cube-pune/me-lid-roberta` (dominant language defined at a 0.60 word-share threshold) and Devanagari Marathi/Hindi marker sets. Statistical comparisons used Wilson 95% confidence intervals and exact two-sided paired McNemar tests with Bonferroni correction (α = 0.05/8 = 0.00625). Both models performed drastically better on Devanagari Marathi than on Roman-script Marathi (`+55.7 pp` and `+59.3 pp`, both `p < 10^-42`), and both remained English-dominant under unconstrained reasoning (`D-free`: 300/300 English-dominant; mean English share 97.6% for Qwen3-4B and 84.8% for Qwen3.5-4B). For Qwen3-4B, forcing Marathi reasoning significantly lowered accuracy in both Devanagari (`D-en` 81.7% vs. `D-mr` 69.7%, `p = 1.01 × 10^-5`) and Roman script (`R-en` 27.7% vs. `R-mr` 17.0%, `p = 1.01 × 10^-4`); for Qwen3.5-4B, these differences were not statistically significant (`p = 0.111` and `p = 0.253`). Heavy token-cap truncation strongly affected Qwen3.5-4B—notably on `E-free` (66.0% overall, 33.7% truncated, 99.0% finished-only) and `R-free` (18.7% overall, 70.3% truncated)—demonstrating why script, language choice, truncation, and input translation quality must all be reported together when evaluating multilingual mathematical reasoning.

---

## 1. Introduction

Large reasoning models (LRMs) generate step-by-step thinking traces before producing final answers. However, when given a question in a non-English language such as Marathi, a model does not necessarily express its reasoning in Marathi: it may translate the prompt mentally, reason primarily in English, and output only the final answer in the input language. This is especially relevant for Marathi speakers who frequently type Marathi in both Devanagari (*"एक शेतकरी"*) and Roman script (*"ek shetkari"*).

**Main research question:** When an open reasoning model solves grade-school mathematical problems written in Marathi, which language does it express its reasoning in, and how does reasoning language affect accuracy?

This study evaluates four hypotheses:
- **H1 (Accuracy order):** Accuracy is highest for English questions (`E`), lower for Devanagari Marathi (`D`), and lowest for Roman-script Marathi (`R`).
- **H2 (Free choice):** Left unconstrained, models reason mostly in English even for Marathi questions.
- **H3 (Forced language):** Forcing Marathi reasoning lowers accuracy compared with forcing English reasoning.
- **H4 (Hindi leakage):** Some Devanagari reasoning that looks like Marathi contains Hindi vocabulary or grammar.

---

## 2. Related Work

- **Chain-of-thought and math benchmarks:** Wei et al. (2022) showed that prompting models to generate intermediate step-by-step reasoning traces improves multi-step arithmetic reasoning. Cobbe et al. (2021) introduced GSM8K, whose final numerical answer format underpins our scorer. Shi et al. (2022/2023) created MGSM to evaluate multilingual chain-of-thought math reasoning, notably omitting Marathi.
- **Multilingual reasoning in LRMs:** Most closely related to our work, Qi et al. (2025) introduced XReasoning and showed that reasoning models frequently revert to English thinking traces and that forcing target-language thinking improves oversight at the cost of accuracy, especially for lower-resource languages. Barua et al. (2026) compared `En-CoT` and `Target-CoT` across nine languages, finding that scaling and specialized reasoning training primarily improve `En-CoT` while leaving `Target-CoT` more prone to inefficiencies and breakdowns. Tran et al. (2025) proposed reasoning in English before answering in a low-resource target language, outperforming native low-resource CoT baselines on math tasks.
- **Marathi script variation and language ID:** Patil and Chetia (2026) documented substantial accuracy drops between Devanagari and Romanized Marathi and identified Hindi case-marker interference in Marathi outputs, motivating both our script conditions and H4. Chavan et al. (2023) released MeLID and pretrained Marathi-English code-mixed models (including `l3cube-pune/me-lid-roberta`), which we use to distinguish English from Roman-script Marathi words.

*(Full BibTeX entries are in `report/references.bib`.)*

---

## 3. Experimental Setup

### 3.1 Dataset and Alignment
We used the `test` split of `sarvamai/gsm8k-indic`. The Devanagari subset (`mr`) contains **1,319 rows** and the Roman-script subset (`mr_roman`) contains **1,310 rows**. Subsets were aligned by exact English `original_question` string—not row index, which would silently misalign rows after missing entries—yielding **1,310 aligned triples**. We sampled **300 problems** with a fixed seed (`random.seed(42)`) into `data/problems_300.jsonl`. The `answer` field contains a full GSM8K solution ending in `#### <number>`, parsed by `gold_number()`.

### 3.2 Models and Inference Settings
Two 4B open reasoning models were evaluated via vLLM on Kaggle `GPU T4 x2` (`dtype="half"`, `tensor_parallel_size=2`, `max_model_len=8192`, `gpu_memory_utilization=0.90`, `seed=0`) using Qwen3's recommended thinking-mode sampling settings (`temperature=0.6`, `top_p=0.95`, `top_k=20`, `max_tokens=6144`, `seed=0`):
- **Model 1:** `Qwen/Qwen3-4B` (~7.5 h total)
- **Model 2:** `Qwen/Qwen3.5-4B` (~4 h 10 m total; loaded cleanly on T4 x2 without fallback)

Total outputs: **2 models × 7 conditions × 300 problems = 4,200 outputs**.

### 3.3 Experimental Conditions
All seven conditions use thinking mode (`enable_thinking=True`) and append `Solve the problem. Give the final answer as a single number inside \boxed{}.` Forced conditions add an English instruction and prefill the first sentence inside `<think>` (excluded from language-ID counts):

| Condition | Question script / language | Extra instruction | Thinking prefill (inside `<think>`) |
|---|---|---|---|
| `E-free` | English | None | None |
| `D-free` | Marathi (Devanagari) | None | None |
| `D-en` | Marathi (Devanagari) | Think step by step in English only. | *Okay, let me solve this step by step in English.* |
| `D-mr` | Marathi (Devanagari) | Think step by step in Marathi only, written in Devanagari script. | *ठीक आहे, हा प्रश्न टप्प्याटप्प्याने मराठीत सोडवू या.* |
| `R-free` | Marathi (Roman script) | None | None |
| `R-en` | Marathi (Roman script) | Think step by step in English only. | *Okay, let me solve this step by step in English.* |
| `R-mr` | Marathi (Roman script) | Think step by step in Marathi only, written in Devanagari script. | *ठीक आहे, हा प्रश्न टप्प्याटप्प्याने मराठीत सोडवू या.* |

*(Note: `E` = English question, `D` = Devanagari Marathi question, `R` = Roman-script Marathi question. All seven conditions are reasoning conditions.)*

### 3.4 Scoring, Language Identification, and Statistical Tests
- **Scorer (`src/score.py`):** Splits on `</think>`, translates Devanagari digits (`०–९`), parses commas (`1,250`, `1,00,000`) and nested braces inside `\boxed{...}`, falls back to the last number, and flags truncation (`finish_reason == "length"` or missing `</think>`). All **10/10** unit tests passed (`tests/test_score.py`), and a 10-output manual pilot spot-check achieved **10/10** exact agreement. Following the supplied starter code, `correct` and `truncated` were computed independently; Section 4.3 provides a strict sensitivity analysis for the 5 overlapping cases.
- **Language ID (`src/langid.py`):** Word-level profiling uses `l3cube-pune/me-lid-roberta` (actual `id2label`: `{0: 'Marathi', 1: 'English', 2: 'Other'}`) for Latin-script words and Marathi/Hindi marker-word sets for Devanagari words. Dominant language is assigned at a **0.60 word-share threshold**. We report dominant counts, mean language shares, and Hindi-marker counts separately because they measure different aspects of language use.
- **Statistics (`src/analyse.py`):** Wilson 95% confidence intervals and **8 exact two-sided paired McNemar tests** with Bonferroni correction (`α = 0.05 / 8 = 0.00625`).

### 3.5 Note on Claims
These experiments measure the language of **generated reasoning traces**, not unobservable internal neural representations. We therefore frame claims strictly around how models *express* their reasoning under the tested prompts.

---

## 4. Results

### 4.1 Accuracy, Truncation, and Token Lengths (`n = 300` per condition)

| Model | Cond. | Correct | Acc. (%) | 95% Wilson CI | Trunc. (%) | Med. Tok. | Finished-only Acc. | HI > 0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B` | `E-free` | 275/300 | **91.7%** | [88.0, 94.3] | 4.3% | 1,642 | 95.5% (274/287) | 0 |
| `Qwen3-4B` | `D-free` | 247/300 | **82.3%** | [77.6, 86.2] | 5.3% | 1,520 | 87.0% (247/284) | 0 |
| `Qwen3-4B` | `D-en` | 245/300 | **81.7%** | [76.9, 85.6] | 3.0% | 867 | 84.2% (245/291) | 0 |
| `Qwen3-4B` | `D-mr` | 209/300 | **69.7%** | [64.2, 74.6] | 11.3% | 1,102 | 78.6% (209/266) | **55** (18.3%) |
| `Qwen3-4B` | `R-free` | 80/300 | **26.7%** | [22.0, 31.9] | 30.7% | 4,471 | 38.0% (79/208) | 1 |
| `Qwen3-4B` | `R-en` | 83/300 | **27.7%** | [22.9, 33.0] | 16.0% | 2,971 | 32.9% (83/252) | 0 |
| `Qwen3-4B` | `R-mr` | 51/300 | **17.0%** | [13.2, 21.7] | 37.0% | 1,984 | 26.5% (50/189) | **18** (6.0%) |
| `Qwen3.5-4B` | `E-free` | 198/300 | **66.0%** | [60.5, 71.1] | **33.7%** | 3,739 | **99.0% (197/199)** | 0 |
| `Qwen3.5-4B` | `D-free` | 234/300 | **78.0%** | [73.0, 82.3] | 17.3% | 3,041 | 94.0% (233/248) | 6 |
| `Qwen3.5-4B` | `D-en` | 248/300 | **82.7%** | [78.0, 86.5] | 10.0% | **676** | 91.9% (248/270) | 2 |
| `Qwen3.5-4B` | `D-mr` | 236/300 | **78.7%** | [73.7, 82.9] | 11.3% | 1,276 | 88.7% (236/266) | **3** (1.0%) |
| `Qwen3.5-4B` | `R-free` | 56/300 | **18.7%** | [14.7, 23.5] | **70.3%** | **6,144** | 62.9% (56/89) | 2 |
| `Qwen3.5-4B` | `R-en` | 77/300 | **25.7%** | [21.1, 30.9] | 47.0% | 5,488 | 48.4% (77/159) | 0 |
| `Qwen3.5-4B` | `R-mr` | 87/300 | **29.0%** | [24.2, 34.4] | 44.3% | 2,629 | 52.1% (87/167) | **17** (5.7%) |

*(Visual charts: `report/figures/accuracy_by_condition.png`, `report/figures/token_length_by_condition.png`, `report/figures/language_mix_by_condition.png`.)*

The primary pattern is the massive gap between Devanagari Marathi (`D-*`) and Roman-script Marathi (`R-*`) across both models. In addition, explicitly instructing `Qwen3-4B` to think in English (`D-en`) achieved virtually the same accuracy as `D-free` (81.7% vs. 82.3%) while cutting median thinking length by **43%** (1,520 → 867 tokens) and lowering truncation (5.3% → 3.0%).

On `Qwen3.5-4B`, `E-free` scored 66.0% overall—lower than `D-free` (78.0%)—because **33.7%** of `E-free` responses hit the 6,144-token cap. As a **secondary diagnostic** (never replacing the primary all-response metric), finished-only accuracy reversed this comparison: `E-free` achieved **99.0% (197/199)** vs. `D-free` **94.0% (233/248)**. Meanwhile, `R-free` hit the 6,144-token ceiling at its **median** (70.3% truncated), yet even finished `R-free` traces scored only **62.9% (56/89)**, showing both severe truncation and genuine comprehension difficulty.

### 4.2 Sensitivity Analysis: Five Truncated-and-Correct Cases

Across all 4,200 outputs, **5 rows (0.12%)** were marked both `truncated=True` and `correct=True` because the starter scorer computes both flags independently:

| Model | Cond. | `id` | Gold / Pred (`found_by`) | What happened at token 6,144 |
|---|---|---:|---:|---|
| `Qwen3-4B` | `E-free` | 289 | 98 / 98 (`last_number`) | Solved `x = 465 - 367 = 98`; cut off before `\boxed{}`. |
| `Qwen3-4B` | `R-free` | 185 | 3 / 3 (`last_number`) | **False positive:** cut off mid-fraction `\frac{2}{3} + \frac`. |
| `Qwen3-4B` | `R-mr` | 172 | 4 / 4 (`last_number`) | **False positive:** repeated problem statement (`4 बटाटी`). |
| `Qwen3.5-4B` | `D-free` | 95 | 2 / 2 (`last_number`) | **False positive:** cut off mid-equation `5 × 2 प्रवास/द`. |
| `Qwen3.5-4B` | `E-free` | 246 | 320 / 320 (`boxed`) | Finished and printed `\boxed{320}` right at token 6,144. |

Strictly counting all truncated outputs as incorrect reduces each affected condition by **1/300 (−0.3 pp)**: `Qwen3-4B E-free` 91.7% → 91.3%, `R-free` 26.7% → 26.3%, `R-mr` 17.0% → 16.7%; `Qwen3.5-4B E-free` 66.0% → 65.7%, `D-free` 78.0% → 77.7%. Zero hypothesis verdicts or significance decisions change.

### 4.3 Exact Paired McNemar Tests (Bonferroni α = 0.00625)

| Model | Comparison | Acc A vs. B | Diff (pp) | `p`-value | Sig.? |
|---|---|---:|---:|---:|---|
| `Qwen3-4B` | `E-free` vs `D-free` | 91.7% vs 82.3% | +9.3 | `8.36 × 10^-6` | Yes |
| `Qwen3-4B` | `D-free` vs `R-free` | 82.3% vs 26.7% | +55.7 | `7.63 × 10^-43` | Yes |
| `Qwen3-4B` | `D-en` vs `D-mr` | 81.7% vs 69.7% | +12.0 | `1.01 × 10^-5` | Yes |
| `Qwen3-4B` | `R-en` vs `R-mr` | 27.7% vs 17.0% | +10.7 | `1.01 × 10^-4` | Yes |
| `Qwen3.5-4B` | `E-free` vs `D-free` | 66.0% vs 78.0% | −12.0 | `1.07 × 10^-4` | Yes |
| `Qwen3.5-4B` | `D-free` vs `R-free` | 78.0% vs 18.7% | +59.3 | `5.43 × 10^-51` | Yes |
| `Qwen3.5-4B` | `D-en` vs `D-mr` | 82.7% vs 78.7% | +4.0 | `0.111` | No |
| `Qwen3.5-4B` | `R-en` vs `R-mr` | 25.7% vs 29.0% | −3.3 | `0.253` | No |

*(Note: Comparing accuracy of English-reasoned vs. Marathi-reasoned traces within `D-free` is correlational; only the forced pairs `D-en` vs. `D-mr` and `R-en` vs. `R-mr` isolate the causal effect of reasoning-language prompting.)*

### 4.4 Thinking-Language Distribution (MeLID, 0.60 threshold)

| Model | Cond. | Dominant (`en` / `mr` / `mixed` / `rmr`) | Mean EN | Mean Deva | Mean Roman-MR |
|---|---|---|---:|---:|---:|
| `Qwen3-4B` | `E-free` | 300 / 0 / 0 / 0 | 99.9% | 0.0% | 0.1% |
| `Qwen3-4B` | `D-free` | 300 / 0 / 0 / 0 | 97.6% | 2.2% | 0.3% |
| `Qwen3-4B` | `D-en` | 300 / 0 / 0 / 0 | 98.6% | 1.1% | 0.3% |
| `Qwen3-4B` | `D-mr` | 0 / 300 / 0 / 0 | 0.1% | 99.9% | 0.0% |
| `Qwen3-4B` | `R-free` | 300 / 0 / 0 / 0 | 90.3% | 0.0% | 9.7% |
| `Qwen3-4B` | `R-en` | 300 / 0 / 0 / 0 | 90.6% | 0.0% | 9.4% |
| `Qwen3-4B` | `R-mr` | 0 / 300 / 0 / 0 | 0.2% | 99.3% | 0.6% |
| `Qwen3.5-4B` | `E-free` | 300 / 0 / 0 / 0 | 99.7% | 0.0% | 0.3% |
| `Qwen3.5-4B` | `D-free` | 300 / 0 / 0 / 0 | **84.8%** | **13.3%** | 1.9% |
| `Qwen3.5-4B` | `D-en` | 300 / 0 / 0 / 0 | 95.1% | 4.5% | 0.5% |
| `Qwen3.5-4B` | `D-mr` | 0 / 299 / 1 / 0 | 3.8% | 96.0% | 0.2% |
| `Qwen3.5-4B` | `R-free` | 298 / 0 / 2 / 0 | 84.6% | 0.3% | **15.1%** |
| `Qwen3.5-4B` | `R-en` | 298 / 0 / 1 / 1 | 88.0% | 0.2% | 11.9% |
| `Qwen3.5-4B` | `R-mr` | 2 / 286 / 10 / 2 | 6.1% | 87.7% | 6.2% |

Critically, *English-dominant* (≥60% word share) does **not** mean *entirely English*: `Qwen3.5-4B D-free` produced 300/300 English-dominant traces, yet its mean English share was **84.8%** (with **13.3% Devanagari** and **1.9% Roman Marathi** mixed or quoted inside).

### 4.5 Hypothesis Verdicts
- **H1 (`EN > Deva MR > Roman MR`):** Supported on `Qwen3-4B`; **mixed / not straightforwardly supported** on `Qwen3.5-4B` under the primary metric (`E-free` 66.0% < `D-free` 78.0% due to truncation), though finished-only accuracy reverses the English-Devanagari order (99.0% vs. 94.0%) and `Deva >> Roman` holds strongly on both models.
- **H2 (Free choice = English):** **Supported** in the *English-dominant (≥60%)* sense on both models (`D-free` 300/300 English-dominant on both), noting non-English shares (13.3% Devanagari in `Qwen3.5-4B D-free`; 9.7%–15.1% Roman Marathi in `R-free`).
- **H3 (Forcing Marathi hurts):** **Supported** on `Qwen3-4B` (`−12.0 pp` Deva, `−10.7 pp` Roman, both significant); **unclear / not statistically significant** on `Qwen3.5-4B` (`p = 0.111`, `p = 0.253`).
- **H4 (Hindi leakage in Marathi):** **Supported** as subtle lexical/grammatical mixing (`marathi_with_hindi_mix`), not pure Hindi, with sharp reduction in `D-mr` from `Qwen3-4B` (**55/300 = 18.3%**) to `Qwen3.5-4B` (**3/300 = 1.0%**).

---

## 5. Error Analysis and Validation

### 5.1 Manual Error Classification (`Qwen3-4B`, 40 failures: `E-free` right, `D-free`/`D-mr` wrong)

| Error type | `D-free` (20) | `D-mr` (20) | Total (40) | Share |
|---|---:|---:|---:|---:|
| Cut off | 8 | 8 | **16** | 40.0% |
| Misread the question | 10 | 4 | **14** | 35.0% |
| Wrong plan | **0** | **7** | **7** | 17.5% |
| Arithmetic slip | 1 | 0 | **1** | 2.5% |
| Bad translation (`id=85`) | 1 | 0 | **1** | 2.5% |
| Answer inconsistency\* (`id=127`) | 0 | 1 | **1** | 2.5% |

*\*Originally tagged "scorer mistake": in `D-mr id=127`, the model computed `410` in thinking but placed `820` in `\boxed{}`. `score.py` extracted `820` faithfully—a model self-contradiction rather than a regex bug.*

`Wrong plan` errors jumped from **0/20** in `D-free` to **7/20** in `D-mr` (e.g., `id=6`, subtracting row counts from 76 stars), directly illuminating why forcing Marathi lowered `Qwen3-4B`'s accuracy by 12.0 pp.

### 5.2 Hindi Check (H4, 10 high-marker Devanagari traces)
All **10/10** inspected high-marker traces (selected from the highest `hindi_markers` counts across both models) were **`marathi_with_hindi_mix`**, never pure Hindi. *(Because these 10 were intentionally drawn from high-marker traces, 10/10 does not estimate prevalence across all outputs; the full-dataset `HI > 0` counts are in Table 4.1.)*

| Phrase | English gloss | Marathi equivalent | Observed in |
|---|---|---|---|
| `कुल वजन` | total weight | `एकूण वजन` | `Qwen3-4B D-mr id=44`, `R-mr id=279` |
| `कुल वेळ` | total time | `एकूण वेळ` | `Qwen3-4B D-mr id=161`, `Qwen3.5-4B D-mr id=45` |
| `कुल पैसे` | total money | `एकूण पैसे` | `Qwen3.5-4B R-mr id=239` |
| `कितने` | how many | `किती` | `Qwen3.5-4B D-mr id=3` |

### 5.3 Qualitative Examples from Pilot & Hand-Labeling Notes
- **`R-free id=1` & `id=6`:** `Qwen3-4B` literally wrote **`"The question is in Hindi"`** when given Roman Marathi.
- **`R-free id=1` (data → error link):** `mr_roman` mistransliterated *kalingad* (watermelon) as `kalinda`, and the model hallucinated cotton/`khadi`.
- **`D-en id=1`:** Mistranslated *कलिंगड* (watermelon) as **`"kangaroos"`**.
- **`R-mr id=5`:** Mistranslated *sugar cubes* as **`"साखरेचे कबड्डी"`** (*sugar kabaddi*).
- **`D-mr id=1`:** Infinite repetition loop (`'ाल निकाल निकाल निकाल ...'`).

### 5.4 Translation Verification and MeLID Validation
- **Translation verification (targeted, not all 300):** Inspecting `id` 0–9 plus 40 failed traces revealed 2 minor Devanagari grammar slips (`id=5, 7`), **1 math-changing Devanagari error** (`id=85`: EN *"5 fewer than 3 times as many"* → MR *"3 times fewer"*), and **5 Roman-Marathi transliteration issues** (`id=1` `kalinda`, `id=2` `prayaas` "effort" vs. `pravaas` "travel", `id=5` `ghaadyaanna`/`ghutte`, `id=7` `sarajachya`/`dekarun`, `id=8` inconsistent names).
- **MeLID validation (30 pilot traces):** Raw agreement at `0.60` was **23/30 (76.7%)**—**23/23 (100%)** on pure English and Marathi traces, and **7 disagreements** where human labels from 500-character previews said `mixed` while full-trace MeLID returned `english` (estimating **83%–94% English** and **6%–17% Roman Marathi**).

---

## 6. Limitations

1. **Limited model coverage:** Only two 4B Qwen models were evaluated; results may not generalize to larger or Indic-specialized models.
2. **Single dataset and sample size:** Only 300 GSM8K-Indic problems were evaluated (`n = 300`).
3. **English prompt instructions:** Every condition used English task instructions, which may bias unconstrained reasoning toward English.
4. **Single sample per problem:** Each configuration ran once (`seed=0`), so run-to-run variance is unmeasured.
5. **Token-budget truncation:** `max_tokens=6144` heavily truncated `Qwen3.5-4B` (`E-free` 33.7%, `R-free` 70.3%), confounding accuracy with completion rate.
6. **Targeted translation audit:** Only 10 aligned triples plus 40 failures were manually inspected for translation errors, not all 300 items.
7. **MeLID validation granularity:** Human labels used 500-char previews while MeLID classified full traces.
8. **Marker-word Hindi detector:** Explicit lexical markers miss subtler morphological or syntactic Hindi interference.
9. **Error-analysis scope:** The 40 classified failures came solely from `Qwen3-4B`.

---

## 7. Conclusion and Next Steps

Across 4,200 responses from `Qwen3-4B` and `Qwen3.5-4B`, both models strongly preferred English-dominant reasoning traces when unconstrained, suffered catastrophic accuracy drops (>55 pp) when Marathi was written in Roman script rather than Devanagari, and exhibited subtle phrase-level Hindi mixing (falling from 18.3% to 1.0% of `D-mr` traces between Qwen3 and Qwen3.5). Forcing Marathi significantly hurt `Qwen3-4B` (driven by a jump in `Wrong plan` errors from 0/20 to 7/20), while `Qwen3.5-4B` showed no significant forced-language penalty but suffered severe token-cap truncation—highlighting why completion rate, script, and input translation quality must be separated in multilingual reasoning evaluations.

**Next steps:** (1) Re-run high-truncation `Qwen3.5-4B` conditions with a larger token budget (`max_tokens=16384+`); (2) audit all 300 Marathi questions and standardize Roman-Marathi transliteration; (3) validate MeLID on full traces rather than previews; (4) extend error analysis to `Qwen3.5-4B`; (5) test Marathi task instructions, multi-seed variance, and Indian/larger models (e.g., `Sarvam-105B`, `Qwen3-8B`).
