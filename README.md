# Do Reasoning Models Think in Marathi?

Controlled experiment measuring which language open reasoning models (`Qwen/Qwen3-4B` and `Qwen/Qwen3.5-4B` / `Qwen/Qwen3-8B`) use when solving GSM8K-Indic math problems written in English, Devanagari Marathi, and Roman-script Marathi, and how reasoning language affects accuracy.

## Folder Structure

```text
marathi-reasoning/
├── data/
│   └── problems_300.jsonl      # 300 aligned EN / mr / mr_roman problems (Step 1)
├── src/
│   ├── build_dataset.py        # Builds data/problems_300.jsonl (Step 1)
│   ├── prompts.py              # Builds the 7 conditions + thinking prefills (Step 3)
│   ├── run_model.py            # Resumable vLLM runner for GPU T4 x2 (Steps 2 & 6)
│   ├── score.py                # Answer extraction & scoring (Step 4)
│   ├── langid.py               # MeLID-RoBERTa + Hindi/Marathi markers (Step 5)
│   └── analyse.py              # Stats, Wilson CIs, McNemar tests, charts (Step 7)
├── tests/
│   └── test_score.py           # Unit tests for src/score.py
├── outputs/
│   ├── <model>/<condition>.jsonl
│   └── all_scored.csv
├── report/
│   └── figures/
├── LOG.md
└── requirements.txt
```

## How to Reproduce (under 10 steps)

1. Install dependencies: `pip install -r requirements.txt` (on Kaggle, enable `GPU T4 x2`, turn Internet on, and store your Hugging Face read token in a Kaggle secret named `HF_TOKEN`).
2. Build the 300 aligned problems: `python src/build_dataset.py`
3. Verify the scorer tests pass: `python -m unittest discover -s tests -v`
4. Run a 20-problem pilot on Model 1: `python src/run_model.py --model Qwen/Qwen3-4B --model-name qwen3-4b --pilot`
5. Hand-check 10 pilot outputs against `src/score.py` and validate `src/langid.py` on 30 hand-labelled pilot traces.
6. Run full Model 1 (2,100 outputs): `python src/run_model.py --model Qwen/Qwen3-4B --model-name qwen3-4b`
7. Restart your GPU session, then run full Model 2 (e.g., `Qwen/Qwen3.5-4B` or fallback `Qwen/Qwen3-8B`): `python src/run_model.py --model <MODEL_2> --model-name <SHORT_NAME>`
8. Score all outputs, run statistics (Wilson 95% CIs + Bonferroni-corrected exact McNemar tests), and generate charts: `python src/analyse.py`

## Experimental Conditions

| Condition | Question script/language | Reasoning instruction & prefill |
|---|---|---|
| `E-free` | English | None (baseline) |
| `D-free` | Marathi (Devanagari) | None |
| `D-en` | Marathi (Devanagari) | Forced English |
| `D-mr` | Marathi (Devanagari) | Forced Marathi (Devanagari) |
| `R-free` | Marathi (Roman) | None |
| `R-en` | Marathi (Roman) | Forced English |
| `R-mr` | Marathi (Roman) | Forced Marathi (Devanagari) |

## Ground Rules & Disclosure

- Never edit raw files under `outputs/` or `outputs/all_scored.csv` by hand.
- Tokens and API keys must stay in Kaggle secrets or local environment variables—never in code or Git.
- **AI assistant disclosure:** Initial repository scaffolding and starter scripts (`src/`, `tests/test_score.py`, `README.md`, `requirements.txt`, `LOG.md`) were generated with assistance from an AI coding assistant based on the assignment PDF. Review, test, and understand every line before running checkpoints.
