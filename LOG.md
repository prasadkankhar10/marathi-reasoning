# Research Log (`LOG.md`)

5 lines a day: what you did, what broke, what you learned.

## Day 1
- Set up repository structure, core scripts (`src/`), unit tests (`tests/test_score.py`, 10/10 passing), and Kaggle notebook (`notebooks/run_marathi_reasoning.ipynb`).
- Built `data/problems_300.jsonl` (`seed=42`) from `sarvamai/gsm8k-indic` (`test` split): `mr` has 1,319 rows, `mr_roman` has 1,310 rows, and 1,310 matched on `original_question`. Matching on row index would silently misalign problems after any missing row.
- Checked `answer` field: it is a full GSM8K solution ending in `#### <number>`, handled by `gold_number()` in `src/score.py`.
- Inspected 10 aligned pairs (`id` 0–9): all 10 preserve the numbers/math, but `mr_deva` has minor awkwardness/grammar slips (`id` 5, 7) and `mr_roman` has transliteration errors including a wrong word (`id` 2: `prayaas` instead of `pravaas`), `kalinda` (`id` 1), `sarajachya`/`dekarun` (`id` 7), and inconsistent names (`id` 8: `Louslees`/`Lewis-ne`/`Chris-laa`/`Kris ne`).
- Next: upload `notebooks/run_marathi_reasoning.ipynb` to Kaggle (`GPU T4 x2`, `HF_TOKEN` secret) and run the 20-problem pilot.
