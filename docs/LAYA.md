# Laya vs our FinBERT student (research, Dec 2026)

**Verdict: not useful for headline labelling as is.** On 1,000 headlines Laya agrees with our labels less often than simply answering "other" every time would, and it is about 100x slower on CPU. Not wired into the pipeline.

## What Laya is
- An open-source (Apache-2.0) "System One" decision model from Convai Innovations (`pip install laya`, weights at `huggingface.co/convaiinnovations/laya`). You send text plus typed questions (choice / score / ...), and in one forward pass it returns a choice, a probability per option, a conformal prediction set and an abstain flag. It does not generate text.
- `laya-serve` exposes the same `POST /v1/systemone` API as TypeSafe's Jev.
- **Self-hosted:** free, no account or key needed. Weights are about 1.8 GB.
- **Hosted (Laya Studio, laya.studio):** needs an account and API key. Billed at 1 credit per input token, with a 6k-token free tier. Prices not checked.
- laya.studio itself says it is weak on large label sets (Banking77: 0.425).

## Setup
- Script: `pipeline/research_laya.py`. Default model, CPU, 4 vCPU cloud container.
- Sample: 1,000 headlines drawn from `data/news_labeled_student.parquet` with seed 42.
- Input: `Company: <ticker>\nHeadline: <title>`.
- Questions: two choice questions. Category uses the 8 classes with definitions copied from the SYSTEM prompt in `notebooks/src/4_soft_distill.py`; sentiment uses -1/0/1.
- Laya ran uncalibrated: no temperature fitting, since that needs labelled data.

## Results (`models/research/laya_compare.json`)
| | Laya | Baseline |
|---|---|---|
| Category accuracy vs student | **0.398** | always "other": 0.566 |
| Category macro-F1 vs student | 0.220 | student vs teacher: 0.64 |
| Category acc. where student conf ≥ 0.9 (n=699) | 0.456 | |
| Sentiment accuracy vs student | **0.298** | always 0: 0.636 |
| Invalid / failed outputs | 0% | |
| Category abstain flag set | 100% | |
| Speed (same CPU) | 0.69 headlines/s (~1.4 s each) | FinBERT-size (BERT-base): 66/s; DistilBERT fallback: 114/s |
| Input tokens | ~340 per headline (mostly the schema) | |
| Cost per 1,000 | $0 self-hosted (CPU time ~24 min); ~340k credits hosted | |

Batching (`predict_batch`) gave no speed-up on CPU. FinBERT speed was timed with base `ProsusAI/finbert` (same architecture as the student, whose weights live on Kaggle), batch 64, max_length 64. Laya's published 33–40 ms per decision is on a T4 GPU, not CPU.

## Where it goes wrong
- **Calls too many headlines earnings:** 415/1000 vs 61 from the student (precision 0.11).
- **Almost never says product_market:** 2 vs 174.
- **Misses analyst and operations entirely:** 0% recall on each.
- **Leans positive on sentiment:** 746/1000 positive, vs 236 from the student. Most of our neutral headlines come back positive.
- **Abstains on every category answer:** the flag is set 100% of the time, so the model itself signals low confidence on this 8-way task.
- **Reasonable on two classes:** macro_sector precision 0.76, and other is roughly in line.

## Caveats
- The reference is our student, not human labels. The student is only 80% in agreement with the Qwen teacher.
- Calibration or fine-tuning (the docs mention a 4–5 h notebook on 2x T4) might help. That would just be another distillation project, though, and we already have one that works better.

Raw rows with Laya's per-class probabilities are in `data/csv/research_laya_vs_finbert.csv`.
