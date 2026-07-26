# Pretraining Data Quality & Mixture Report

*Real run — 5000 documents, seed=42, token proxy = whitespace-word. Reproduce with* `python -m src.pipeline --n 5000 --seed 42`.

## Cleaning

- Documents: **5,000**
- Kept after filtering + dedup: **4,079** (81.6%)

| Filter | Rejected |
| --- | ---: |
| Near-duplicate filter | 200 |
| Repetition filter | 161 |
| Length filter | 155 |
| Quality-score filter | 142 |
| Gibberish filter | 136 |
| Symbol-ratio filter | 127 |

## Quality tiers (kept corpus)

| Tier | Documents |
| --- | ---: |
| high | 1,424 |
| medium | 1,657 |
| low | 998 |

## Domain mixture (token share)

| Domain | Raw | Kept | Target |
| --- | ---: | ---: | ---: |
| Code | 29.6% | 29.8% | 20.0% |
| Math | 15.6% | 16.0% | 15.0% |
| Reasoning | 18.0% | 17.3% | 20.0% |
| Long-form QA | 21.1% | 22.4% | 20.0% |
| General knowledge | 15.6% | 14.5% | 25.0% |

## Recipe ablation (proxy objectives)

Best recipe: **domain_target_quality**. `mix_kl` = KL(sampled mix ‖ target), lower is better; `quality`/`high-tier`/`diversity` higher is better.

| Recipe | Composite | mix_kl | quality | high-tier | diversity |
| --- | ---: | ---: | ---: | ---: | ---: |
| domain_target_quality | 1.987 | 0.0074 | 0.694 | 0.360 | 0.650 |
| domain_target | 1.976 | 0.0005 | 0.683 | 0.314 | 0.683 |
| quality_weighted | 1.924 | 0.0268 | 0.674 | 0.249 | 0.719 |
| cleaned | 1.901 | 0.0395 | 0.669 | 0.227 | 0.729 |
| raw_uniform | 1.867 | 0.0529 | 0.657 | 0.206 | 0.727 |
