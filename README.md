# LLM Pretraining Data Quality & Mixture (Recipe) Ablation
### 大模型预训练数据质量评估与数据配比实验

A reproducible pipeline for the two decisions a pretraining-data engineer owns:
**how to clean a corpus** and **how to mix it**. It synthesises a mock corpus
across five domains, cleans it with six quality filters, deduplicates and
quality-tiers it, then runs a **data-mixture recipe ablation** scored on proxy
objectives.

**🔗 Live dashboard:** https://shuyanglovechocolate-ctrl.github.io/llm-pretrain-data-recipe/

> No model is trained. Recipes are compared on transparent **proxy objectives**
> (mixture alignment to a target, quality-token yield, corpus diversity), not on
> downstream loss. The whole pipeline is **standard-library only** and
> reproduces bit-for-bit for a fixed seed (dedup uses a stable hash, not the
> salted built-in `hash()`). Corpus is synthetic; tokens are a word-level proxy.

---

## Headline results (real run: 5,000 documents, `seed=42`)

| Metric | Value |
| --- | ---: |
| Documents | **5,000** across **5** domains |
| Kept after filtering + dedup | **4,079** (**81.6%**) |
| Quality tiers (kept) | high 1,424 · medium 1,657 · low 998 |
| Quality filters | **6** |
| Recipes compared | **5** |
| **Best recipe** | **`domain_target_quality`** |

**Rejections by filter:** near-duplicate 200, repetition 161, length 155,
quality-score 142, gibberish 136, symbol-ratio 127.

### Recipe ablation (proxy objectives)

| Recipe | Composite ↑ | mix_kl ↓ | quality ↑ | high-tier ↑ | diversity ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **domain_target_quality** | **1.987** | 0.0074 | 0.693 | 0.360 | 0.650 |
| domain_target | 1.976 | 0.0005 | 0.683 | 0.314 | 0.683 |
| quality_weighted | 1.924 | 0.0268 | 0.674 | 0.249 | 0.719 |
| cleaned | 1.900 | 0.0395 | 0.669 | 0.227 | 0.729 |
| raw_uniform | 1.867 | 0.0529 | 0.658 | 0.206 | 0.727 |

Cleaning lifts quality over the raw baseline; domain targeting drives the
sampled mixture to the objective (lowest `mix_kl`); combining targeting with
quality weighting wins overall. Full report:
[`reports/data_quality_recipe_report.md`](reports/data_quality_recipe_report.md).

---

## The six quality filters

| Filter | Check |
| --- | --- |
| **F1 length** | token count within `[15, 2000]` |
| **F2 repetition** | duplicate-line fraction and top-bigram fraction bounded |
| **F3 symbol-ratio** | non-alphanumeric character ratio bounded |
| **F4 gibberish** | fraction of vowel-less long tokens bounded |
| **F5 near-duplicate** | MinHash-signature dedup across the corpus |
| **F6 quality-score** | heuristic composite (diversity + non-repetition − boilerplate) ≥ threshold |

## The recipes

`raw_uniform` (baseline, includes junk) · `cleaned` · `quality_weighted`
(favour high-quality docs) · `domain_target` (match token mix to the target) ·
`domain_target_quality` (both).

Each samples a fixed **token budget** and is scored on `mix_kl` (KL to the
target mixture), `mean_quality`, `high_tier_frac` and `diversity`.

## Quickstart

```bash
git clone https://github.com/shuyanglovechocolate-ctrl/llm-pretrain-data-recipe
cd llm-pretrain-data-recipe

python -m src.pipeline --n 5000 --seed 42   # generate → filter → dedup → tier → ablation
python -m src.report                        # markdown report + docs/index.html dashboard
python tests/test_pipeline.py               # 13 tests, no pytest required
```

## Repository layout

```text
llm-pretrain-data-recipe/
├── src/
│   ├── schema.py     # domains, filter ids, doc record, target mixture, tiers
│   ├── generate.py   # synthesise 5-domain corpus + injected defects
│   ├── filters.py    # document signals + filters F1-F4, F6, quality score
│   ├── dedup.py      # F5 near-duplicate via MinHash (stable hashing)
│   ├── recipe.py     # data-mixture recipes + proxy-objective evaluation
│   ├── ablation.py   # run + rank recipes
│   ├── pipeline.py   # generate → filter → dedup → tier → ablation → stats
│   └── report.py     # markdown report + static dashboard
├── data/clean_corpus.jsonl
├── reports/          # data_quality_recipe_report.md, stats.json
├── docs/index.html   # self-contained dashboard (GitHub Pages)
└── tests/test_pipeline.py
```
