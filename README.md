# Amazon Business Entity Resolution

Matching the same business across three messy data sources, at scale, on a laptop-class machine.

![macro F0.5](https://img.shields.io/badge/macro%20F0.5-0.96-brightgreen)
![leaderboard](https://img.shields.io/badge/leaderboard-rank%20341%20%2F%209%2C000%2B-blue)
![hardware](https://img.shields.io/badge/hardware-CPU%20only-lightgrey)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Business records are rarely clean. The same company might appear as `राम मार्केटिंग प्राइवेट लिमिटेड` in one file, `Ram Marketing Pvt Ltd` in another, and with a completely different address in a third. This project takes three such sources and, for every business in the first, finds every record in the other two that describes the same company.

It was built for **ML Challenge 2026 – Business Entity Resolution** and scored **0.96 macro F0.5 on the public leaderboard, ranking 341 out of 9,000+ teams** with the final model (v3.2). View the [full Kaggle run](https://www.kaggle.com/code/tanweerahmad04/notebook02e3b90c22/notebook).

| At a glance | |
|---|---|
| Test entities searched | 1,732,544 Source 1 businesses against 9.97M Source 2/3 records |
| Candidate pairs scored | 92.1M after blocking, down from 17.27 trillion possible test pairs |
| Predicted links | 5.34M (3.08 per business; 7.0% left unmatched) |
| Holdout metrics (20k unseen businesses) | F0.5 **0.954** · precision 0.980 · recall 0.898 |
| Runtime | ~3 h on a 4-CPU Kaggle machine, no GPU |

---

## Contents

- [The problem](#the-problem)
- [What the data told us](#what-the-data-told-us)
- [How it works](#how-it-works)
- [Results](#results)
- [Version history](#version-history)
- [Repository layout](#repository-layout)
- [Running it yourself](#running-it-yourself)
- [Limitations and next steps](#limitations-and-next-steps)
- [License](#license)

---

## The problem

**The input** is three tab-separated files, each with `entity_id`, `business_name`, `business_address`, and `country`.

- **Train:** 2.2M Source 1 records against 10.3M Source 2/3 records, with ground-truth labels.
- **Test:** 1.73M Source 1 records against 9.97M Source 2/3 records, with no labels.

**The task** is to output, for each Source 1 entity, every matching Source 2/3 id. A business can have no match, one match, or many — up to 11 in the training data.

**The metric** is macro F0.5 per Source 1 entity, which gives more weight to precision than recall. A business with no true match (a *singleton*) only scores a perfect 1 if you predict nothing for it, so guessing is punished.

**What makes it hard:**

- Names appear in Devanagari as well as Latin script (`राम मार्केटिंग प्राइवेट लिमिटेड` ↔ `Ram Marketing Pvt Ltd`).
- Text is noisy in every way imaginable: typos (`COIMATORE`), junk prefixes (`-- `, `<< `), domains used as names, and dozens of legal-suffix variants.
- Addresses get reordered, abbreviated, or dropped entirely, and house numbers lose digits.
- The test set introduces **France** — a country that never appears in training and makes up 15% of the test data.
- The test pool is **23% denser** than training (5.75 vs 4.68 Source 2/3 records per Source 1 record), so there are more near-duplicates to trip over.

## What the data told us

A few findings from exploration shaped almost every design decision that followed. The full trail is in [`docs/running_log.md`](docs/running_log.md).

- **Country narrows the search.** All 153,075 sampled true pairs were within the same country, so we search each country separately.
- **The relationship is strictly many-to-one.** Each Source 2/3 record belongs to at most one Source 1 entity, which turns final assignment into a clean tie-break.
- **Most businesses do have matches.** Only 5.58% of training businesses are singletons. Businesses with matches average 3.67 links, or 3.46 when we include singletons.
- **Names and addresses are the strongest search keys.** A shared address token covers 95.6% of sampled true pairs and a shared name token covers 85.8%. Only 5% share a postal code, so we use it as a feature when available.

## How it works

```mermaid
flowchart LR
    A[Raw TSVs<br/>S1 · S2 · S3] --> B[Multi-view preprocessing<br/>original script · Latin · core name<br/>compact · legal form · numbers · units]
    B --> C{Split by country<br/>open set of labels}
    C --> D[Blocking<br/>TF-IDF name + address scores<br/>top-50 ∪ name-only top-10]
    D --> E[55 pairwise features<br/>string similarity · house numbers<br/>legal forms · blocking scores]
    E --> F[LightGBM matcher<br/>trained at test-like density]
    F --> G[Decision<br/>p ≥ 0.75 · many-to-one<br/>≤ 15 per entity]
    G --> H[matching_results.tsv<br/>candidate_pairs.tsv]
```

### 1. Preprocessing — keep everything, derive many views

Raw text is never overwritten. Instead, each field is expanded into several derived views so the model can compare records at different levels of strictness:

- original script (NFC), preserving Devanagari and accents;
- a Latin transliteration with accents folded;
- a *core* name with legal suffixes stripped, and a *compact* (spaceless) variant;
- legal form, aliases (`d/b/a`), and initials;
- house number, postal code, unit, and the number of address components;
- flags for missing addresses and mixed scripts.

Four optional cleanup rules were each tested against validation F0.5 and **none earned its place** — encoding repair, placeholder removal, state expansion, and street abbreviations all moved the score by less than noise (see [`results/switch_gate.csv`](results/switch_gate.csv)). A fifth candidate, an alternative Devanagari transliteration scheme, was also left off.

### 2. Blocking — shrink 17.27 trillion test pairs to 92 million

Comparing every pair is impossible, so blocking picks a shortlist of candidates per entity, working within each country:

- Build TF-IDF vectors for names and addresses. Normalise the candidate vectors, compute dot products with the query vectors, and blend the two scores 50/50.
- Keep the top 50, plus a name-only top 10. That second channel is what rescues records with empty or garbled addresses.
- Tokens appearing in more than 0.5% of a country's pool are dropped as blocking keys — they're too common to be discriminating.

Implemented with `sparse_dot_topn`, this keeps **94% of true pairs on full-pool validation** while surfacing only about 53 candidates per entity.

### 3. Features — 55 signals per candidate pair

Each surviving pair is described by 55 features:

- rapidfuzz string scores (ratio, token set/sort, partial, Jaro–Winkler) across several name and address views;
- legal-form agreement or conflict; alias and initials matches;
- number, postal, and unit agreement;
- script flags and token counts;
- **house-number features** — equality, absolute and relative difference, digit edit distance, and truncation;
- the blocking score, rank, and gaps to the best candidate.

### 4. Matcher — LightGBM trained at test-like density

A binary LightGBM classifier (127 leaves, learning rate 0.08, up to 1,000 rounds with early stopping) is trained on 10.6M candidate pairs drawn from 200k training entities.

**Density matching** gives the model a more realistic set of distractors. The test pool has 5.75 records per reference business, compared with 4.68 in training. We sampled unlabeled Source 2/3 records from the test pool and added 1.01M for India and 1.43M for the US to the training pool. Their IDs are absent from the training answer lists, so the pipeline treats them as negatives for training queries. This step uses test inputs without accessing hidden test labels.

### 5. Decision — precision first

- Accept pairs with probability ≥ 0.75, a threshold selected on validation using F0.5 weighted by the India and US test mix.
- Enforce the many-to-one rule: each Source 2/3 record goes to whichever Source 1 entity scored it highest.
- Cap each entity at 15 matches.
- **Country is never a model feature**, so France — and any other unseen label — flows through the exact same logic as everything else.

## Results

Each evaluation below uses 20,000 Source 1 entities. The holdout queries were excluded from model fitting. Mean precision and recall are calculated over entities with at least one true match ([`results/validation_metrics.csv`](results/validation_metrics.csv)).

| Evaluation | F0.5 | India | US | Precision | Recall | Singleton acc. |
|---|--:|--:|--:|--:|--:|--:|
| Mini-world (small pool) | 0.976 | 0.966 | 0.983 | 0.988 | 0.951 | 0.970 |
| Full pool, test-like density — validation | 0.953 | 0.935 | 0.964 | 0.978 | 0.898 | 0.943 |
| Full pool, test-like density — **holdout** | **0.954** | 0.933 | 0.968 | 0.980 | 0.898 | 0.957 |

A few things worth calling out:

- **The threshold choice is robust.** The holdout F0.5 curve is essentially flat between 0.70 and 0.80 (0.954 → 0.953), so we aren't balanced on a knife's edge ([`results/holdout_threshold_curve.csv`](results/holdout_threshold_curve.csv)).
- **Blocking sets a ceiling.** On the holdout, blocking retained 93.97% of true pairs. A perfect matcher on that shortlist would score 0.9777. That leaves a gap of 0.0223 from blocking and another 0.0236 from scoring and assignment ([blocking results](results/blocking_recall.csv)).
- **Transfer to unseen countries holds up.** Leave-one-country-out (a stand-in for France) drops US→India to 0.926 from 0.966, and India→US to 0.969 from 0.983 ([`results/leave_one_country_out.csv`](results/leave_one_country_out.csv)).
- **One feature dominates.** By gain, the top features are `rank` (56%), `num_tset`, `n_compact_ratio`, `blk`, `a_tset`, `n_latin_ratio`, and `n_core_partial`, along with the house-number features `hn_absdiff`, `hn_eq`, and `hn_trunc` ([`results/feature_importance_gain.csv`](results/feature_importance_gain.csv)).

**On the full test set** ([`results/test_per_country.csv`](results/test_per_country.csv)):

| Country | Test entities | Source 2/3 pool | Candidate pairs | Matches / entity | Minutes |
|---|--:|--:|--:|--:|--:|
| France | 259,452 | 1,434,993 | 14.0M | 2.90 | 15 |
| India | 809,986 | 4,717,565 | 44.0M | 3.04 | 72 |
| US | 663,106 | 3,817,031 | 34.1M | 3.21 | 50 |

The [saved run log](results/results_v3_2.json) records a pass from the official validator.

## Version history

The notebooks for each stage live in [`experiments/`](experiments/README.md).

| Version | Change | Public LB |
|---|---|--:|
| v2 | Multi-view preprocessing, TF-IDF blocking, 49 features, LightGBM | 0.933 |
| v3 | + density matching, house-number features, 4 name/address frequency features, 200k training entities | 0.929 |
| v3.1 | Country treated as an open set of labels (no hard-coded US/India); predictions unchanged from v3 | — |
| **v3.2** | **Frequency features removed** (55 features) | **0.96** |

### The v3 mystery — and how removing features won

v3 added several improvements yet *dropped* on the leaderboard, which was the most instructive moment of the project.

We traced the regression to four features measuring how often a name or address appeared per 100,000 records. For a name that appears once, halving the population doubles the rate. The US reference list shrank from 1.32M businesses in training to 663k in test, so even a unique name could cross a decision threshold simply because the list was smaller.

The holdout used the same population for those counts as training, so it missed this shift. In v3.2 we removed the four frequency features, kept density matching and the house-number features, and reached 0.96 on the public leaderboard.

## Repository layout

```
notebooks/er_pipeline_v3_2.ipynb   final pipeline (Colab or Kaggle) — the run that scored 0.96
src/er_pipeline_v3_2.py            plain-Python export of the notebook, for reading on GitHub
models/matcher_lgb.txt             trained LightGBM matcher (55 features, see models/README.md)
results/                           results_v3_2.json (full run log) + the CSV tables cited above
experiments/                       v2, v3 (+ its results.json and a re-threshold cell), v3.1
docs/running_log.md                the analysis log: exploration → design decisions → every run and its reading
docs/EDA_Report_Business_Entity_Resolution.docx
```

## Running it yourself

The competition data is **not** included here — you'll need it from the organisers first.

1. Open the [v3.2 notebook](notebooks/er_pipeline_v3_2.ipynb) on Kaggle or Colab.
2. Build the *mini-world* folder: `train/` and `val/` Source 1 files, a shared Source 2/3 pool, ground truth, and `splits_v1.tsv`. This is the fast-iteration and validation split described in [`docs/running_log.md`](docs/running_log.md) (Part 3).
3. **On Kaggle:** attach the challenge folder and the mini-world as Datasets, turn Internet on (for `pip install`), and use **Save & Run All**. **On Colab:** paste the two Drive folder links into the config cell instead.
4. Phase A (mini-world) takes about 7 minutes. Phase B trains the final model (~33 minutes), scores the test set country by country (~2.4 hours), and writes `matching_results.tsv`, `candidate_pairs.tsv`, `results.json`, and one file per extra threshold.

**Requirements:** Python 3.10+, plus `pandas`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `rapidfuzz`, `sparse_dot_topn`, `unidecode`, `indic-transliteration`, and `ftfy` (see [`requirements.txt`](requirements.txt)). CPU only — no GPU needed.

## Limitations and next steps

- **Recall is the weaker side** (0.90 against 0.98 precision). The two most common misses are true matches whose address is empty *and* whose name differs (a DBA name, or a translation into another script), and house numbers with dropped digits that the model still rejects.
- **Cross-script names** (Devanagari ↔ Latin) are the largest known gap. A learned transliteration model, or a small multilingual character model, is the most promising next lever.
- **France has no labels.** The model predicted 2.90 links per entity in France, compared with 3.04 in India and 3.21 in the US. These counts describe prediction volume. We use leave-one-country-out tests to study transfer, but the actual French F0.5 is unknown.

## License

The code in this repository is released under the [MIT License](LICENSE). The challenge data belongs to the competition organisers and is not redistributed here.
