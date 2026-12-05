# Blindfold

**Before you trust a test score, see every path by which your test data reached your training data.**

> Built for the [Relate by Neo4j Hackathon](https://relate.devpost.com) (December 2026). Everything below is implemented and tested unless it is marked as planned.

## Use case

A held-out test set is supposed to be unseen. Often it is not. The same patient appears on both sides of the split, two rows are copies of each other, or a test row is linked to the training set through a chain of shared things. Kapoor and Narayanan found leakage of this kind in 294 papers across 17 scientific fields ([Patterns, 2023](https://pubmed.ncbi.nlm.nih.gov/37720327/)).

When each row describes a pair, such as a drug and the protein it binds, the problem gets worse, because a test pair can share its drug with one training pair and its protein with another. Park and Marcotte showed that such methods "tend to perform much better for test pairs that share components with a training set than for those that do not" ([Nature Methods, 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3531800/)).

Blindfold is for anyone who reports a held-out metric: data scientists, students, reviewers, and coding agents that train a model and report its score. It answers three questions about a split:

1. **Which test rows can reach the training set, and by which path?** (`blindfold audit`, `blindfold explain`)
2. **Which split would close every path?** (`blindfold fix`)
3. **Does the leak actually change the score?** (`blindfold evaluate`)

The third question matters because the answer is sometimes "hardly at all", and that is worth knowing too.

## How it uses Relate

**Mode.** Embedded, through the Relate Python API (`relate-db==1.5.0`), writing a single-file store (`.rl`).

**Why this mode.** The audit runs inside the same Python process (notebook, script or CI job) that makes the split, with no server to start. The result is one portable file that a reviewer can open with the `relate` CLI and that a coding agent can query.

**What the graph models.**

- `(:Row {id, split, label})`: one node per dataset row. The split is a property, not a node, so no node becomes a hub.
- `(:Entity {uid, kind, key})`: something rows belong to. It is either a value of an entity column (such as a patient number) or a `fingerprint` shared by rows whose feature values are identical.
- `(:Row)-[:BELONGS_TO]->(:Entity)`, plus `(:Row)-[:NEAR {similarity}]->(:Row)` for near-duplicates. The audit already follows `NEAR` edges, but no builder produces them yet (planned).
- `(:Dataset {...})`: build metadata, including the Blindfold and Relate versions.

**How the questions become graph queries.**

A direct leak is a test row that shares an entity with a training row:

```cypher
MATCH (t:Row {split: 'test'})-[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(:Row {split: 'train'})
RETURN DISTINCT e.kind AS kind, t.id AS id
```

A transitive leak reaches training only through other test rows (for example: test row, shared patient, test row, identical twin, training row). Blindfold finds every such row with a breadth-first search that starts from the whole training set and expands one hop at a time, in batches of 5,000 row ids:

```cypher
UNWIND $ids AS id
MATCH (:Row {id: id})-[:BELONGS_TO]->(:Entity)<-[:BELONGS_TO]-(b:Row)
RETURN DISTINCT b.id AS id
UNION
UNWIND $ids AS id
MATCH (:Row {id: id})-[:NEAR]-(b:Row)
RETURN DISTINCT b.id AS id
```

An explanation is the shortest path from a test row to any training row, across both kinds of link:

```cypher
MATCH p = ANY SHORTEST
  (t:Row {id: $id})-[:BELONGS_TO|NEAR]-{1,12}(:Row {split: 'train'})
RETURN [n IN nodes(p) | coalesce(n.id, n.uid)] AS chain
```

The fix reads every `BELONGS_TO` and `NEAR` link, groups rows into connected components, and moves whole components into the test set until it holds the requested share. No component is divided, so no path can join a test row to a training row. `fix` then checks this by re-running the audit on a copy of the store.

## Setup and run

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No API keys are needed.

```bash
git clone https://github.com/Funkey08/Blindfold.git
cd Blindfold
uv sync
uv run blindfold build diabetes      # downloads UCI Diabetes 130-US (3 MB, SHA-256 checked); about 45 s
uv run blindfold audit               # about 11 s
uv run blindfold explain 676422      # a test encounter that leaks through its patient
uv run blindfold fix --out build/leak_free_split.csv
uv run blindfold evaluate diabetes   # 5 seeds, about 5 minutes
uv run pytest                        # 50 tests
```

What you should see (abridged):

```text
$ uv run blindfold build diabetes
Built data/diabetes/blindfold.rl: 101766 rows (20354 test); entities: 71518 patient_nbr, 2 fingerprint

$ uv run blindfold audit
Blindfold audit: diabetes (data/diabetes/blindfold.rl)
  leaking: 8462 of 20354 test rows (41.6%) can reach the training set
    direct, through a shared patient_nbr: 8462
    transitive, only through other test rows: 0
  clean: 11892 test rows have no path to the training set

$ uv run blindfold explain 676422
1 link(s): row 676422 (test) -> patient_nbr 63754317 -> row 6582546 (train)

$ uv run blindfold fix --out build/leak_free_split.csv
Wrote build/leak_free_split.csv: 20353 of 101766 rows in test, whole groups only
Verified on a copy: 0 test rows can reach the training set

$ uv run blindfold evaluate diabetes
Blindfold evaluation: diabetes, 5 seed(s), gradient boosting (max_iter 300, learning_rate 0.05)
  random row split    AUC 0.676 ± 0.005   what train_test_split reports
    test rows with a path to training (41.7%)  AUC 0.575 ± 0.004
    test rows with no path to training        AUC 0.697 ± 0.005
  leak-free split     AUC 0.671 ± 0.005   whole connected groups on one side
  inflation           +0.004 (range -0.001 to +0.013 across seeds)
Wrote results/diabetes.json
```

`audit --json` prints a machine-readable report, and `audit --fail-on-leak` exits with status 1 when any test row leaks, so a CI job can block a leaky split.

**Your own data.** Any CSV with one id column and one or more entity columns works:

```bash
uv run blindfold build csv my_data.csv --id row_id --entity patient_id --entity device_id \
    --label outcome --split-column split --out data/mine/blindfold.rl
uv run blindfold audit --store data/mine/blindfold.rl
```

Without `--split-column`, Blindfold audits the random 80/20 split that scikit-learn's `train_test_split` would make.

## Results on UCI Diabetes 130-US

All numbers come from `uv run blindfold evaluate diabetes` (5 seeds, gradient boosting, 80/20 splits) and are saved, seed by seed, in `results/diabetes.json`.

**The leak is large.** Under a random 80/20 split, 41.7% of test encounters (mean over 5 seeds) belong to a patient who also has encounters in the training set. Every one of these leaks is direct: the dataset has one entity kind, so no path is longer than one hop.

**It barely moves the score.**

| Split | Test AUC, mean ± sd over 5 seeds |
|---|---|
| Random row split (`train_test_split`) | 0.676 ± 0.005 |
| Leak-free split (whole patients on one side) | 0.671 ± 0.005 |
| Difference (inflation) | +0.004 ± 0.006, from -0.001 to +0.013 |

The difference is smaller than the variation between seeds. For this task and this model, the shared patients do not make the reported AUC meaningfully better than an honest one. The model never sees the patient number, so it can only profit from a shared patient through features that repeat across that patient's encounters, and here that appears to buy very little.

**Subgroups mislead.** Within the random split, leaked test rows score much lower than clean ones (AUC 0.575 against 0.697). This is case mix, not leakage working in reverse. On seed 0, the leaked rows come from patients with 3.9 encounters on average (against 1.1), and they are readmitted within 30 days four times as often (19.6% against 4.9%). Subgroups made of different patients cannot measure inflation, which is why `evaluate` compares whole splits.

**What this means.** A leak that a graph can see is not always a leak that inflates a score, so Blindfold measures the effect instead of assuming it. Leaks do inflate scores badly when rows link several entities, such as drug and protein pairs, and that case comes next (see Planned).

## Where the data lives

| Path | What | In git |
|---|---|---|
| `data/raw/diabetes/diabetic_data.csv` | the UCI download, re-fetched and checksum-verified by `build` | no |
| `data/diabetes/blindfold.rl` | the Relate audit store | not yet: a compacted store will be committed once the graph model is final |
| `results/diabetes.json` | evaluation results: every seed and every metric, with versions and model settings | yes |
| `build/` | scratch outputs such as the leak-free split CSV | no |

## Planned

- **Pair-input data.** Drug and kinase binding (DAVIS), where every row links two entities and leaks chain across both. In a scratch run, a model that only knows the two IDs scored AUC 0.84 to 0.87 on a random split and 0.50 when neither ID had been seen in training.
- **Near-duplicates from Relate vector search**, on a dataset where near-duplicates are real.
- **An MCP server and agent skill**, so a coding agent can audit its own split before it reports a score.
- **A browser explorer** that replays a store export with Relate's WASM build.

## Data and licence

The demo dataset is [UCI Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (Strack et al., 2014), released under CC BY 4.0. Blindfold drops the demographic columns (race, gender, age), weight and payer code before building the graph.

Blindfold's code is released under the MIT licence (see `LICENSE`).

## Disclosures

- **New project.** Blindfold was started on December 4, 2026, during the contest period. No earlier code is reused.
- **AI use.** The code and documentation are written with AI assistance (Anthropic Claude through the Hermes agent), directed and reviewed by the author.
