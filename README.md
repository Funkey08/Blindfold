# Blindfold

**Before you trust a test score, see every path by which your test data reached your training data.**

Blindfold puts a dataset's rows and the things they belong to (patients, drugs, proteins, exact copies) into an embedded [Relate](https://github.com/relatedb/relate) graph. It finds every test row that can reach the training set, explains each one as a path, writes a split that closes every path, and measures how much the leak changed the score.

**See it without installing anything:** the [two-minute demo video](https://funkey08.github.io/Blindfold/demo.mp4) and the [interactive leak graphs](https://funkey08.github.io/Blindfold/), drawn with Relate's neo4j-viz helper.

> Built for the [Relate by Neo4j Hackathon](https://relate.devpost.com) (December 2026). Everything below is implemented and tested unless it is marked as planned.

## The finding in one table

In the DAVIS binding data, 68 kinase inhibitors were each measured against 379 kinases. Under a random 80/20 split, **every** test pair shares both its drug and its kinase with the training set:

| Model, 5 seeds | Random split AUC | Leak-free split AUC | Inflation |
|---|---|---|---|
| Knows only the drug and kinase IDs | 0.869 ± 0.008 | 0.500 ± 0.000 | +0.369 |
| Gradient boosting on simple drug and kinase descriptors | 0.897 ± 0.007 | 0.597 ± 0.090 | +0.300 |

A model that knows nothing about chemistry scores 0.87, because every test pair combines a drug and a kinase it has already seen. In the leak-free split, the drug and the kinase of every test pair are both new, and that score falls to exactly 0.5. The honest split is also expensive: it discards 11,218 of the 25,772 pairs (44%), because any pair that joins a test drug to a training kinase, or a training drug to a test kinase, would leak.

UCI Diabetes 130-US tells the opposite story. Under a random split, about 42% of test encounters share a patient with training, yet the realistic model gains only +0.004 AUC from it, and a model that knows nothing but the patient number gains nothing at all. Blindfold measures the effect instead of assuming it.

## Use case

A held-out test set is supposed to be unseen. Often it is not: the same patient appears on both sides of the split, a row is an exact copy of a training row, or a test pair is made of a drug and a protein that the model has already studied. Kapoor and Narayanan found leakage in 294 papers across 17 scientific fields ([Patterns, 2023](https://pubmed.ncbi.nlm.nih.gov/37720327/)). For data made of pairs, Park and Marcotte showed that methods "tend to perform much better for test pairs that share components with a training set than for those that do not" ([Nature Methods, 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3531800/)).

Blindfold is for anyone who reports a held-out metric: data scientists, students, reviewers, and coding agents that train a model and report its score. It answers four questions about a split:

1. **Which test rows can reach the training set, and through what?** (`blindfold audit`)
2. **What is the path for one row?** (`blindfold explain`, and `blindfold show` to draw it)
3. **Which split would close every path, and what does it cost?** (`blindfold fix`)
4. **Does the leak actually change the score?** (`blindfold evaluate`)

Each question is asked under a **deployment scenario**: the entity kinds that will be new when the model is used. A readmission model meets new patients; a binding model may meet new drugs, new kinases, or both. `--unseen drug` asks whether the split is honest for new drugs only.

## What counts as a leak

A test row leaks when one of its own entities of a scenario kind (its patient, its drug, its kinase) also belongs to a training row, or when it is an exact copy of a training row. Copies carry leaks further: if a test row shares a patient with a second test row that is an exact copy of a training row, the first row leaks too, two links away. Sharing an entity with another test row is not a leak on its own. If pair A is (drug 1, kinase 1) and pair B is (drug 1, kinase 2), and kinase 2 is in training, then B leaks, but A does not: the model has learned nothing about drug 1 or kinase 1.

## How it uses Relate

**Mode.** Embedded, through the Relate Python API (`relate-db==1.5.0`), writing a single-file store (`.rl`) per dataset.

**Why this mode.** The audit runs inside the same Python process (notebook, script or CI job) that makes the split, with no server to start. The result is one portable file per dataset, which Relate's own visualization helper draws. The DAVIS store is committed to this repository.

**What the graph models.**

- `(:Row {id, split, label})`: one node per dataset row, with `split` set to `train`, `test` or `discard`. The split is a property, not a node, so no node becomes a hub.
- `(:Entity {uid, kind, key})`: something rows belong to. It is either a value of an entity column (a patient, a drug, a kinase) or a `fingerprint` shared by rows whose feature values are identical.
- `(:Row)-[:BELONGS_TO]->(:Entity)`, and one `(:Dataset)` node with build metadata (entity kinds, row counts, Blindfold and Relate versions).

**How the questions become graph queries.** The audit is a few one-hop queries. The entities already seen in training are the ones a training row belongs to:

```cypher
MATCH (r:Row {split: 'train'})-[:BELONGS_TO]->(e:Entity)
WHERE e.kind IN $kinds
RETURN DISTINCT e.uid AS uid
```

Each test row's own entities come from the mirror-image query, and exact copies of training rows come through the (small) fingerprint entities:

```cypher
MATCH (f:Entity) WHERE f.kind IN $dup
MATCH (f)<-[:BELONGS_TO]-(:Row {split: 'train'})
MATCH (f)<-[:BELONGS_TO]-(c:Row) WHERE c.split <> 'train'
RETURN DISTINCT c.id AS id, c.split AS split
```

The queries stay one hop on purpose. The obvious two-hop leak query, `(:Row {split: 'test'})-[:BELONGS_TO]->(e)<-[:BELONGS_TO]-(:Row {split: 'train'})`, expands every (test row, shared entity, training row) triple: 1,835,339 of them on DAVIS, which takes 5.9 s. Each one-hop query touches every membership once and takes 0.07 s, and the whole audit takes 0.24 s inside Python (2.8 s from the command line, including start-up).

An explanation is a fixed-shape path from the test row to a training row, one per shared entity:

```cypher
MATCH (t:Row {id: $id})-[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(r:Row {split: 'train'})
WHERE e.kind IN $kinds OR e.kind IN $dup
WITH t, e, min(r.id) AS rid
MATCH (r:Row {id: rid})
RETURN [{label: 'Row', id: t.id, split: t.split}, {label: 'Entity', id: e.uid, kind: e.kind, key: e.key},
        {label: 'Row', id: r.id, split: r.split}] AS path
ORDER BY e.uid
```

Longer shapes (test row, shared entity, copy, training row) cover leaks that run through duplicates. The MCP server runs the same queries for an agent, and its `query_graph` tool opens the store with `read_only=True`, so Relate itself refuses writes (`WriteOnReadOnlyAccessDatabase`). `blindfold show` returns the same neighborhood as Relate paths and hands them to `relate.viz.to_visualization_graph`, which Relate 1.5.0 ships for the Neo4j Visualization Library, to write a standalone interactive page.

**The fix.** `fix` reads every `BELONGS_TO` link of the scenario's kinds and groups rows into connected components. When the components are small (patients), whole components move to the test set and no row is lost. When one component covers the data (in DAVIS, every pair is connected to every other through shared drugs and kinases), `fix` holds out whole entities of every kind instead, and discards the rows that would bridge test and training. It chooses where to cut each kind so that the most rows survive while the test share of the kept rows stays within 0.02 of the target, scoring every cut at once with cumulative histograms. Then it writes the split into a copy of the store and re-runs the audit, which must find zero leaks.

## Setup and run

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No API keys and no downloads are needed for the first block, because the DAVIS audit store is committed.

```bash
git clone https://github.com/Funkey08/Blindfold.git
cd Blindfold
uv sync
uv run blindfold audit                         # the committed DAVIS store, about 3 s
uv run blindfold explain "10074640|ABL1p"      # both paths from one test pair to training
uv run blindfold show "10074640|ABL1p"         # writes build/show-10074640_ABL1p.html
uv run blindfold fix                           # writes build/leak_free_split.csv, then verifies it
uv run blindfold fix --unseen drug             # new drugs only: no pair is discarded
uv run pytest                                  # 93 tests, about 15 s
```

The next commands download the raw data (checksum-verified). `evaluate` trains both models on 5 seeds:

```bash
uv run blindfold build diabetes                # 3 MB download; about 12 s
uv run blindfold audit --store data/diabetes/blindfold.rl
uv run blindfold evaluate davis                # 21 MB download; about 3 minutes
uv run blindfold evaluate diabetes             # about 5 minutes
uv run blindfold build davis                   # rebuild the DAVIS store from scratch, about 8 s
```

What you should see (abridged):

```text
$ uv run blindfold audit
Blindfold audit: davis (data/davis/blindfold.rl)
  scenario: drug and kinase must be new at test time
  leaking: 5155 of 5155 test rows (100.0%) can reach the training set
    direct, through a shared drug: 5155
    direct, through a shared kinase: 5155
    transitive, through a duplicate: 0
  test rows by kinds shared with training: 2 kind(s): 5155, 1 kind(s): 0, 0 kind(s): 0
  clean: 0 test rows have no path to the training set

$ uv run blindfold explain "10074640|ABL1p"
1 link(s): row 10074640|ABL1p (test) -> drug 10074640 -> row 10074640|AAK1 (train)
1 link(s): row 10074640|ABL1p (test) -> kinase ABL1p -> row 10113978|ABL1p (train)

$ uv run blindfold fix
Wrote build/leak_free_split.csv: 2640 test, 11914 train and 11218 discarded rows, out of 25772
Verified on a copy: 0 test rows can reach the training set
```

`audit --json` prints a machine-readable report, and `audit --fail-on-leak` exits with status 1 when any test row leaks, so a CI job can block a leaky split.

**Your own data.** Any CSV with one id column and one or more entity columns works:

```bash
uv run blindfold build csv my_data.csv --id row_id --entity patient_id --entity device_id \
    --label outcome --split-column split --out data/mine/blindfold.rl
uv run blindfold audit --store data/mine/blindfold.rl --unseen patient_id
```

Without `--split-column`, Blindfold audits the random 80/20 split that scikit-learn's `train_test_split` would make.

## For coding agents

Blindfold is also an MCP server, so a coding agent can audit its own split before it reports a score. Claude Code reads `.mcp.json` in this repository and asks before it starts the server. From any other project, register it once:

```bash
claude mcp add blindfold -- uv run --directory /path/to/Blindfold blindfold mcp
```

| Tool | What it does |
|---|---|
| `audit_csv` | builds a Relate store from the agent's own CSV and split, audits it, and returns the counts, a one-line summary, example paths and the store path |
| `audit_split` | audits an existing store (the committed DAVIS store by default) |
| `explain_row` | returns one path per shared entity for a test row |
| `fix_split` | writes a leak-free split and verifies it on a copy of the store (`verified_leaks` must be 0) |
| `query_graph` | runs Cypher on a store opened read-only, so Relate refuses any write |

[`skills/blindfold/SKILL.md`](skills/blindfold/SKILL.md) tells an agent when to call these tools and to report both scores. On the committed DAVIS store, `audit_split` answers in 0.26 s (abridged):

```json
{
  "summary": "5155 of 5155 test rows (100.0%) can reach the training set when drug and kinase must be new at test time",
  "examples": [
    "row 10074640|ABL1p (test) -> drug 10074640 -> row 10074640|AAK1 (train)",
    "row 10074640|ABL1p (test) -> kinase ABL1p -> row 10113978|ABL1p (train)"
  ]
}
```

## Results

All numbers come from `uv run blindfold evaluate <dataset>` (5 seeds, 80/20 splits, every preprocessing step fitted on training rows only) and are saved seed by seed in `results/<dataset>.json`. Two models are compared. The identity-only model is logistic regression on one-hot entity ids and nothing else, so its random-split score is exactly what memorizing identities can buy. The realistic model is gradient boosting on the dataset's features. For DAVIS these are counts read from each drug's SMILES string and each kinase's amino-acid composition, crude on purpose so that no chemistry library is needed.

### DAVIS (scenario: new drug and new kinase)

The table at the top holds the headline. Three details matter:

- Under a random split, 100% of the 5,155 test pairs share both their drug and their kinase with training, on every seed.
- The leak-free split holds out 22 drugs and 120 kinases. It keeps 2,640 test pairs (18% of the kept pairs) and 11,914 training pairs, and discards 11,218 (44%). On a complete grid like DAVIS, no leak-free split can do much better: test pairs may use only held-out drugs and kinases, training pairs neither, so every pair that mixes the two sides is lost. Holding out exactly a third of each gives a 20% test share and loses four ninths of the pairs.
- The realistic model's leak-free AUC varies from seed to seed (0.597 ± 0.090, inflation from +0.191 to +0.435), because each seed holds out a different set of only 22 drugs: 56 of the 68 drugs are held out by at least one seed, and none by all five.

### DAVIS: the answer depends on what will be new

The same data gives a different honest score for each deployment scenario (`evaluate davis --unseen ...`, saved in `results/davis-new-drugs.json` and `results/davis-new-kinases.json`). Every row of this table is scored against the same random-split AUC: 0.869 for the identity-only model and 0.897 for gradient boosting.

| Scenario, 5 seeds | Leak-free test pairs | Discarded | Identity-only AUC | Gradient boosting AUC | Boosting inflation |
|---|---|---|---|---|---|
| New kinases, known drugs | 5,100 | 0 | 0.816 ± 0.012 | 0.853 ± 0.014 | +0.044 |
| New drugs, known kinases | 4,927 | 0 | 0.694 ± 0.044 | 0.751 ± 0.056 | +0.145 |
| New drugs and new kinases | 2,640 | 11,218 | 0.500 ± 0.000 | 0.597 ± 0.090 | +0.300 |

The drug carries most of the signal: a model that knows only the drug's identity still scores 0.816 on new kinases, because inhibitors differ enormously in how many kinases they bind (from none to 59% of the 379; the median drug binds 3%). A random split is close to honest for screening known drugs against new kinases, and far from honest for new drugs. Only `fix` with both kinds unseen has to discard pairs.

### Do similar kinases leak? Not measurably

Holding out whole kinases still leaves siblings in training: AKT2 may be held out while AKT1 and AKT3 are not. `experiments/similar_kinases.py` embeds each kinase sequence as 3-mer counts, joins kinases whose cosine similarity reaches a threshold into families (at 0.5, 99 of the 379 kinases form 43 families such as AKT1 to AKT3, JNK1 to JNK3 and the four CAMK2 isoforms), and compares a cold-kinase split that holds out single kinases with one that holds out whole families (gradient boosting, 10 seeds, `results/similar_kinases.json`):

| Similarity threshold | Single kinases held out | Whole families held out | Difference |
|---|---|---|---|
| cosine >= 0.5 | 0.840 ± 0.017 | 0.842 ± 0.018 | -0.002 ± 0.030 |
| cosine >= 0.4 | 0.840 ± 0.017 | 0.838 ± 0.016 | +0.003 ± 0.028 |

Test kinases with a sibling in training do score higher within the single-kinase split (0.899 against 0.827 at 0.5), but, as with the diabetes subgroups, that compares different kinases. The whole-split comparison shows no inflation, so Blindfold does not add similarity links to the graph.

### UCI Diabetes 130-US (scenario: new patients)

| Model, 5 seeds | Random split AUC | Leak-free split AUC | Inflation |
|---|---|---|---|
| Knows only the patient number | 0.491 ± 0.006 | 0.500 ± 0.000 | -0.009 |
| Gradient boosting on the encounter's features | 0.676 ± 0.005 | 0.671 ± 0.005 | +0.004 |

The leak is large: 41.7% of test encounters (mean over 5 seeds) belong to a patient who also has encounters in training. It buys almost nothing. A model that sees nothing but the patient number reaches only AUC 0.537 on the leaked encounters and 0.491 over the whole random split, no better than chance. The realistic model never sees the patient number, so it can only profit from a shared patient through features that repeat across that patient's encounters, and its gain (+0.004, from -0.001 to +0.013 across seeds) is smaller than the variation between seeds.

Within the random split, leaked encounters score lower than clean ones for the realistic model (AUC 0.575 against 0.697). This is case mix, not leakage working in reverse: on seed 0, leaked encounters come from patients with 3.9 encounters on average (against 1.1) and are readmitted within 30 days four times as often (19.6% against 4.9%). Subgroups made of different patients cannot measure inflation, which is why `evaluate` compares whole splits.

## Where the data lives

| Path | What | In git |
|---|---|---|
| `data/davis/blindfold.rl` (10 MB) | the DAVIS audit store, holding the random 80/20 split | yes |
| `data/diabetes/blindfold.rl` (45 MB) | the diabetes audit store, written by `build diabetes` | not yet: it will be committed once compacted |
| `data/raw/<dataset>/` | the downloads, re-fetched and checksum-verified by `build` and `evaluate` | no |
| `results/<dataset>.json` | evaluation results: every seed, every metric, model settings and versions | yes |
| `docs/` | GitHub Pages: the interactive leak graphs and the demo video | yes |
| `experiments/` | one-off experiments that write to `results/` | yes |
| `build/` | scratch outputs such as split CSVs and `show` pages | no |

## Planned

- **A measured agent test**: the same modelling task given to a coding agent with and without the Blindfold tools, scored by how close its reported AUC is to the leak-free AUC.
- **Near-duplicate links from Relate vector search**, on a dataset where near-duplicates are real. Neither DAVIS nor UCI Diabetes has exact or near copies, and similar kinases did not matter (see above).
- **A compacted diabetes store** committed next to the DAVIS store.

## Data and licences

- DAVIS kinase inhibitor binding data (Davis et al., Nature Biotechnology, 2011), as packaged by the [Therapeutics Data Commons](https://tdcommons.ai/multi_pred_tasks/dti/) on Harvard Dataverse ([doi:10.7910/DVN/21LKWG](https://doi.org/10.7910/DVN/21LKWG), CC0 1.0). A pair counts as binding when Kd is at most 100 nM.
- [UCI Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (Strack et al., 2014), CC BY 4.0. Blindfold drops the demographic columns (race, gender, age), weight and payer code before building the graph.

Blindfold's code is released under the MIT licence (see `LICENSE`).

## Disclosures

- **New project.** Blindfold was started on December 4, 2026, during the contest period. No earlier code is reused.
- **AI use.** The code and documentation are written with AI assistance (Anthropic Claude through the Hermes agent), directed and reviewed by the author. The demo video's narration is synthesized speech (Microsoft Edge text-to-speech), and its terminal frames are rendered from the real output of the commands shown.
- **Built with.** Relate 1.5.0 (embedded Python API, single-file store, Cypher, `relate.viz`), neo4j-viz, the MCP Python SDK, pandas, NumPy, scikit-learn, uv, pytest and ruff.
