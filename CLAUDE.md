# CLAUDE.md

Guidance for coding agents (Claude Code, Codex, Hermes) working in this repository. Keep this file current: update it in the same commit whenever commands, the graph model, the file layout, findings or the project status change.

## What Blindfold is

Blindfold audits a train/test split before you trust a test score. It loads the rows of a dataset, the entities they belong to (for example the patient behind each hospital encounter) and their duplicate links into a Relate graph, then finds every path by which a test row reaches the training set. Each finding comes back as the path itself, so a person or a coding agent can see why a score may be inflated, how to fix the split, and (with `evaluate`) how much the leak actually moves the score.

It is an entry for the Relate by Neo4j Hackathon on Devpost. Submissions close **Friday, December 11, 2026 at 6:00 PM PST**. Judges score Relate and connected context 30, functionality 25, usefulness 20, documentation and reproducibility 15, creativity 10, and they must be able to clone, run and explore the project without asking anything.

## Hard rules

- Pin `relate-db==1.5.0` (and `@relate/relate-wasm@1.5.0` for any web page). Never build a committed store with a newer or unreleased Relate, because older binaries cannot open newer stores.
- The core path (`build`, `audit`, `explain`, `fix`, `evaluate`) must work with no API key. Any LLM feature is optional, reads its key from the environment, and ships a `.env.example`. Never commit a key.
- Stores are ignored by git during development (`data/**/*.rl`). Once the graph model is frozen, force-add one compacted store per dataset (`git add -f`) and keep it under 100 MB. Judges load stores into memory, and RAM use is about ten times the file size.
- Never commit raw downloads (`data/raw/` is ignored). Loaders re-download them and verify a SHA-256.
- No sensitive personal data. For UCI Diabetes 130-US, the spec drops `race`, `gender`, `age`, `weight` and `payer_code` before anything touches the graph. Never add other people's personal data.
- Avoid hub nodes. Relate 1.5.0 slows two-hop queries sharply once any node has 256 or more relationships (relatedb/relate issue #1163). The split is a `Row` property, never a node. The busiest UCI patient has 40 encounters.
- The browser (WASM) build cannot open a `.rl` file. A web page must replay a JSON export.
- Keep the GitHub topics `relate` (required), `relate-neo4j-hackathon` and `relatedb`.
- The README keeps the Devpost template sections (one-line pitch, Use case, How it uses Relate, Setup and run, Where the data lives) plus accurate AI-use and new-project disclosures. Report results honestly, including null results.

## Workflow

- Test-driven: write a failing pytest test, watch it fail for the expected reason, write the minimal code, watch it pass, then refactor.
- Make a conventional commit after every major change (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`, `perf:`), and push at the end of a work session.
- If the machine has no global git identity, commit as `Funkey08` with the email of the earlier commits (`git log -1 --format=%ae`), for example `git -c user.name=Funkey08 -c user.email=... commit`.
- Update `README.md` and this file whenever behavior, commands, results or the graph model change.
- Documentation style: full plain sentences and no em dashes.

## Commands

```bash
uv sync                                  # .venv with Python 3.12 and pinned deps
uv run pytest                            # full suite (about 20 s); addopts already has -q,
                                         # so an extra -q hides the summary line
uv run ruff check .                      # lint (line length 100)

uv run blindfold build diabetes          # download UCI data (SHA-256 checked), build the store (~45 s)
uv run blindfold audit                   # count leaking test rows (~11 s)
uv run blindfold explain <row id>        # shortest path from a test row to training
uv run blindfold fix --out build/split.csv   # leak-free split, verified on a copy (~18 s)
uv run blindfold evaluate diabetes       # 5 seeds, random vs leak-free AUC (~5 min)
uv run blindfold build csv FILE --id COL --entity COL [--entity COL] --label COL
```

## Layout

```
src/blindfold/
  spec.py              DatasetSpec (id, entity, label, dropped columns) and prepare()
  datasets/diabetes.py UCI Diabetes 130-US: fetch (URL + SHA-256), load, SPEC
  splits.py            random_split (sklearn), components (union-find), grouped_split
  graph.py             build_store, set_split, connect; graph model in the module docstring
  audit.py             direct_leaks, hops_to_train (BFS), audit, explain (ANY SHORTEST),
                       row_components, leak_free_split
  evaluate.py          compare (random vs leak-free AUC per seed), summarize, make_model
  cli.py               blindfold build | audit | explain | fix | evaluate
tests/                 pytest suite; conftest.py holds the 10-row toy graph with a transitive leak
results/               committed evaluation results (JSON)
data/                  raw downloads (ignored) and audit stores (ignored until frozen)
```

## Graph model (Relate 1.5.0)

- `(:Row {id, split, label})` one node per dataset row; `split` is `train` or `test`.
- `(:Entity {uid, kind, key})` a thing rows belong to: an entity column value (`kind` is the column name, `uid` is `kind:key`) or a `fingerprint` shared by rows with identical feature values.
- `(:Row)-[:BELONGS_TO]->(:Entity)`, `(:Row)-[:NEAR {similarity}]->(:Row)` for near-duplicates (supported by the audit, not yet produced by a builder), and one `(:Dataset {...})` metadata node.
- Indexes: `row_id` on `Row.id`, `entity_uid` on `Entity.uid`.

## Findings so far (keep these in mind)

- UCI Diabetes, random 80/20 split: 8,462 of 20,354 test encounters (41.6%) share a patient with training. The busiest patient has 40 encounters. There are two feature-identical pairs across patients, both inside train. With one entity kind, every leak is direct (one hop), so this dataset cannot show transitive leaks.
- UCI Diabetes AUC inflation is negligible for this task. Over 5 seeds with gradient boosting, the random split scores 0.676 ± 0.005 and the leak-free split 0.671 ± 0.005, a difference of +0.004 (from -0.001 to +0.013, inside the seed spread). A scratch exploration with logistic regression and one-hot gradient boosting gave gaps from -0.004 to +0.005. Leaked test rows score lower than clean ones (0.575 against 0.697) because of case mix: on seed 0 their patients average 3.9 encounters against 1.1, and their 30-day readmission rate is 19.6% against 4.9%. See `results/diabetes.json`.
- Native categorical splits overfit 700-level diagnosis codes. `MAX_CATEGORIES = 20` in `evaluate.py` matches a one-hot baseline (AUC 0.670 against 0.672 on seed 0).
- Scratch spike on DAVIS (TDC `davis.tab`, Harvard Dataverse file 5219748, CC0 on Dataverse): 68 drugs by 379 kinases, all 25,772 pairs measured. Under a random split, 100% of test pairs share both their drug and their kinase with training, and a chemistry-free model using only the two IDs scores AUC 0.84 to 0.87. When neither ID was seen it scores 0.50, and a cold-drug-and-kinase split must discard about 50% of pairs. Pair-input datasets like this one are the graph-native case (Park and Marcotte, Nature Methods 2012).
- Relate quirks: the Python package has no clone or compact call (use the `relate` CLI `clone` to compact a store). A Python writer locks a store against the CLI. Cosine similarity fails on an all-zero vector. Dataverse downloads redirect to a presigned S3 URL that Python's `urllib` re-encodes into a 403, so a loader must follow the redirect without re-quoting it.

## Status

- [x] Scaffold, licence, agent guide, README
- [x] Dataset spec and UCI Diabetes 130-US loader with demographic columns dropped
- [x] Graph build (rows, entities, duplicate fingerprints)
- [x] Audit (direct and transitive leaks by kind) with shortest-path explanations
- [x] Leak-free grouped split from connected components, verified by re-audit
- [x] CLI and real-data run; evaluation of AUC inflation with results JSON
- [ ] Pair-input dataset (DAVIS) with deployment scenarios (which entity kinds must be unseen) and a split that discards bridging rows when one giant component makes a grouped split impossible
- [ ] Near-duplicate links from Relate vector search on a dataset where near-duplicates are real
- [ ] Read-only MCP server and agent skill; agent test with and without Blindfold
- [ ] Browser explorer (WASM replay) with a parity test against the native engine
- [ ] Compacted committed stores, demo video and Devpost write-up
