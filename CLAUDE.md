# CLAUDE.md

Guidance for coding agents (Claude Code, Codex, Hermes) working in this repository. Keep this file current: update it in the same commit whenever commands, the graph model, the file layout, findings or the project status change.

## What Blindfold is

Blindfold audits a train/test split before you trust a test score. It loads the rows of a dataset and the entities they belong to (the patient behind a hospital encounter, the drug and the kinase behind a binding measurement, exact copies) into a Relate graph, then finds every test row that can reach the training set under a deployment scenario (the entity kinds that must be new at test time). Each finding comes back as a path, `fix` writes a split with no paths, and `evaluate` measures how much the leak actually moves the score.

It is an entry for the Relate by Neo4j Hackathon on Devpost. Submissions close **Friday, December 11, 2026 at 6:00 PM PST**. Judges score Relate and connected context 30, functionality 25, usefulness 20, documentation and reproducibility 15, creativity 10, and they must be able to clone, run and explore the project without asking anything.

## Hard rules

- Pin `relate-db==1.5.0` (and `@relate/relate-wasm@1.5.0` for any web page). Never build a committed store with a newer or unreleased Relate, because older binaries cannot open newer stores. For the `relate` CLI, download the v1.5.0 release asset and check it against the release's `SHA256SUMS`, because `install.sh` always fetches the latest release.
- The core path (`build`, `audit`, `explain`, `show`, `fix`, `evaluate`) must work with no API key. Any LLM feature is optional, reads its key from the environment, and ships a `.env.example`. Never commit a key.
- Stores are ignored by git (`data/**/*.rl`) and force-added on purpose. `data/davis/blindfold.rl` (10 MB) is committed so that judges can audit without building; rebuild it and re-add it with `git add -f` whenever the graph model or the DAVIS loader changes. The diabetes store (45 MB) stays uncommitted until it can be compacted with the `relate` CLI (`clone`). Keep every committed store under 100 MB; RAM use is about ten times the file size.
- Never commit raw downloads (`data/raw/` is ignored). Loaders re-download them and verify a SHA-256.
- No sensitive personal data. For UCI Diabetes 130-US, the spec drops `race`, `gender`, `age`, `weight` and `payer_code` before anything touches the graph. Never add other people's personal data.
- Avoid hub nodes and long two-hop expansions. The split is a `Row` property, never a node. Leak queries stay one hop and are joined in Python (see Findings for the timing). Relate issue #1163 (a two-hop slowdown once a node has 256 or more outgoing edges) was fixed on main after 1.5.0.
- The browser (WASM) build cannot open a `.rl` file. Pages in `docs/` are standalone neo4j-viz HTML written by `blindfold show`.
- Keep the GitHub topics `relate` (required), `relate-neo4j-hackathon` and `relatedb`.
- The README keeps the Devpost template sections (one-line pitch, Use case, How it uses Relate, Setup and run, Where the data lives) plus accurate AI-use and new-project disclosures. Every number in it must come from a real run. Report null results honestly.

## Workflow

- Test-driven: write a failing pytest test, watch it fail for the expected reason, write the minimal code, watch it pass, then refactor.
- Make a conventional commit after every major change (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`, `perf:`), and push at the end of a work session.
- If the machine has no global git identity, commit as `Funkey08` with the email of the earlier commits (`git log -1 --format=%ae`), for example `git -c user.name=Funkey08 -c user.email=... commit`.
- Update `README.md` and this file whenever behavior, commands, results or the graph model change.
- Documentation style: full plain sentences and no em dashes.

## Commands

```bash
uv sync                                  # .venv with Python 3.12 and pinned deps
uv run pytest                            # 93 tests, about 11 s; addopts already has -q,
                                         # so an extra -q hides the summary line
uv run ruff check .                      # lint (line length 100)

uv run blindfold audit                   # default store: data/davis/blindfold.rl (committed)
uv run blindfold audit --unseen drug     # scenario: only drugs must be new
uv run blindfold explain "10074640|ABL1p"   # one path per shared entity
uv run blindfold show "10074640|ABL1p"   # interactive HTML graph in build/
uv run blindfold fix                     # build/leak_free_split.csv, verified on a copy (~5 s)
uv run blindfold build davis             # download DAVIS (SHA-256 checked), rebuild the store (~8 s)
uv run blindfold build diabetes          # download UCI data, build data/diabetes/ (~12 s)
uv run blindfold evaluate davis          # 5 seeds, both models (~3 min); results/davis.json
uv run blindfold evaluate diabetes       # 5 seeds, both models (~5 min); results/diabetes.json
uv run blindfold build csv FILE --id COL --entity COL [--entity COL] --label COL
uv run blindfold mcp                     # MCP server over stdio (registered in .mcp.json)
uv run python experiments/similar_kinases.py   # similar-kinase experiment (~4 min)
```

## Layout

```
src/blindfold/
  spec.py              DatasetSpec (id, entity, label, dropped columns) and prepare()
  datasets/            diabetes.py and davis.py (fetch with URL + SHA-256, load, SPEC), download.py
  splits.py            random_split (sklearn), components (union-find), grouped_split,
                       partition_split (hold out whole entities, discard bridging rows)
  graph.py             build_store, set_split, connect; graph model in the module docstring
  audit.py             scenario, leaks, audit, explain (fixed-shape paths), row_components,
                       leak_free_split
  evaluate.py          compare (random vs leak-free AUC per seed) for two models: "boosting"
                       (HistGradientBoosting on features) and "ids" (logistic regression on
                       one-hot entity ids); summarize
  show.py              leak_graph and render: neo4j-viz page via relate.viz.to_visualization_graph
  mcp_server.py        MCPServer (mcp 2.x) with audit_split, explain_row, audit_csv, fix_split,
                       query_graph (read-only Cypher)
  datasets/custom.py   load_csv, shared by `build csv` and the audit_csv tool
  cli.py               blindfold build | audit | explain | show | fix | evaluate | mcp
tests/                 pytest suite; conftest.py holds the toy graph (transitive leak), the
                       pair graph and the 6x6 drug-kinase grid
results/               committed evaluation results (JSON)
docs/                  GitHub Pages: index.html, demo.mp4 and two pages written by `blindfold show`
skills/blindfold/      agent skill: when to audit a split and how to report both scores
experiments/           one-off experiments that write results/ (similar_kinases.py)
.mcp.json              registers `uv run blindfold mcp` for Claude Code
data/                  raw downloads (ignored) and audit stores (DAVIS committed)
```

## Graph model (Relate 1.5.0)

- `(:Row {id, split, label})` one node per dataset row; `split` is `train`, `test` or `discard`.
- `(:Entity {uid, kind, key})` a thing rows belong to: an entity column value (`kind` is the column name, `uid` is `kind:key`) or a `fingerprint` shared by rows with identical feature values.
- `(:Row)-[:BELONGS_TO]->(:Entity)` and one `(:Dataset {...})` metadata node. `graph.py` can also write `(:Row)-[:NEAR {similarity}]->(:Row)`, but no builder produces it and the scenario audit ignores it.
- Indexes: `row_id` on `Row.id`, `entity_uid` on `Entity.uid`.

## Findings so far (keep these in mind)

- DAVIS (TDC `davis.tab`, Harvard Dataverse file 5219748, CC0): 68 drugs by 379 kinases, all 25,772 pairs measured; a pair binds when Kd <= 100 nM. Under a random 80/20 split, all 5,155 test pairs share both their drug and their kinase with training. Over 5 seeds, the identity-only model scores AUC 0.869 ± 0.008 on the random split and exactly 0.500 on the leak-free split (inflation +0.369); gradient boosting on crude SMILES and amino-acid descriptors scores 0.897 ± 0.007 against 0.597 ± 0.090 (+0.300, from +0.191 to +0.435).
- The DAVIS leak-free split (drug and kinase unseen) holds out 22 drugs and 120 kinases: 2,640 test, 11,914 train, 11,218 discarded (44%), test share 0.181 of kept rows. Each seed holds out a different set (56 of 68 drugs appear in at least one seed, none in all five). `--unseen drug` gives 4,927 test pairs and `--unseen kinase` 5,100, with no discards. On a complete grid, holding out a third of each kind gives exactly 20% test and loses four ninths of the pairs, so no leak-free split can do much better.
- DAVIS scenarios (5 seeds; random split 0.869 ID-only, 0.897 boosting): new kinases 0.816 / 0.853 (+0.044 boosting), new drugs 0.694 / 0.751 (+0.145), both 0.500 / 0.597 (+0.300). The drug carries most of the signal: per-drug binding share runs from 0 to 59% (median 3%). Results in `results/davis-new-drugs.json` and `results/davis-new-kinases.json`.
- UCI Diabetes, random 80/20 split: 8,462 of 20,354 test encounters (41.6% on seed 0, 41.7% over 5 seeds) share a patient with training. Every leak is direct (one entity kind). Gradient boosting: 0.676 ± 0.005 random against 0.671 ± 0.005 leak-free (+0.004, inside the seed spread). Identity-only model: 0.491 ± 0.006 against 0.500 (-0.009), and 0.537 on leaked rows. Leaked rows score lower than clean ones for boosting (0.575 against 0.697) because of case mix: on seed 0 their patients average 3.9 encounters against 1.1, and their 30-day readmission rate is 19.6% against 4.9%.
- Native categorical splits overfit 700-level diagnosis codes. `MAX_CATEGORIES = 20` in `evaluate.py` matches a one-hot baseline (AUC 0.670 against 0.672 on seed 0).
- Query cost on DAVIS: the two-hop leak pattern expands 1,835,339 (test row, entity, training row) triples and takes 5.9 s; each one-hop audit query takes 0.07 s, and `audit()` takes 0.24 s in process (2.8 s from the CLI).
- DAVIS in this packaging has no mutant and wild-type pairs of the same kinase, and no exact duplicate rows, but it has paralog families. With 3-mer count vectors and cosine >= 0.5, 99 of 379 kinases fall into 43 multi-member families (CAMK2A to G, RSK1 to 4, AKT1 to 3, JNK1 to 3, SRC/FYN/YES). Over 10 seeds (`results/similar_kinases.json`), a cold-kinase split that holds out whole families scores the same as one that holds out single kinases (AUC 0.842 against 0.840; 0.838 at cosine >= 0.4). Test kinases with a sibling in training score higher (0.899 against 0.827), but that is a subgroup comparison. `experiments/similar_kinases.py` reproduces this and writes `results/similar_kinases.json`.
- Relate vectors: `vector(list, dim, INT8|FLOAT32)` properties cost about 19 bytes per element in a 1.5.0 store (379 kinases at 4,096 dimensions made a 30 MB file, with or without the index), and `vector.dimensions` stops at 4,096. Vector index scores and `vector.similarity.cosine` both return (1 + cosine) / 2. Index search returned the same top 5 as numpy for all 379 kinases.
- Relate quirks: the Python package has no clone or compact call (use the `relate` CLI `clone` to compact a store). A Python writer locks a store against the CLI. Cosine similarity fails on an all-zero vector. Dataverse downloads redirect to a presigned S3 URL that Python's `urllib` re-encodes into a 403, so a loader must follow the redirect without re-quoting it. The neo4j-viz standalone page holds an empty placeholder JSON block before the real data block.

## Status

- [x] Scaffold, licence, agent guide, README
- [x] Dataset spec and UCI Diabetes 130-US loader with demographic columns dropped
- [x] Graph build (rows, entities, duplicate fingerprints)
- [x] Scenario audit (direct and transitive leaks by kind) with path explanations
- [x] Leak-free split: whole components, or whole entities with bridging rows discarded, verified by re-audit
- [x] CLI and real-data runs; evaluation with an identity-only baseline and results JSON
- [x] Pair-input dataset (DAVIS) with deployment scenarios
- [x] Interactive leak graphs (`blindfold show`) published on GitHub Pages
- [x] DAVIS store committed
- [x] Similar-kinase experiment (no effect found, so no similarity links in the graph yet)
- [x] Agent integration: Blindfold MCP server (five tools, tested in process and over stdio), `.mcp.json` and `skills/blindfold/SKILL.md`
- [ ] Measured agent test: the same task with and without the Blindfold tools
- [ ] Verify Relate's own MCP server (`relate serve --mcp stdio --database data/davis/blindfold.rl --read-only`) with the pinned CLI
- [x] Demo video (118 s, `docs/demo.mp4`, also served by Pages) and Devpost write-up (kept outside the repo, in the user's hackathon folder under `Submission/`)
- [ ] Compacted diabetes store
