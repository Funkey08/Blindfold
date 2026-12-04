# CLAUDE.md

Guidance for coding agents (Claude Code, Codex, Hermes) working in this repository. Keep this file current: update it in the same commit whenever commands, the graph model, the file layout or the project status change.

## What Blindfold is

Blindfold audits a train/test split before you trust a test score. It loads the rows of a dataset, the entities they belong to (for example the patient behind each hospital encounter) and their duplicate and near-duplicate links into a Relate graph, then finds every path by which a test row reaches the training set. Each finding is returned as the path itself, so a person or a coding agent can see why a score is inflated and how to fix the split.

It is an entry for the Relate by Neo4j Hackathon on Devpost. Submissions close **Friday, December 11, 2026 at 6:00 PM PST**. Judges score Relate and connected context 30, functionality 25, usefulness 20, documentation and reproducibility 15, creativity 10, and they must be able to clone, run and explore the project without asking anything.

## Hard rules

- Pin `relate-db==1.5.0` (and `@relate/relate-wasm@1.5.0` for the web page). Never build the committed store with a newer or unreleased Relate, because older binaries cannot open newer stores.
- The core path (`demo`, `build`, `audit`, `explain`, `fix`) must work with no API key. Any LLM feature is optional, reads its key from the environment, and ships a `.env.example`. Never commit a key.
- Commit the audit store at `data/<dataset>/blindfold.rl`, compacted, and keep it under 100 MB (GitHub's file limit). Judges load stores into memory, and RAM use is about ten times the file size.
- Never commit raw downloads (`data/raw/` is ignored). The build script re-downloads them.
- No sensitive personal data. For UCI Diabetes 130-US, drop `race`, `gender`, `age`, `weight` and `payer_code` before anything touches the graph. Never add other people's personal data.
- Avoid hub nodes. Relate 1.5.0 slows two-hop queries sharply once any node has 256 or more outgoing relationships (relatedb/relate issue #1163). Keep the split as a `Row` property, never as a node every row links to; if a hub is unavoidable, split the query at `WITH`.
- The browser (WASM) build cannot open a `.rl` file. The web page replays a JSON export of the store.
- Keep the GitHub topics `relate` (required) and `relate-neo4j-hackathon`.
- The README must keep the Devpost template sections: one-line pitch, Use case, How it uses Relate (mode, why this mode, what the graph models), Setup and run, Where the data lives. Keep the AI-use and prior-work disclosures accurate.

## Workflow

- Test-driven: write a failing pytest test, watch it fail, write the minimal code, watch it pass, then refactor.
- Make a conventional commit after every major change (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`, `perf:`), and push at the end of a work session.
- This Mac has no global git identity, so commit with `git -c user.name=Funkey08 -c user.email=fma.valencia@icloud.com commit ...`.
- Update `README.md` and this file whenever behavior, commands, results or the graph model change.
- Documentation style: full plain sentences and no em dashes.

## Commands

```bash
uv sync                      # create .venv with Python 3.12 and install deps
uv run pytest                # full test suite
uv run ruff check .          # lint
```

## Layout

```
src/blindfold/__init__.py    package version
tests/                       pytest suite
data/                        committed audit stores and results (data/raw/ is ignored)
```

## Status

- [x] Repository scaffold, licence, agent guide, README skeleton
- [ ] Dataset spec and UCI Diabetes 130-US loader with demographic columns dropped
- [ ] Graph build (rows, entities, duplicate fingerprints, near-duplicate links)
- [ ] Audit (shared entity, duplicate, near-duplicate, transitive chains) with path explanations
- [ ] Leak-free split from connected components, verified by re-audit
- [ ] CLI and committed store, real-data results (overlap share, AUC gap)
- [ ] Planted-leak benchmark against an ID-overlap baseline
- [ ] Read-only MCP server and agent skill; agent test with and without Blindfold
- [ ] GitHub Pages explorer (WASM replay) with a parity test against the native engine
- [ ] Demo video and Devpost write-up
