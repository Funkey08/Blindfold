---
name: blindfold
description: Use before reporting any held-out score on data whose rows share entities (patients, users, drugs, proteins, documents). Audits the train/test split for leaks with Blindfold and reports the honest score.
---

# Blindfold: audit a split before you report a score

A random train/test split leaks whenever rows share something the model can memorize: the same patient, the same user, the same drug or protein, or an exact copy of a row. The test score then measures memory, not the deployment you care about. Blindfold puts the rows and their entities into a Relate graph, finds every test row that can reach the training set, explains each one as a path, and writes a split with no paths.

## When to use it

Use it whenever you are about to report a test metric and either of these is true:

- The rows have an id column for something that repeats (patient, user, session, device, drug, protein, author, document).
- The model will be used on entities it has not seen (new patients, new compounds), which is the deployment scenario.

## Steps

1. **Name the entity columns and the scenario.** Entity columns are the things rows belong to. The scenario is the subset of entity kinds that will be new at test time. If you do not know, assume every entity kind will be new.
2. **Audit the split you were going to use.** Write the split into a column with the values `train` and `test`, then call the MCP tool `audit_csv` (or run the CLI below). Read `summary`, `by_kind` and `examples`.
3. **If any test row leaks, fix the split.** Call `fix_split` with the store path that `audit_csv` returned and the same `unseen` kinds. It writes a CSV with the columns `row` and `split` (`train`, `test` or `discard`) and checks it: `verified_leaks` must be 0. Train on the `train` rows only and score on the `test` rows only. Never train on `discard` rows.
4. **Report both numbers.** State the leaking share of the original split, the score on the original split, and the score on the leak-free split, and say which one matches the deployment scenario.
5. **Use `explain_row` and `query_graph` for evidence.** `explain_row` returns the paths for one test row. `query_graph` runs read-only Cypher on the store; the graph is `(:Row {id, split, label})-[:BELONGS_TO]->(:Entity {uid, kind, key})`.

## Tools (MCP server: `uv run blindfold mcp` from the Blindfold repository)

| Tool | What it does |
|---|---|
| `audit_csv(csv, id_column, entity_columns, split_column, label_column?, unseen?, out?)` | Builds a Relate store from your CSV and audits its split. Returns the counts, a summary, example paths and the store path. |
| `audit_split(store?, unseen?, examples?)` | Audits a store that already exists (default: the committed DAVIS store). |
| `explain_row(row, store?, unseen?)` | One path per shared entity, for example `row X (test) -> patient P -> row Y (train)`. |
| `fix_split(store?, unseen?, test_size?, seed?, out?)` | Writes a leak-free split and verifies it on a copy of the store. |
| `query_graph(cypher, store?, parameters?, limit?)` | Read-only Cypher; writes are refused. |

## CLI fallback

```bash
uv run blindfold build csv data.csv --id row_id --entity patient_id --label y \
    --split-column split --out build/mine.rl
uv run blindfold audit --store build/mine.rl --unseen patient_id
uv run blindfold explain ROW_ID --store build/mine.rl --unseen patient_id
uv run blindfold fix --store build/mine.rl --unseen patient_id --out build/leak_free_split.csv
```

## What to expect

A leak does not always inflate a score, and Blindfold measures instead of assuming. On DAVIS drug and kinase pairs, a random split leaks every test pair and inflates AUC by about 0.3 to 0.37. On UCI Diabetes 130-US, 42% of test encounters share a patient with training, yet the realistic model gains only +0.004 AUC. Report what the audit and the leak-free score show, not what you expected.
