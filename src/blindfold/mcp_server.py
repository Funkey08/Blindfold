"""Blindfold as an MCP server, so a coding agent can audit a split before it reports a score.

Run it with `blindfold mcp` (stdio). Every tool opens the Relate store read-only, except
`audit_csv`, which writes a new store for the agent's own CSV.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import relate
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from blindfold.audit import audit, explain, leak_free_split, leaks, verify_split
from blindfold.datasets.custom import load_csv
from blindfold.graph import build_store, connect

DEFAULT_STORE = "data/davis/blindfold.rl"

INSTRUCTIONS = """\
Blindfold finds every path by which a test row reaches the training set. Use it before
you report a held-out score: audit the split under the deployment scenario (the entity
kinds that will be new when the model is used), read the example paths, and if any test
row leaks, build a leak-free split with fix_split and report the score on that split.
"""

server = MCPServer("blindfold", instructions=INSTRUCTIONS)


def _report(store: str | Path, unseen: list[str] | None, examples: int) -> dict:
    with connect(store, read_only=True) as db:
        report = audit(db, unseen)
        leaking = sorted(leaks(db, unseen))[:examples]
        paths = [path.describe() for row in leaking for path in explain(db, row, unseen)]
    out = asdict(report)
    out["shared"] = {str(k): v for k, v in report.shared.items()}
    out["leaking_share"] = round(report.leaking_share, 4)
    out["summary"] = (
        f"{report.leaking} of {report.test_rows} test rows "
        f"({100 * report.leaking_share:.1f}%) can reach the training set when "
        f"{' and '.join(report.unseen)} must be new at test time"
    )
    out["examples"] = paths
    return out


@server.tool()
def audit_split(
    store: str = DEFAULT_STORE, unseen: list[str] | None = None, examples: int = 3
) -> dict:
    """Audit the train/test split held in a Blindfold store.

    `unseen` names the entity kinds that must be new at test time (default: every kind).
    Returns the counts of leaking and clean test rows, the leaks by entity kind, a one-line
    summary and the leak paths of up to `examples` leaking rows.
    """
    return _report(store, unseen, examples)


@server.tool()
def explain_row(row: str, store: str = DEFAULT_STORE, unseen: list[str] | None = None) -> dict:
    """Explain how one test row reaches the training set: one path per shared entity.

    A path reads like `row X (test) -> drug D -> row Y (train)`. An empty list means the
    row is clean under the scenario.
    """
    with connect(store, read_only=True) as db:
        paths = [path.describe() for path in explain(db, row, unseen)]
    summary = (
        f"row {row} reaches the training set through {len(paths)} path(s)"
        if paths
        else f"row {row} is clean: no path reaches the training set"
    )
    return {"row": row, "paths": paths, "summary": summary}


@server.tool()
def audit_csv(
    csv: str,
    id_column: str,
    entity_columns: list[str],
    split_column: str,
    label_column: str | None = None,
    unseen: list[str] | None = None,
    out: str | None = None,
    examples: int = 3,
) -> dict:
    """Audit the split in your own CSV file.

    Every row needs an id; `entity_columns` name the things rows belong to (patient,
    drug, protein, user); `split_column` holds `train` or `test`. Blindfold writes a
    Relate store (default `build/mcp/<csv name>.rl`), audits it like `audit_split`, and
    returns the store path so that `explain_row`, `fix_split` and `query_graph` can use it.
    """
    df, spec, split = load_csv(csv, id_column, entity_columns, label_column, (), split_column)
    store = Path(out) if out else Path("build") / "mcp" / f"{spec.name}.rl"
    build_store(store, df, spec, split)
    report = _report(store, unseen, examples)
    report["store"] = str(store)
    return report


@server.tool()
def fix_split(
    store: str = DEFAULT_STORE,
    unseen: list[str] | None = None,
    test_size: float = 0.2,
    seed: int = 0,
    out: str = "build/leak_free_split.csv",
) -> dict:
    """Write a leak-free split (columns row, split) and verify it on a copy of the store.

    Whole groups of linked rows go to one side. When one group covers the data, whole
    entities are held out and rows that would bridge test and training are discarded.
    `verified_leaks` is the audit of the new split and must be 0.
    """
    with connect(store, read_only=True) as db:
        split = leak_free_split(db, test_size, seed, unseen)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(split.items()), columns=["row", "split"]).to_csv(path, index=False)
    counts = Counter(split.values())
    report = verify_split(store, split, unseen)
    return {
        "out": str(path),
        "test": counts["test"],
        "train": counts["train"],
        "discarded": counts["discard"],
        "verified_leaks": report.leaking,
        "unseen": report.unseen,
    }


@server.tool()
def query_graph(
    cypher: str,
    store: str = DEFAULT_STORE,
    parameters: dict | None = None,
    limit: int = 100,
) -> dict:
    """Run a Cypher query against a Blindfold store, opened read-only (writes are refused).

    The graph: (:Row {id, split, label})-[:BELONGS_TO]->(:Entity {uid, kind, key}), where
    split is train, test or discard, kind is an entity column (or `fingerprint` for exact
    copies) and uid is `kind:key`; one (:Dataset) node holds build metadata. Returns at
    most `limit` rows, as JSON-ready maps.
    """
    with connect(store, read_only=True) as db:
        try:
            cursor = db.execute(cypher, parameters or {})
            rows = [record.to_dict() for record in cursor.fetchmany(limit)]
        except relate.Error as err:
            raise ToolError(f"query refused or failed on a read-only store: {err}") from err
    return {"rows": rows, "returned": len(rows), "limit": limit}
