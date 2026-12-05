"""Draw a test row's leak as an interactive graph, with Relate's neo4j-viz helper.

The picture holds the row, each of its entities, up to `context` other rows per
entity (training rows first), and the duplicate chain behind a transitive leak.
Test rows are red, training rows blue and discarded rows grey; every entity kind
gets its own color. The page is a standalone HTML file that needs no server.
"""

from __future__ import annotations

import html
from collections.abc import Sequence

import relate
from relate.viz import to_visualization_graph

from blindfold.audit import DUPLICATE_KINDS, scenario
from blindfold.graph import FINGERPRINT

COLORS = {"test": "#E5484D", "train": "#3E63DD", "discard": "#8B8D98"}
KIND_COLORS = ["#30A46C", "#8E4EC6", "#F76B15", "#12A594", "#D6409F", "#978365"]
FINGERPRINT_COLOR = "#FFC53D"

_ENTITIES = """
MATCH p = (t:Row {id: $id})-[:BELONGS_TO]->(e:Entity)
WHERE e.kind IN $kinds OR e.kind IN $dup
RETURN p
"""

_CONTEXT = """
MATCH (t:Row {id: $id})-[:BELONGS_TO]->(e:Entity)
WHERE e.kind IN $kinds OR e.kind IN $dup
MATCH p = (e)<-[:BELONGS_TO]-(r:Row)
WHERE r.id <> t.id
WITH e, p, r
ORDER BY CASE r.split WHEN 'train' THEN 0 WHEN 'test' THEN 1 ELSE 2 END, r.id
WITH e, collect(p) AS paths
RETURN paths[..$n] AS paths
"""

_CHAINS = [
    """
    MATCH p = (t:Row {id: $id})-[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(c:Row)
              -[:BELONGS_TO]->(f:Entity)<-[:BELONGS_TO]-(:Row {split: 'train'})
    WHERE e.kind IN $kinds AND f.kind IN $dup AND c.id <> t.id
    RETURN p LIMIT 1
    """,
    """
    MATCH p = (t:Row {id: $id})-[:BELONGS_TO]->(f:Entity)<-[:BELONGS_TO]-(c:Row)
              -[:BELONGS_TO]->(e:Entity)<-[:BELONGS_TO]-(:Row {split: 'train'})
    WHERE f.kind IN $dup AND e.kind IN $kinds AND c.id <> t.id
    RETURN p LIMIT 1
    """,
]


def leak_graph(
    db: relate.Connection, row_id: str, unseen: Sequence[str] | None = None, context: int = 8
):
    """A neo4j-viz VisualizationGraph of one row's entities, neighbors and leak chain."""
    found = db.execute("MATCH (t:Row {id: $id}) RETURN t", {"id": row_id}).fetchall()
    if not found:
        raise KeyError(f"no row with id {row_id!r}")
    kinds = scenario(db, unseen)
    params = {"id": row_id, "kinds": kinds, "dup": DUPLICATE_KINDS, "n": context}
    rows = list(found)
    rows += db.execute(_ENTITIES, params).fetchall()
    rows += db.execute(_CONTEXT, params).fetchall()
    for query in _CHAINS:
        rows += db.execute(query, params).fetchall()
    graph = to_visualization_graph(rows, node_caption={"Row": "id", "Entity": "uid"})
    kind_colors = dict(zip(kinds, KIND_COLORS, strict=False))
    for node in graph.nodes:
        props = node.properties
        if "Row" in props["labels"]:
            node.color = COLORS.get(props.get("split"), COLORS["discard"])
        elif props.get("kind") == FINGERPRINT:
            node.color = FINGERPRINT_COLOR
        else:
            node.color = kind_colors.get(props.get("kind"), KIND_COLORS[-1])
    return graph


def render(
    db: relate.Connection, row_id: str, unseen: Sequence[str] | None = None, context: int = 8
) -> str:
    """A standalone HTML page with a title, a legend and the interactive graph."""
    graph = leak_graph(db, row_id, unseen, context)
    body = graph.render(width="100%", height="640px").data
    kinds = scenario(db, unseen)
    legend = [(f"{side} row", color) for side, color in COLORS.items()]
    legend += [(kind, color) for kind, color in zip(kinds, KIND_COLORS, strict=False)]
    legend.append(("exact copy (fingerprint)", FINGERPRINT_COLOR))
    swatches = " ".join(
        f'<span style="margin-right:14px"><span style="display:inline-block;width:11px;'
        f'height:11px;border-radius:50%;background:{color}"></span> {html.escape(label)}</span>'
        for label, color in legend
    )
    title = f"Blindfold: row {html.escape(row_id)}"
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head>"
        f"<body style='font-family:system-ui,sans-serif;margin:16px'>"
        f"<h3 style='margin:0 0 6px'>{title}</h3><p style='margin:0 0 10px'>{swatches}</p>"
        f"{body}</body></html>"
    )
