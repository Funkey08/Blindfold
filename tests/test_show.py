import json
import re

from blindfold.cli import main
from blindfold.graph import connect
from blindfold.show import COLORS, leak_graph, render


def _graph_data(html: str) -> dict:
    """The graph data neo4j-viz embeds in its page (after a template placeholder block)."""
    blocks = re.findall(r'<script type="application/json"[^>]*>(.*?)</script>', html, re.S)
    for block in reversed(blocks):
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    raise AssertionError("no embedded graph data")


def _captions(graph) -> set[str]:
    return {node.caption for node in graph.nodes}


def test_the_graph_holds_the_row_its_entities_and_their_training_rows(pair_store):
    with connect(pair_store, read_only=True) as db:
        graph = leak_graph(db, "G")
    assert {"G", "drug:D4", "kinase:K2", "D", "C"} <= _captions(graph)


def test_context_rows_are_capped_per_entity(pair_store):
    with connect(pair_store, read_only=True) as db:
        graph = leak_graph(db, "G", context=1)
    # one other row per entity: D through D4 (training rows come first) and C through K2
    assert _captions(graph) == {"G", "drug:D4", "kinase:K2", "D", "C"}


def test_a_transitive_leak_shows_the_duplicate_chain(store):
    with connect(store, read_only=True) as db:
        graph = leak_graph(db, "r7")
    assert {"r7", "patient:P5", "r8", "r9"} <= _captions(graph)


def test_rows_are_colored_by_split(pair_store):
    with connect(pair_store, read_only=True) as db:
        graph = leak_graph(db, "G")
    colors = {node.caption: str(node.color).lower() for node in graph.nodes}
    assert colors["G"] == COLORS["test"].lower()
    assert colors["D"] == COLORS["train"].lower()


def test_render_writes_a_standalone_page(pair_store):
    with connect(pair_store, read_only=True) as db:
        html = render(db, "G")
    assert html.lstrip().lower().startswith("<!doctype html")
    captions = {node["caption"] for node in _graph_data(html)["nodes"]}
    assert {"G", "drug:D4", "kinase:K2"} <= captions


def test_show_command_writes_the_page(pair_store, tmp_path, capsys):
    out = tmp_path / "leak.html"
    assert main(["show", "G", "--store", str(pair_store), "--out", str(out)]) == 0
    assert out.exists() and "kinase:K2" in out.read_text()
    assert str(out) in capsys.readouterr().out
