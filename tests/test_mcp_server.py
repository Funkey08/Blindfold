import asyncio
import json
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from blindfold.audit import audit
from blindfold.graph import connect
from blindfold.mcp_server import server
from tests.test_cli import write_toy_csv


def call(name: str, arguments: dict):
    """Call one tool on the Blindfold MCP server, in process, as an agent would."""

    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(go())


def payload(result) -> dict:
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def test_audit_split_reports_the_leaks_and_example_paths(pair_store):
    report = payload(call("audit_split", {"store": str(pair_store)}))
    with connect(pair_store, read_only=True) as db:
        expected = audit(db)
    assert report["leaking"] == expected.leaking
    assert report["test_rows"] == expected.test_rows
    assert report["examples"], "leaking rows should come with paths"
    assert all("->" in line for line in report["examples"])
    assert "of" in report["summary"]


def test_explain_row_returns_one_path_per_shared_entity(pair_store):
    out = payload(call("explain_row", {"row": "G", "store": str(pair_store)}))
    assert any("drug D4" in path for path in out["paths"])
    assert any("kinase K2" in path for path in out["paths"])


def test_explain_row_says_when_a_row_is_clean(pair_store):
    out = payload(call("explain_row", {"row": "A", "store": str(pair_store)}))
    assert out["paths"] == []
    assert "clean" in out["summary"]


def test_audit_csv_builds_a_store_for_your_own_split(store, tmp_path):
    csv = write_toy_csv(tmp_path / "toy.csv")
    out = tmp_path / "mine.rl"
    report = payload(call("audit_csv", {
        "csv": str(csv), "id_column": "row", "entity_columns": ["patient"],
        "split_column": "split", "label_column": "y", "out": str(out),
    }))
    with connect(store, read_only=True) as db:
        expected = audit(db)
    assert (report["leaking"], report["transitive"]) == (expected.leaking, expected.transitive)
    assert report["store"] == str(out) and out.exists()


def test_fix_split_writes_a_split_that_verifies_clean(grid_store, tmp_path):
    out = tmp_path / "split.csv"
    result = payload(call("fix_split", {"store": str(grid_store), "out": str(out)}))
    assert result["verified_leaks"] == 0
    assert result["test"] > 0 and result["discarded"] > 0
    assert result["test"] + result["train"] + result["discarded"] == 36
    assert out.exists() and out.read_text().startswith("row,split")


DRUGS = "MATCH (e:Entity {kind: 'drug'}) RETURN e.key AS key ORDER BY key"


def test_query_graph_answers_read_only_cypher(pair_store):
    out = payload(call("query_graph", {"cypher": DRUGS, "store": str(pair_store)}))
    with connect(pair_store, read_only=True) as db:
        expected = [row["key"] for row in db.execute(DRUGS).fetchall()]
    assert [row["key"] for row in out["rows"]] == expected


def test_query_graph_refuses_writes(pair_store):
    result = call("query_graph", {"cypher": "CREATE (:Note {text: 'x'})", "store": str(pair_store)})
    assert result.is_error
    assert "read" in result.content[0].text.lower()
    with connect(pair_store, read_only=True) as db:
        assert db.execute("MATCH (n:Note) RETURN count(n) AS n").fetchall()[0]["n"] == 0


def test_the_mcp_command_serves_every_tool_over_stdio():
    params = StdioServerParameters(command=sys.executable, args=["-m", "blindfold.cli", "mcp"])

    async def go():
        async with Client(params) as client:
            return await client.list_tools()

    names = {tool.name for tool in asyncio.run(go()).tools}
    assert names == {"audit_split", "explain_row", "audit_csv", "fix_split", "query_graph"}
