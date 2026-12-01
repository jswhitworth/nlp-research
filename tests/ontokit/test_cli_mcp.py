"""CLI and MCP server skeleton, driven in-process against a temp data directory."""

import asyncio
import json
import subprocess
import sys

from okhelpers import WORDNET_FIXTURE
from typer.testing import CliRunner

from ontokit import mcp_server
from ontokit.cli import app

run = CliRunner().invoke
GRAPH = "wn-feline-n-01"


def imported():
    result = run(app, ["wordnet", "import", "feline.n.01", "--fixture", str(WORDNET_FIXTURE)])
    assert result.exit_code == 0, result.output
    return result


def test_import_list_show_export():
    assert "60 concepts, 59 relations (+60 concepts, +59 relations)" in imported().output
    assert "(+0 concepts, +0 relations)" in imported().output  # idempotent

    assert GRAPH in run(app, ["graphs"]).output
    listing = run(app, ["concepts", "list", "-g", GRAPH, "-q", "tiger", "--json"])
    rows = json.loads(listing.output)
    assert rows["total"] == len(rows["concepts"]) > 0
    assert all(c["id"].startswith("c_") for c in rows["concepts"])
    assert "wn30:tiger.n.02" in {a for c in rows["concepts"] for a in c["aliases"]}

    shown = run(app, ["concepts", "show", "wn30:big_cat.n.01", "-g", GRAPH])
    assert shown.exit_code == 0
    assert "parents: feline (wn30:feline.n.01)" in shown.output and "lion (wn30:lion.n.01)" in shown.output
    assert "L1 untested" in shown.output
    by_id = json.loads(run(app, ["concepts", "show", rows["concepts"][0]["id"], "-g", GRAPH, "--json"]).output)
    assert by_id["id"] == rows["concepts"][0]["id"] and by_id["evidence_profile"]["L0"] == "untested"

    doc = json.loads(run(app, ["export", "jsonld", "-g", GRAPH]).output)
    assert len(doc["@graph"]) == 61


def test_errors_are_messages_not_tracebacks():
    for args in (["concepts", "list", "-g", "missing"], ["export", "jsonld", "-g", "missing"],
                 ["wordnet", "import", "dog.n.01", "--fixture", str(WORDNET_FIXTURE)],
                 ["bench", "run", "nope"]):
        result = run(app, args)
        assert result.exit_code == 1 and result.exception.__class__ is SystemExit, args
    imported()
    result = run(app, ["concepts", "show", "wn30:dog.n.01", "-g", GRAPH])
    assert result.exit_code == 1 and "no concept" in result.output


def test_wordnet_import_without_download_says_what_to_do():
    result = run(app, ["wordnet", "import", "animal.n.01"])
    assert result.exit_code == 1 and "make wordnet" in result.output


def test_bench_commands():
    listing = run(app, ["bench", "list"])
    assert listing.exit_code == 0 and "22 targets" in listing.output and "hierarchical-concepts#17" in listing.output
    assert "(unreviewed source)" in listing.output
    assert len(json.loads(run(app, ["bench", "list", "--phase", "P2", "--json"]).output)) == 5
    result = run(app, ["bench", "run"])
    assert result.exit_code == 0
    assert result.output.count("[not implemented]") == 22 and "22 not implemented" in result.output


def test_doctor():
    result = run(app, ["doctor"])
    assert result.exit_code == 0 and "data dir" in result.output and "wordnet 3.0" in result.output


def test_console_script_is_installed():
    out = subprocess.run([sys.executable, "-m", "ontokit.cli", "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "wordnet" in out.stdout and "bench" in out.stdout


# ---------------------------------------------------------------------------- MCP


def call(tool: str, **arguments):
    result = asyncio.run(mcp_server.server.call_tool(tool, arguments))
    assert not result.is_error, result.content
    structured = result.structured_content
    if structured is None:  # tools typed `-> dict` return their JSON as text
        return json.loads(result.content[0].text)
    return structured["result"] if set(structured) == {"result"} else structured


def test_mcp_server_exposes_the_skeleton_tools():
    tools = {t.name: t for t in asyncio.run(mcp_server.server.list_tools())}
    assert set(tools) == {"list_graphs", "list_concepts", "show_concept", "import_wordnet_subtree",
                          "list_bench_targets"}
    assert all(t.description for t in tools.values())
    assert "cache" not in " ".join(tools)  # long-running model jobs stay out of the server


def test_mcp_tools_round_trip():
    imported()
    assert [g["name"] for g in call("list_graphs")] == [GRAPH]
    found = call("list_concepts", graph=GRAPH, query="lion", limit=3)
    assert found["total"] == 5 and len(found["concepts"]) == 3
    shown = call("show_concept", graph=GRAPH, concept="wn30:lion.n.01")
    assert shown["parents"][0]["aliases"] == ["wn30:big_cat.n.01"] and shown["evidence"] == []
    targets = call("list_bench_targets", phase="P1")
    assert len(targets) == 5 and not any(t["implemented"] for t in targets)
