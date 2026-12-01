"""`catalog_reader.py` must work as a single file, without this project.

Someone asked for a snapshot should need that one file and their database's driver. So
it may import only the standard library at module level, and it is run here from a copy
in an empty directory with `ontokit` and `pydantic` blocked.
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

from okhelpers import shop_duckdb
from typer.testing import CliRunner

from ontokit.cli import app
from ontokit.ir.io.sql import SchemaSnapshot, catalog_reader, import_snapshot

READER = Path(catalog_reader.__file__)

#: Runs a script by path with this project's packages made unimportable.
RUNNER = """
import runpy, sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('ontokit', 'pydantic', 'typer', 'research_etl_kit'):
            raise ImportError(name + ' is blocked in this test')
sys.meta_path.insert(0, Block())
script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name='__main__')
"""


def standalone(tmp_path, *args):
    copy = tmp_path / "alone" / "catalog_reader.py"
    copy.parent.mkdir(exist_ok=True)
    copy.write_text(READER.read_text())
    return subprocess.run([sys.executable, "-c", RUNNER, str(copy), *args], capture_output=True, text=True,
                          cwd=copy.parent)


def test_reader_imports_only_the_standard_library():
    tree = ast.parse(READER.read_text(), feature_version=(3, 9))  # and parses as Python 3.9
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import on line {node.lineno}"
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in sys.stdlib_module_names, f"{name} is not in the standard library"


def test_standalone_reader_matches_the_ontokit_command(tmp_path):
    db = tmp_path / "shop.duckdb"
    shop_duckdb(db).close()
    alone, inside = tmp_path / "out" / "alone.json", tmp_path / "inside.json"

    out = standalone(tmp_path, "--engine", "duckdb", "--path", str(db), "-o", str(alone))
    assert out.returncode == 0, out.stderr
    line = "duckdb shop: 10 tables (9 with a primary key), 1 views, 9 foreign keys (9 enforced)"
    assert out.stdout.strip() == f"{alone}: {line}"

    result = CliRunner().invoke(app, ["sql", "snapshot", "--engine", "duckdb", "--path", str(db), "-o", str(inside)])
    assert result.exit_code == 0 and line in result.output

    a, b = SchemaSnapshot.load(alone), SchemaSnapshot.load(inside)  # the standalone file validates
    assert a.model_copy(update={"captured_at": b.captured_at}) == b
    assert a.extractor.startswith("ontokit-catalog-reader ")
    assert import_snapshot(a)[1]["entities"] == 9
    assert "INSERT" not in READER.read_text().upper().replace("IS_INSERTABLE", "")


def test_standalone_dry_run_and_errors(tmp_path):
    out = standalone(tmp_path, "--engine", "snowflake", "--database", "ANALYTICS", "--schema", "PUBLIC", "--dry-run")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == catalog_reader.dry_run_text("snowflake", database="ANALYTICS", schemas=["PUBLIC"])
    assert out.stdout.count(";\n") == 7 and "nothing was connected to or run" in out.stdout

    for args, message in ((["--engine", "duckdb", "--path", "x"], "give the snapshot file to write"),
                          (["--engine", "duckdb", "-o", "x.json"], "needs --path"),
                          (["--engine", "postgres", "--database", "D", "--dry-run"], "applies to Snowflake"),
                          (["--engine", "duckdb", "--path", str(tmp_path / "none.duckdb"), "-o", "x.json"], "no DuckDB file")):
        out = standalone(tmp_path, *args)
        assert out.returncode == 1 and message in out.stderr and "Traceback" not in out.stderr, (args, out.stderr)
    assert not (tmp_path / "alone" / "x.json").exists()
    help_text = standalone(tmp_path, "--help").stdout
    assert "no table's rows are read" in " ".join(help_text.split()) and "--dry-run" in help_text


def test_the_admin_guide_names_the_file_and_the_pinned_driver():
    from ontokit.paths import REPO_ROOT

    guide = (REPO_ROOT / "SNOWFLAKE-SNAPSHOT.md").read_text()
    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    pin = next(line.split('"')[1] for line in pyproject.splitlines() if line.startswith("snowflake = "))
    assert pin in guide and "catalog_reader.py" in guide
    assert str(READER.relative_to(REPO_ROOT)) in guide
    assert json.loads(json.dumps(pin)) == "snowflake-connector-python==5.2.0"
