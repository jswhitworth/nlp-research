"""The core must import and work without torch (plan §10 decision 1)."""

import subprocess
import sys

CORE = ["ontokit", "ontokit.ir", "ontokit.ir.store", "ontokit.ir.io.wordnet", "ontokit.ir.io.jsonld",
        "ontokit.ir.io.sql", "ontokit.ir.io.sql.connect", "ontokit.datacontext",
        "ontokit.data_mcp_server",
        "ontokit.geometry.decodability", "ontokit.geometry.controls", "ontokit.bench.registry",
        "ontokit.bench.runner", "ontokit.api", "ontokit.cli", "ontokit.mcp_server",
        "ontokit.models", "ontokit.models.devices"]


def test_core_modules_do_not_import_torch_or_transformers():
    code = (f"import importlib, sys\n"
            f"for m in {CORE!r}: importlib.import_module(m)\n"
            "heavy = sorted(m for m in ('torch', 'transformers', 'tokenizers', 'psycopg', 'snowflake')"
            " if m in sys.modules)\n"
            "print(heavy)\nsys.exit(1 if heavy else 0)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, f"core imported heavy modules: {out.stdout}{out.stderr}"


def test_core_works_with_torch_blocked():
    """Simulate an environment without the [models] extra, whatever is installed."""
    code = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('torch', 'transformers', 'tokenizers'):
            raise ImportError(name + ' is blocked in this test')
sys.meta_path.insert(0, Block())
import numpy as np, tempfile, pathlib, datetime
from ontokit.ir import ConceptGraph, Concept, DirectionType, ModelRef, Locus, make_id, store
from ontokit.ir.datasets import dataset_from_items
from ontokit.geometry.decodability import decodability_test, record_decodability
g = ConceptGraph('t'); c = Concept(id=make_id('concept', 1), type=DirectionType(), source='t'); g.add(c)
rng = np.random.default_rng(0)
r = decodability_test(rng.normal(size=(20, 8)) + 3, rng.normal(size=(20, 8)), seed=0, k_null=20, n_bootstrap=50)
record_decodability(g, concept_id=c.id, model=ModelRef(id='m', revision='r1'), locus=Locus(site='resid_post', layer=0),
                    dataset=dataset_from_items('d', [1], source='t'), result=r, claim='c',
                    recorded_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc))
root = pathlib.Path(tempfile.mkdtemp()); store.save(g, root); assert store.load('t', root) == g
from typer.testing import CliRunner
from ontokit.cli import app
out = CliRunner().invoke(app, ['cache', '--model', 'tiny:llama', '--prompts-file', sys.executable, '--locus', 'logits'])
assert out.exit_code == 1 and 'models extra' in out.output, out.output
print('ok')
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout + out.stderr
