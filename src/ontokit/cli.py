"""Command line: ontokit doctor | graphs | concepts | wordnet | export | cache | bench | mcp."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Optional

import typer

from . import api

app = typer.Typer(no_args_is_help=True, help="Ontology toolkit grounded in model internals.")
concepts_app = typer.Typer(no_args_is_help=True, help="List and show concepts in a stored graph.")
wordnet_app = typer.Typer(no_args_is_help=True, help="Download WordNet and import subtrees.")
export_app = typer.Typer(no_args_is_help=True, help="Export a graph.")
bench_app = typer.Typer(no_args_is_help=True, help="Reproduction targets.")
app.add_typer(concepts_app, name="concepts")
app.add_typer(wordnet_app, name="wordnet")
app.add_typer(export_app, name="export")
app.add_typer(bench_app, name="bench")

Graph = Annotated[str, typer.Option("--graph", "-g", help="Stored graph name")]
AsJson = Annotated[bool, typer.Option("--json", help="Machine-readable output")]


def _fail(message: str) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(1)


def _echo_json(data) -> None:
    typer.echo(json.dumps(data, indent=2, ensure_ascii=False, default=str))


@app.command()
def doctor() -> None:
    """Check the environment: extras, devices, data directory, WordNet, model registry."""
    import importlib.util
    import sys

    from .ir.io import wordnet
    from .paths import data_dir

    failed = False

    def report(ok: bool | None, name: str, detail: str) -> None:
        typer.echo(f"[{ {True: 'ok  ', False: 'FAIL', None: '--  '}[ok] }] {name}: {detail}")

    report(True, "python", sys.version.split()[0])
    if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        import torch
        import transformers

        from .models.devices import available_devices, resolve_device

        devices = [d for d, ok in available_devices().items() if ok]
        report(True, "models extra", f"torch {torch.__version__}, transformers {transformers.__version__}")
        report(True, "devices", f"{', '.join(devices)} (auto -> {resolve_device('auto')})")
        import yaml

        reg = yaml.safe_load((Path(__file__).parent / "models" / "registry.yaml").read_text())
        for name, entry in reg.items():
            report(None, f"model {name}", f"{entry['id']}@{entry['revision'][:12]} "
                   f"({'gated, ' if entry.get('gated') else ''}{entry['tier']}; pinned, weights fetched only on use)")
    else:
        report(None, "models extra", "not installed (uv sync --extra models); the core works without it")
    try:
        d = data_dir()
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".write-test"
        probe.write_text("")
        probe.unlink()
        report(True, "data dir", str(d))
    except OSError as exc:
        failed = True
        report(False, "data dir", f"not writable ({exc})")
    wn = wordnet.default_root()
    report(True if (wn / "data.noun").exists() else None, f"wordnet {wordnet.WORDNET_VERSION}",
           str(wn) if (wn / "data.noun").exists() else "not downloaded (make wordnet)")
    report(True, "graphs", f"{len(api.list_graphs())} stored")
    typer.echo("All required checks passed." if not failed else "Fix the FAIL items above.")
    raise typer.Exit(1 if failed else 0)


@app.command()
def graphs(as_json: AsJson = False) -> None:
    """List stored concept graphs."""
    rows = api.list_graphs()
    if as_json:
        return _echo_json(rows)
    if not rows:
        typer.echo("No graphs yet. Try: ontokit wordnet import feline.n.01")
    for r in rows:
        typer.echo(f"{r['name']}: {r['concepts']} concepts, {r['relations']} relations, "
                   f"{r['groundings']} groundings, {r['evidence']} evidence  [{r['graph_sha256'][:12]}]")


# ----------------------------------------------------------------------- concepts


@concepts_app.command("list")
def concepts_list(graph: Graph, limit: Annotated[int, typer.Option("-k", "--limit")] = 50,
                  query: Annotated[Optional[str], typer.Option("-q", "--query", help="Substring of a label or alias")] = None,
                  as_json: AsJson = False) -> None:
    """List a graph's concepts."""
    try:
        out = api.list_concepts(graph, limit=limit, query=query)
    except Exception as exc:  # noqa: BLE001 - report store errors as messages
        _fail(str(exc))
    if as_json:
        return _echo_json(out)
    for c in out["concepts"]:
        typer.echo(f"{c['id']}  {', '.join(c['aliases']) or '-':<32} {c['label'] or '-'}"
                   f"  [{c['type']}, {c['groundings']} groundings]")
    typer.echo(f"{len(out['concepts'])} of {out['total']} concepts in {graph}")


@concepts_app.command("show")
def concepts_show(concept: Annotated[str, typer.Argument(help="Concept id or alias, e.g. wn30:cat.n.01")],
                  graph: Graph, as_json: AsJson = False) -> None:
    """Show one concept with its neighbours, groundings and evidence."""
    try:
        c = api.show_concept(graph, concept)
    except KeyError as exc:
        _fail(exc.args[0])
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    if as_json:
        return _echo_json(c)
    typer.echo(f"{c['id']}  {', '.join(c['aliases'])}  [{c['type']['kind']}, source {c['source']}]")
    typer.echo(f"  labels: {', '.join(label['text'] for label in c['labels']) or '-'}")
    if c["definition"]:
        typer.echo(f"  definition: {c['definition']}")
    for name in ("parents", "children"):
        items = [f"{x['label'] or x['id']} ({', '.join(x['aliases']) or x['id']})" for x in c[name]]
        typer.echo(f"  {name}: {'; '.join(items) or '-'}")
    typer.echo(f"  groundings: {len(c['groundings'])}")
    for g in c["groundings"]:
        sides = "+".join(s for s, has in (("measure", g["has_measure"]), ("intervene", g["has_intervene"])) if has)
        typer.echo(f"    {g['id']}  {g['model']}@{g['revision'][:10]}  {g['locus']}  "
                   f"{g['estimator'] or '-'}  [{sides or 'chart'}; {g['inner_product']}]")
    typer.echo(f"  evidence: {len(c['evidence'])}")
    for e in c["evidence"]:
        nulls = ", ".join(f"{n} q95={b['quantiles'].get('0.95', float('nan')):.3f}" if b.get("quantiles")
                          else f"{n}={b.get('value', b.get('mean'))}" for n, b in e["baselines"].items())
        ci = f" CI [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]" if e["ci"] else ""
        typer.echo(f"    {e['id']}  {e['level']}: {e['status'].upper()}  {e['metric']}={e['value']:.3f}{ci}"
                   f"  vs {nulls}  ({e['test']})")
    profile = " · ".join(f"{k} {v}" for k, v in c["evidence_profile"].items())
    typer.echo(f"  profile (rule {c['evidence_rule_version']}): {profile}")


# ------------------------------------------------------------------------ wordnet


@wordnet_app.command("download")
def wordnet_download(force: bool = False) -> None:
    """Fetch the pinned WordNet 3.0 archive into the data directory (about 10 MB)."""
    from .ir.io import wordnet

    path = wordnet.download(force=force)
    typer.echo(f"WordNet {wordnet.WORDNET_VERSION} (nltk_data {wordnet.NLTK_DATA_COMMIT[:12]}) at {path}")


@wordnet_app.command("import")
def wordnet_import(root: Annotated[str, typer.Argument(help="Root synset, e.g. animal.n.01")],
                   graph: Annotated[Optional[str], typer.Option("--graph", "-g", help="Graph to create or extend")] = None,
                   max_depth: Annotated[Optional[int], typer.Option(help="Levels below the root to take")] = None,
                   fixture: Annotated[Optional[Path], typer.Option(help="Read a JSON extract instead of the download")] = None) -> None:
    """Import a WordNet subtree as HierarchyNode concepts with is_a relations."""
    try:
        r = api.import_wordnet(root, graph=graph, max_depth=max_depth, fixture=fixture)
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    typer.echo(f"{r['graph']}: {r['concepts']} concepts, {r['relations']} relations "
               f"(+{r['added_concepts']} concepts, +{r['added_relations']} relations)  "
               f"[{r['graph_sha256'][:12]}]\n  {r['path']}")


# ------------------------------------------------------------------------- export


@export_app.command("jsonld")
def export_jsonld(graph: Graph,
                  output: Annotated[Optional[Path], typer.Option("-o", "--output")] = None) -> None:
    """Export the symbolic projection (concepts and relations) as JSON-LD with SKOS terms."""
    from .ir import store
    from .ir.io.jsonld import to_jsonld

    try:
        doc = to_jsonld(store.load(graph))
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))
    text = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    if output:
        output.write_text(text)
        typer.echo(f"{output}: {len(doc['@graph'])} nodes")
    else:
        typer.echo(text, nl=False)


# -------------------------------------------------------------------------- cache


@app.command()
def cache(model: Annotated[str, typer.Option(help="Registry name (gemma-2-2b, llama-3.1-8b), hub id, or tiny:llama / tiny:gemma2")],
          prompts_file: Annotated[Path, typer.Option(help="Text file, one prompt per line")],
          locus: Annotated[list[str], typer.Option(help="site[:layer[:head]][@position]; layer may be lo-hi; repeatable")],
          revision: Annotated[Optional[str], typer.Option(help="Commit sha (required for hub ids outside the registry)")] = None,
          device: str = "auto", dtype: str = "auto", seed: int = 0,
          local_files_only: Annotated[bool, typer.Option(help="Never download; use the local hub cache")] = False) -> None:
    """Cache activations for prompts at the given loci. A repeated run is a cache hit.

    Hub models are downloaded by transformers on first use; the default models are gated
    and several GB. `tiny:*` builds a random model locally to exercise the pipeline.
    """
    try:
        from .models import tiny
        from .models.cache import ActivationCache, ActivationRequest
        from .models.devices import resolve_device, resolve_dtype
        from .models.loading import load_model, resolve_model
    except ImportError:
        _fail("`ontokit cache` needs the models extra: uv sync --extra models")
    from .ir.loci import parse_loci

    prompts = tuple(line.strip() for line in prompts_file.read_text().splitlines() if line.strip())
    try:
        loci = tuple(l for spec in locus for l in parse_loci(spec))
        dev = resolve_device(device)
        dt = resolve_dtype(dtype, dev)
        if model.startswith("tiny:"):
            kind = model.split(":", 1)[1]
            tokenizer = tiny.word_tokenizer(prompts)
            net = tiny.tiny_model(kind, vocab_size=len(tokenizer), seed=seed).to(dev)
            ref = tiny.tiny_ref(kind, net, tokenizer)
            from .models.devices import torch_dtype

            net = net.to(torch_dtype(dt))
        else:
            ref = resolve_model(model, revision)
            net, tokenizer = load_model(ref, device=dev, dtype=dt, local_files_only=local_files_only)
        request = ActivationRequest(model=ref, prompts=prompts, loci=loci, dtype=dt, device=dev, seed=seed)
        result = ActivationCache().get_or_compute(request, net, tokenizer)
    except Exception as exc:  # noqa: BLE001
        _fail(f"{type(exc).__name__}: {exc}")
    typer.echo(f"{'HIT ' if result.hit else 'MISS'} run {result.key[:16]}  model {ref.id}@{ref.revision[:12]}  "
               f"{len(prompts)} prompts x {len(loci)} loci  {dev}/{dt}  forward passes: {result.forward_passes}")
    typer.echo(f"  activations sha256 {result.activations_sha256}\n  {result.path}")


# -------------------------------------------------------------------------- bench


@bench_app.command("list")
def bench_list(phase: Annotated[Optional[str], typer.Option(help="P1..P6")] = None,
               module: Annotated[Optional[str], typer.Option(help="Plan module, e.g. G-5")] = None,
               as_json: AsJson = False) -> None:
    """List reproduction targets (dataset, expected values, tolerances, corpus refs)."""
    rows = api.list_bench_targets(phase=phase, module=module)
    if as_json:
        return _echo_json(rows)
    for t in rows:
        flag = "  (unreviewed source)" if t["unreviewed_source"] else ""
        typer.echo(f"{t['id']}  [{t['module']}, {t['phase']}, {t['tier']}]  {', '.join(t['refs'])}{flag}")
        typer.echo(f"    {t['dataset']}" + (f" · {t['model']}" if t["model"] else ""))
        for m in t["metrics"]:
            typer.echo(f"    - {m['name']}: {m['expected']}")
    typer.echo(f"{len(rows)} targets; tolerances are provisional")


@bench_app.command("run")
def bench_run(ids: Annotated[Optional[list[str]], typer.Argument(help="Target ids (default: all)")] = None,
              phase: Annotated[Optional[str], typer.Option(help="P1..P6")] = None) -> None:
    """Run reproduction targets. In P0 every target reports "not implemented"."""
    from .bench import runner

    try:
        runs = runner.run(ids, phase=phase)
    except KeyError as exc:
        _fail(exc.args[0])
    counts: dict[str, int] = {}
    for r in runs:
        counts[r.status] = counts.get(r.status, 0) + 1
        typer.echo(f"[{r.status.replace('_', ' ')}] {r.target.id}: {r.detail or '; '.join(r.failures) or 'ok'}")
    typer.echo(", ".join(f"{n} {s.replace('_', ' ')}" for s, n in sorted(counts.items())))
    raise typer.Exit(1 if counts.get("failed") or counts.get("error") else 0)


@app.command()
def mcp() -> None:
    """Run the ontokit MCP server on stdio (configured in .mcp.json)."""
    from .mcp_server import main

    main()


if __name__ == "__main__":
    app()
