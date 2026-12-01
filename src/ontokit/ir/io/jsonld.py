"""JSON-LD export of a graph's *symbolic projection* (plan IR-7).

The projection keeps what classical tools can use: concepts with labels, definitions and
external identifiers, and the relations between them. `is_a` maps to `skos:broader`;
other relation kinds and the evidence profile use an `ontokit:` vocabulary. Vectors,
groundings' geometry and evidence details are not exported: they have no SKOS or OWL
counterpart.

*Speculative*: OWL/SKOS interoperability is not covered by the research corpus (plan
§3.1, §9). `skos:broader` is deliberately weaker than `rdfs:subClassOf`; the export
makes no description-logic commitments.
"""

from __future__ import annotations

from ..evidence import RULE_VERSION
from ..graph import ConceptGraph

ONTOKIT_NS = "https://github.com/jswhitworth/nlp-research/ontokit#"

CONTEXT = {
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "dcterms": "http://purl.org/dc/terms/",
    "ontokit": ONTOKIT_NS,
    "prefLabel": "skos:prefLabel",
    "altLabel": "skos:altLabel",
    "definition": "skos:definition",
    "notation": "skos:notation",
    "broader": {"@id": "skos:broader", "@type": "@id"},
    "inScheme": {"@id": "skos:inScheme", "@type": "@id"},
    "source": "dcterms:source",
    "conceptType": "ontokit:conceptType",
    "evidenceProfile": "ontokit:evidenceProfile",
    "groundingCount": "ontokit:groundingCount",
    "relationKind": "ontokit:relationKind",
    "relationSource": {"@id": "ontokit:relationSource", "@type": "@id"},
    "relationTarget": {"@id": "ontokit:relationTarget", "@type": "@id"},
    "predicate": "ontokit:predicate",
    "cardinality": "ontokit:cardinality",
}


def _iri(record_id: str) -> str:
    return f"ontokit:{record_id}"


def to_jsonld(graph: ConceptGraph) -> dict:
    scheme = f"ontokit:graph/{graph.name}"
    nodes: list[dict] = [{
        "@id": scheme, "@type": "skos:ConceptScheme", "prefLabel": graph.name,
        "ontokit:schemaVersion": graph.schema_version, "ontokit:graphHash": graph.content_hash(),
        "ontokit:evidenceRuleVersion": RULE_VERSION,
    }]
    for cid, c in sorted(graph.concepts.items()):
        node: dict = {"@id": _iri(cid), "@type": "skos:Concept", "inScheme": scheme,
                      "conceptType": c.type.kind, "source": c.source}
        if c.labels:
            node["prefLabel"] = {"@value": c.labels[0].text, "@language": c.labels[0].lang}
            if len(c.labels) > 1:
                node["altLabel"] = [{"@value": label.text, "@language": label.lang} for label in c.labels[1:]]
        if c.definition:
            node["definition"] = c.definition
        if c.aliases:
            node["notation"] = [f"{a.scheme}:{a.value}" for a in c.aliases]
        parents = graph.parents(cid)
        if parents:
            node["broader"] = [_iri(p) for p in parents]
        node["groundingCount"] = len(graph.groundings_of(cid))
        node["evidenceProfile"] = {f"L{int(lvl)}": status for lvl, status in graph.profile(cid).items()}
        nodes.append(node)
    for rid, r in sorted(graph.relations.items()):
        if r.kind == "is_a":
            continue  # already expressed as skos:broader
        node = {"@id": _iri(rid), "@type": "ontokit:Relation", "relationKind": r.kind,
                "relationSource": [_iri(s) for s in r.sources], "relationTarget": _iri(r.target),
                "source": r.source}
        if r.predicate:
            node["predicate"] = r.predicate
        if r.cardinality:
            node["cardinality"] = r.cardinality
        nodes.append(node)
    return {"@context": CONTEXT, "@graph": nodes}
