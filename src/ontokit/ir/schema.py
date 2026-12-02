"""The ontokit intermediate representation (IR): pydantic records for a concept graph.

Design choices and where they come from (corpus refs are `<doc id>#<section>`; read one
with `uv run research-etl-kit section <ref>`):

- **Representation-first identity.** Record ids are opaque (`c_<16 hex>`); names such as
  WordNet's `animal.n.01` are `ExternalId` aliases. A concept discovered in a model has
  no name at all (plan §2 principle 1; language-for-communication-mit#1, coconut#7).
- **Typed geometry.** `ConceptType` is a hypothesis to test, not an assumption (plan §2
  principle 2; geometry-of-concepts-dissertation#34, #35; lattice-representation#7;
  shape-happens#11).
- **Measurement and intervention are stored separately** on a `Grounding`, because probe
  and steering directions differ outside the causal inner product (lrh-geometry#15) and
  decodable does not imply causally used (hierarchical-concepts#21).
- **Locus is a parameter.** Every grounding names model revision, layer, head, site,
  token position and basis (brittle-minds#22; beliefs-in-heads#11).
- **Evidence stores results, not verdicts.** An `Evidence` record holds the metric, its
  uncertainty and its null/ceiling baselines. Whether it supports its claim is computed
  by a versioned rule in `ontokit.ir.evidence`, never declared by the writer. The
  validators here only check that a record of a given level *could* be assessed
  (plan §1.5, §4.6; locate-steer-improve#40).

Established vs speculative: the record shapes follow the plan's §4.3 sketch, which is our
design inference (*speculative*), not something a paper prescribes. Models marked
`PROVISIONAL` have no producer or consumer yet and are expected to change.
"""

from __future__ import annotations

import hashlib
import json
import re
from enum import IntEnum
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "0.3.0"

# --------------------------------------------------------------------------- ids

ID_PREFIXES = {
    "concept": "c", "grounding": "g", "relation": "r", "evidence": "e",
    "assertion": "a", "transfer_map": "t", "dataset": "d",
}
_ID_RE = {kind: re.compile(rf"^{p}_[0-9a-f]{{16}}$") for kind, p in ID_PREFIXES.items()}
_ANY_ID_RE = re.compile(r"^[cgreatd]_[0-9a-f]{16}$")
_REF_RE = re.compile(r"^[a-z0-9][a-z0-9-]*#\d+$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_MOVING_REVISIONS = {"", "main", "master", "latest", "head"}


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 kept as-is."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def make_id(kind: str, *parts: Any) -> str:
    """Deterministic opaque id: `<prefix>_<first 16 hex of sha256(parts)>`.

    The same parts always give the same id, so imports and seeded runs are reproducible.
    """
    return f"{ID_PREFIXES[kind]}_{sha256_hex(canonical_json(list(parts)))[:16]}"


def _check_id(kind: str, value: str) -> str:
    if not _ID_RE[kind].match(value):
        raise ValueError(f"{value!r} is not a {kind} id ({ID_PREFIXES[kind]}_<16 hex>)")
    return value


def _check_sha(value: str | None) -> str | None:
    if value is not None and not _SHA_RE.match(value):
        raise ValueError("expected a 64-character lowercase hex sha256")
    return value


class Record(BaseModel):
    """Base for all IR records: unknown fields are errors, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    def content_json(self) -> str:
        return canonical_json(self.model_dump(mode="json"))


# ------------------------------------------------------------------ shared pieces


class ModelRef(Record):
    """A model at a pinned revision (plan §2 principle 10)."""

    id: str = Field(min_length=1)
    revision: str

    @field_validator("revision")
    @classmethod
    def _pinned(cls, v: str) -> str:
        if v.strip().lower() in _MOVING_REVISIONS:
            raise ValueError("revision must be pinned (a commit sha or weights hash), "
                             f"not a moving ref like {v!r}")
        return v


class VectorRef(Record):
    """Pointer to an array held outside the records (`ConceptGraph.vectors`)."""

    key: str = Field(pattern=r"^v_[0-9a-f]{16}$")
    shape: tuple[int, ...]
    dtype: str
    sha256: str

    _sha = field_validator("sha256")(_check_sha)


class ExternalId(Record):
    """A name for a concept in some outside scheme, e.g. `wn30` / `animal.n.01`."""

    scheme: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    value: str = Field(min_length=1)


class Label(Record):
    """A text annotation. Labels are optional and their quality is measured
    (plan §1.4; adag#8 for simulator scores, lattice-representation#15 for the risk of
    LLM-generated ground truth)."""

    text: str = Field(min_length=1)
    lang: str = "en"
    source: str = Field(min_length=1)
    quality: dict[str, float] = Field(default_factory=dict)
    human_verified: bool = False
    llm_generated: bool = False


# ------------------------------------------------------------------ concept types

ManifoldMetric = Literal["linear", "log", "semicircular", "circular", "cluster", "sphere", "haversine"]
Modality = Literal["B", "D", "I", "emotion", "knowledge", "fact"]


class DirectionType(Record):
    """Binary attribute as a direction (lrh-geometry#7)."""

    kind: Literal["direction"] = "direction"


class PolytopeType(Record):
    """Categorical concept as a polytope; a simplex for "natural" categories
    (geometry-of-concepts-dissertation#34, #73)."""

    kind: Literal["polytope"] = "polytope"
    simplex: bool | None = None
    #: The category names, when a source declares them (a database enum's labels).
    categories: list[str] | None = None


class HierarchyNodeType(Record):
    """Node of a hierarchy represented as an orthogonal direct sum
    (geometry-of-concepts-dissertation#35)."""

    kind: Literal["hierarchy_node"] = "hierarchy_node"


class HalfSpaceAttributeType(Record):
    """Attribute as a half-space; intersections form an FCA lattice
    (lattice-representation#7-#13)."""

    kind: Literal["halfspace_attribute"] = "halfspace_attribute"


class ManifoldType(Record):
    """Ordinal or cyclic concept as a manifold with an explicit metric. The metric names
    are the SMDS distance library (shape-happens#11)."""

    kind: Literal["manifold"] = "manifold"
    metric: ManifoldMetric
    intrinsic_dim: int | None = Field(default=None, ge=1)


class AgentStateType(Record):
    """A mental state of an agent (tom-agents-bdi#6)."""

    kind: Literal["agent_state"] = "agent_state"
    modality: Modality


class UntypedType(Record):
    """No geometric hypothesis yet. A concept taken from a source that says nothing about
    its form in a model (a free-text database column, an identifier) is none of the types
    above, and guessing one would break "type is a hypothesis to test" (plan §2
    principle 2). *Speculative*: our addition, for concepts seeded from databases."""

    kind: Literal["untyped"] = "untyped"


ConceptType = Annotated[
    Union[DirectionType, PolytopeType, HierarchyNodeType, HalfSpaceAttributeType,
          ManifoldType, AgentStateType, UntypedType],
    Field(discriminator="kind"),
]

# -------------------------------------------------------------------------- locus

Site = Literal["embed", "resid_pre", "resid_mid", "resid_post", "attn_z", "attn_out",
               "mlp_out", "logits"]
TokenPosition = Union[int, Literal["last", "first", "mean", "all"]]


class Locus(Record):
    """Where in a model something is read or written.

    `site` says where in the network; `basis` says in which coordinates (the model's own,
    or a feature dictionary's). `attn_z` is one head's output before the attention output
    projection, the quantity head-level probes and ITI shift (beliefs-in-heads#11).
    """

    site: Site
    layer: int | tuple[int, int] | None = None
    head: int | None = Field(default=None, ge=0)
    token_position: TokenPosition = "last"
    basis: str = Field(default="model", pattern=r"^(model|(sae|clt|transcoder):\S+)$")

    @model_validator(mode="after")
    def _consistent(self) -> "Locus":
        if self.site in ("embed", "logits"):
            if self.layer is not None:
                raise ValueError(f"site {self.site!r} takes no layer")
        elif self.layer is None:
            raise ValueError(f"site {self.site!r} needs a layer")
        if isinstance(self.layer, tuple):
            lo, hi = self.layer
            if lo < 0 or hi < lo:
                raise ValueError("layer range must be (lo, hi) with 0 <= lo <= hi")
        elif isinstance(self.layer, int) and self.layer < 0:
            raise ValueError("layer must be >= 0")
        if (self.head is not None) != (self.site == "attn_z"):
            raise ValueError("head is required for site 'attn_z' and forbidden elsewhere")
        return self

    def key(self) -> str:
        """Short readable identifier, unique per locus; used to name cached tensors."""
        layer = "-" if self.layer is None else (
            f"{self.layer[0]}-{self.layer[1]}" if isinstance(self.layer, tuple) else str(self.layer))
        head = "" if self.head is None else f".h{self.head}"
        basis = "" if self.basis == "model" else f"@{self.basis}"
        return f"{self.site}.l{layer}{head}.t{self.token_position}{basis}"


class ModelLocus(Record):
    model: ModelRef
    locus: Locus


# ---------------------------------------------------------------------- grounding

InnerProduct = Literal["euclidean", "causal", "whitened"]
Fidelity = Literal["none", "topological", "isometric_up_to_scale", "metric"]


class SubspaceRef(Record):
    """PROVISIONAL. A rank-`rank` subspace; `basis` has shape (rank, d)."""

    PROVISIONAL: ClassVar[bool] = True
    kind: Literal["subspace"] = "subspace"
    basis: VectorRef
    rank: int = Field(ge=1)


class ManifoldChart(Record):
    """PROVISIONAL. A fitted manifold: a projection (d, k) into chart coordinates under
    `metric` (shape-happens#10). P2 will define what else a chart must carry."""

    PROVISIONAL: ClassVar[bool] = True
    kind: Literal["manifold_chart"] = "manifold_chart"
    metric: ManifoldMetric
    projection: VectorRef
    stress: float | None = None


class Grounding(Record):
    """One concept, located in one model at one locus.

    A top-level record (not nested in `Concept`) because a locus sweep produces hundreds
    per concept and they must be queryable by model, layer and site (plan §2 principle 4).
    `measure` is the probe-side direction and `intervene` the steering-side one; they
    coincide only under the causal inner product (lrh-geometry#15). `fidelity` is the
    level verified for a manifold or a transferred grounding (origins-manifolds#10).
    """

    id: str
    concept_id: str
    model: ModelRef
    locus: Locus
    inner_product: InnerProduct = "euclidean"
    measure: VectorRef | None = None
    intervene: VectorRef | None = None
    chart: Annotated[Union[SubspaceRef, ManifoldChart], Field(discriminator="kind")] | None = None
    fidelity: Fidelity | None = None
    estimator: str | None = None
    dataset_id: str | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def _valid(self) -> "Grounding":
        _check_id("grounding", self.id)
        _check_id("concept", self.concept_id)
        if self.dataset_id is not None:
            _check_id("dataset", self.dataset_id)
        if self.measure is None and self.intervene is None and self.chart is None:
            raise ValueError("a grounding needs at least one of measure, intervene or chart")
        if self.measure and self.intervene and self.measure.shape[-1] != self.intervene.shape[-1]:
            raise ValueError("measure and intervene vectors must have the same width")
        return self


# ------------------------------------------------------------------------ concept


class Concept(Record):
    id: str
    type: ConceptType
    labels: list[Label] = Field(default_factory=list)
    definition: str | None = None
    aliases: list[ExternalId] = Field(default_factory=list)
    source: str = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> "Concept":
        _check_id("concept", self.id)
        return self


# ----------------------------------------------------------------------- relation

RelationKind = Literal["is_a", "part_of", "has_attribute", "references", "lattice_meet",
                       "lattice_join", "linear_map", "attribution_edge", "coactivation",
                       "causal_edge"]
#: Instances of the source per instance of the target, then the reverse.
Cardinality = Literal["one_to_one", "many_to_one", "many_to_many"]
_DOMAIN_KINDS = ("has_attribute", "references")


class LinearMap(Record):
    """Affine map between hidden states, x_target ~ W x_source + b
    (hierarchical-concepts#8, #9)."""

    W: VectorRef
    b: VectorRef | None = None


class JoinStep(Record):
    """One equality join between two physical tables: `left_columns` equal
    `right_columns`, pairwise. Tables are named as `schema.table`."""

    left_table: str = Field(min_length=1)
    left_columns: list[str] = Field(min_length=1)
    right_table: str = Field(min_length=1)
    right_columns: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> "JoinStep":
        if len(self.left_columns) != len(self.right_columns):
            raise ValueError("a join step needs as many right_columns as left_columns")
        return self


class PhysicalJoin(Record):
    """How a `references` relation is carried in one database catalog: the tables and
    columns to join, from the relation's source to its target. One step for a foreign
    key, two for a join table. `declared` is True if that catalog declares the key
    itself, False if its tables merely have the columns that another catalog's key names.
    *Speculative*: our addition; see `ontokit.ir.io.sql`."""

    catalog: str = Field(pattern=r"^[a-z0-9_]+:.+$")
    steps: list[JoinStep] = Field(min_length=1)
    declared: bool


class PhysicalColumn(Record):
    """Where an attribute is stored in one database catalog, and with what type.
    *Speculative*: our addition; see `ontokit.ir.io.sql`."""

    catalog: str = Field(pattern=r"^[a-z0-9_]+:.+$")
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)
    data_type: str = Field(min_length=1)
    nullable: bool


class Relation(Record):
    """A typed relation between concepts (plan IR-3).

    Direction: `sources -> target`. For `is_a` and `part_of` the source is the child or
    part and the target the parent or whole. `lattice_meet` / `lattice_join` say that
    `target` is the meet / join of `sources` (lattice-representation#11-#13).
    `realized_by` lists groundings in which the relation is realized in a model.

    Two kinds describe a domain rather than a model (*speculative*: our addition, for
    concepts seeded from databases; see `ontokit.ir.io.sql`):

    - `has_attribute`: the source is an entity concept and the target one of its
      attributes.
    - `references`: a named association from the source entity to the target entity.
      `predicate` names it (a foreign key's columns, a join table's name). An entity may
      reference itself (an employee's manager is an employee).

    For both, `cardinality` counts source instances against target instances, and
    `optional` says whether a source instance may lack a target. `joins` says how a
    `references` relation is carried in each database catalog that can express it, and
    `columns` where a `has_attribute` relation's attribute is stored in each.
    """

    id: str
    kind: RelationKind
    sources: list[str] = Field(min_length=1)
    target: str
    realized_by: list[str] = Field(default_factory=list)
    linear_map: LinearMap | None = None
    weight: float | None = None
    predicate: str | None = Field(default=None, min_length=1)
    cardinality: Cardinality | None = None
    optional: bool | None = None
    joins: list[PhysicalJoin] = Field(default_factory=list)
    columns: list[PhysicalColumn] = Field(default_factory=list)
    source: str = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> "Relation":
        _check_id("relation", self.id)
        for c in (*self.sources, self.target):
            _check_id("concept", c)
        for g in self.realized_by:
            _check_id("grounding", g)
        lattice = self.kind in ("lattice_meet", "lattice_join")
        if lattice and len(self.sources) < 2:
            raise ValueError(f"{self.kind} needs at least two sources")
        if not lattice and len(self.sources) != 1:
            raise ValueError(f"{self.kind} takes exactly one source")
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("sources must be distinct")
        if not lattice and self.kind != "references" and self.sources[0] == self.target:
            raise ValueError("a relation cannot link a concept to itself")
        if (self.predicate is not None) != (self.kind == "references"):
            raise ValueError("predicate is required for kind 'references' and forbidden elsewhere")
        if self.kind not in _DOMAIN_KINDS and (self.cardinality is not None or self.optional is not None):
            raise ValueError("cardinality and optional apply only to 'has_attribute' and 'references'")
        if self.joins and self.kind != "references":
            raise ValueError("joins apply only to 'references'")
        if len({j.catalog for j in self.joins}) != len(self.joins):
            raise ValueError("at most one join per catalog")
        if self.columns and self.kind != "has_attribute":
            raise ValueError("columns apply only to 'has_attribute'")
        if len({c.catalog for c in self.columns}) != len(self.columns):
            raise ValueError("at most one column per catalog")
        if (self.linear_map is not None) != (self.kind == "linear_map"):
            raise ValueError("linear_map is required for kind 'linear_map' and forbidden elsewhere")
        if self.kind in ("attribution_edge", "coactivation") and self.weight is None:
            raise ValueError(f"{self.kind} needs a weight")
        return self


# ----------------------------------------------------------------------- datasets


class Dataset(Record):
    """A dataset (prompts, pairs, labels) that groundings and evidence were computed on.

    `sha256` is over the dataset's canonical content. Synthetic and LLM-generated data
    are flagged because the corpus shows they can make a benchmark circular
    (lattice-representation#15; plan §2 principle 9).
    """

    id: str
    name: str = Field(min_length=1)
    sha256: str
    n_items: int = Field(ge=0)
    source: str = Field(min_length=1)
    license: str | None = None
    split: str | None = None
    synthetic: bool = False
    llm_generated: bool = False
    generator_model: str | None = None
    human_adjudicated: bool = False
    path: str | None = None

    _sha = field_validator("sha256")(_check_sha)

    @model_validator(mode="after")
    def _valid(self) -> "Dataset":
        _check_id("dataset", self.id)
        if self.llm_generated and not self.generator_model:
            raise ValueError("an LLM-generated dataset must name its generator_model")
        return self


# ----------------------------------------------------------------------- evidence


class EvidenceLevel(IntEnum):
    """The rungs of plan §4.6. They are *not* cumulative: the corpus shows decodable,
    structured and causal dissociating (hierarchical-concepts#21, #24; shape-happens#40),
    so a subject gets a per-rung profile (`ontokit.ir.evidence.profile`), not one level."""

    L0_PROPOSED = 0
    L1_DECODABLE = 1
    L2_STRUCTURED = 2
    L3_CAUSAL_SUPPRESSION = 3
    L4_CAUSAL_TARGETING = 4
    L5_ROBUST = 5
    L6_TRANSFERABLE = 6


class Baseline(Record):
    """One control attached to a result.

    - `null`: the result must beat it (shuffled labels, matched random sets, ...).
    - `ceiling`: an upper reference the result is reported against (self-swap).
    - `contrast`: reported for comparison only (e.g. layers chosen by similarity).

    A baseline is a point (`value`) or a sampled null distribution (`k` draws with
    `mean`, `sd` and `quantiles` keyed by probability, e.g. "0.95"). Permutation nulls
    need the distribution form: comparing to the null's mean is what manufactures
    structure (aristotelian-view#16-#20).
    """

    role: Literal["null", "ceiling", "contrast"] = "null"
    value: float | None = None
    k: int | None = Field(default=None, ge=1)
    mean: float | None = None
    sd: float | None = Field(default=None, ge=0)
    quantiles: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid(self) -> "Baseline":
        for q in self.quantiles:
            if not 0.0 < float(q) < 1.0:
                raise ValueError(f"quantile key {q!r} must be a probability in (0, 1)")
        if self.value is None and not self.quantiles and self.mean is None:
            raise ValueError("a baseline needs a value, a mean or quantiles")
        if (self.quantiles or self.mean is not None) and self.value is None and self.k is None:
            raise ValueError("a sampled baseline must record k, the number of draws")
        return self


class Scope(Record):
    """The limits a result was obtained under. Recorded on every result rather than
    generalized silently (plan §9; lrh-geometry#36; beliefs-in-heads#18)."""

    models: list[ModelRef] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["en"])
    token_scope: Literal["single_token", "multi_token", "mixed"] | None = None
    domains: list[str] = Field(default_factory=list)
    notes: str | None = None


Operator = Literal["add", "caa", "ablate_zero", "ablate_mean", "patch", "project_out"]


class InterventionSpec(Record):
    """How a causal claim was produced (plan V-1; circuit-tracing#11; probe-prompting#15).

    `attention` says whether attention patterns were frozen during the intervention;
    `kl_veto` is the largest off-target KL divergence the experimenter accepts.
    """

    locus: Locus
    operator: Operator
    vector: VectorRef | None = None
    attention: Literal["frozen", "free"] = "free"
    multipliers: list[float] = Field(default_factory=list)
    kl_veto: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _valid(self) -> "InterventionSpec":
        if self.locus.layer is None:
            raise ValueError("an intervention needs a layer (or layer range)")
        if self.operator in ("add", "caa", "project_out") and self.vector is None:
            raise ValueError(f"operator {self.operator!r} needs a vector")
        if self.operator in ("add", "caa") and not self.multipliers:
            raise ValueError(f"operator {self.operator!r} needs at least one multiplier")
        return self


#: Baselines a record of each level must carry before it can be assessed at all.
#: Names are a P0 convention and are expected to change in P1 (rule version below).
REQUIRED_BASELINES: dict[EvidenceLevel, dict[str, str]] = {
    EvidenceLevel.L3_CAUSAL_SUPPRESSION: {"random_matched": "null"},
    EvidenceLevel.L4_CAUSAL_TARGETING: {"random_matched": "null", "influence_topk": "null"},
    EvidenceLevel.L6_TRANSFERABLE: {"self_swap": "ceiling", "random_rotation": "null",
                                    "shuffled_rotation": "null"},
}


class Evidence(Record):
    """One test result about one or more records (plan IR-4).

    `level` is the rung the test addresses, not a verdict. Links run one way, from
    evidence to `subjects`, so the ledger is append-only and adding evidence never
    changes a concept's content hash.

    Minimum content per level (checked here so the record can be assessed later):

    - L1+: at least one `null` baseline, a `seed`, a `dataset_id` and a `scope` naming
      the model(s).
    - L3+: an `intervention`.
    - L3, L4, L6: the named baselines in `REQUIRED_BASELINES` (matched random sets,
      probe-prompting#15, #17; self-swap and random/shuffled rotations, platos-key#2).
    - L4: `intervention.kl_veto` and a reported `secondary["off_target_kl"]`.
    - L5: at least two `conditions` (perturbations, domains or seeds; brittle-minds#15).
    - LLM-judged metrics name their `judge_model` (llms-annotate-graphs#7).
    """

    id: str
    subjects: list[str] = Field(min_length=1)
    claim: str = Field(min_length=1)
    test: str = Field(min_length=1)
    level: EvidenceLevel
    metric: str = Field(min_length=1)
    value: float
    higher_is_better: bool = True
    n: int | None = Field(default=None, ge=1)
    ci: tuple[float, float] | None = None
    ci_level: float = Field(default=0.95, gt=0, lt=1)
    baselines: dict[str, Baseline] = Field(default_factory=dict)
    secondary: dict[str, float] = Field(default_factory=dict)
    conditions: list[str] = Field(default_factory=list)
    intervention: InterventionSpec | None = None
    seed: int | None = None
    dataset_id: str | None = None
    scope: Scope | None = None
    refs: list[str] = Field(default_factory=list)
    metric_source: Literal["programmatic", "llm_judge", "human"] = "programmatic"
    judge_model: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    recorded_at: AwareDatetime

    @model_validator(mode="after")
    def _valid(self) -> "Evidence":
        _check_id("evidence", self.id)
        for s in self.subjects:
            if not _ANY_ID_RE.match(s):
                raise ValueError(f"subject {s!r} is not a record id")
        for r in self.refs:
            if not _REF_RE.match(r):
                raise ValueError(f"ref {r!r} is not a corpus ref (<doc id>#<section>)")
        if self.dataset_id is not None:
            _check_id("dataset", self.dataset_id)
        if self.ci is not None and not self.ci[0] <= self.value <= self.ci[1]:
            raise ValueError("ci must be (lo, hi) with lo <= value <= hi")
        if self.metric_source == "llm_judge" and not self.judge_model:
            raise ValueError("an LLM-judged metric must name its judge_model")

        lvl, missing = self.level, []
        if lvl >= EvidenceLevel.L1_DECODABLE:
            if not any(b.role == "null" for b in self.baselines.values()):
                missing.append("at least one null baseline")
            if self.seed is None:
                missing.append("seed")
            if self.dataset_id is None:
                missing.append("dataset_id")
            if self.scope is None or not self.scope.models:
                missing.append("scope naming the model(s)")
        if lvl >= EvidenceLevel.L3_CAUSAL_SUPPRESSION and self.intervention is None:
            missing.append("intervention")
        for name, role in REQUIRED_BASELINES.get(lvl, {}).items():
            b = self.baselines.get(name)
            if b is None or b.role != role:
                missing.append(f"baseline {name!r} with role {role!r}")
        if lvl == EvidenceLevel.L4_CAUSAL_TARGETING:
            if self.intervention is not None and self.intervention.kl_veto is None:
                missing.append("intervention.kl_veto")
            if "off_target_kl" not in self.secondary:
                missing.append("secondary['off_target_kl']")
        if lvl == EvidenceLevel.L5_ROBUST and len(self.conditions) < 2:
            missing.append("at least two conditions")
        if missing:
            raise ValueError(f"{lvl.name} evidence is missing: " + "; ".join(missing))
        return self


# ------------------------------------------------------------------- transfer map


class TransferMap(Record):
    """PROVISIONAL. A map carrying representations from one model locus to another, or
    into a shared hub space (plan A-5, A-6; platos-key#2, #3, an unreviewed blog post).

    `retention` is transfer accuracy as a fraction of the self-swap ceiling. Evidence for
    the map is in the ledger (`Evidence.subjects` contains this id)."""

    PROVISIONAL: ClassVar[bool] = True
    id: str
    source: ModelLocus
    target: ModelLocus | Literal["hub"]
    kind: Literal["procrustes_scale", "wasserstein_procrustes", "ridge", "whitened", "mlp"]
    rotation: VectorRef
    scale: float = Field(default=1.0, gt=0)
    means: tuple[VectorRef, VectorRef] | None = None
    n_components: int | None = Field(default=None, ge=1)
    fit_on: str
    transfer_acc: float | None = Field(default=None, ge=0, le=1)
    self_swap_acc: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _valid(self) -> "TransferMap":
        _check_id("transfer_map", self.id)
        _check_id("dataset", self.fit_on)
        if self.target == "hub" and self.n_components is None:
            raise ValueError("a map into the hub space must state n_components")
        return self

    @property
    def retention(self) -> float | None:
        if self.transfer_acc is None or not self.self_swap_acc:
            return None
        return self.transfer_acc / self.self_swap_acc


# ---------------------------------------------------------------------- assertion

TimePoint = Union[AwareDatetime, Annotated[int, Field(ge=0)]]


class ConceptExpr(Record):
    """PROVISIONAL. Content of an assertion: a predicate concept applied to arguments
    (concept ids or literals), optionally negated, with the source text if any."""

    PROVISIONAL: ClassVar[bool] = True
    predicate: str
    args: list[str] = Field(default_factory=list)
    negated: bool = False
    text: str | None = None

    @model_validator(mode="after")
    def _valid(self) -> "ConceptExpr":
        _check_id("concept", self.predicate)
        return self


class Assertion(Record):
    """PROVISIONAL. A bitemporal, agent-indexed fact or mental state (plan IR-5).

    Two time axes: *valid time* (`valid_from`, `valid_to`: when the holder held it, as a
    datetime or a dialogue turn index) and *record time* (`recorded_at`: when we wrote it
    down). Models answer about pre-update beliefs near chance (dynamic-tom#8) and stating
    the time does not change the probed representation (brittle-minds#20), so the store,
    not the model, keeps belief history.
    """

    PROVISIONAL: ClassVar[bool] = True
    id: str
    holder: str = Field(min_length=1)
    modality: Modality
    content: ConceptExpr
    valid_from: TimePoint
    valid_to: TimePoint | None = None
    recorded_at: AwareDatetime
    superseded_by: str | None = None
    source: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _valid(self) -> "Assertion":
        _check_id("assertion", self.id)
        if self.superseded_by is not None:
            _check_id("assertion", self.superseded_by)
            if self.superseded_by == self.id:
                raise ValueError("an assertion cannot supersede itself")
        if self.modality == "fact" and self.holder != "world":
            raise ValueError("a fact is held by 'world'")
        if self.valid_to is not None:
            if isinstance(self.valid_from, int) != isinstance(self.valid_to, int):
                raise ValueError("valid_from and valid_to must both be datetimes or both turn indices")
            if self.valid_to <= self.valid_from:  # type: ignore[operator]
                raise ValueError("valid_to must be after valid_from")
        return self


#: Models with no producer or consumer yet; expect them to change.
PROVISIONAL_MODELS = (SubspaceRef, ManifoldChart, TransferMap, ConceptExpr, Assertion)
