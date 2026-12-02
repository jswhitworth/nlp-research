# Plan: a modern ontology toolkit grounded in the research corpus

Status: draft plan for 2027 · Written 2026-12-01 · Source: the 40 processed documents in `data/processed/`

Updated 2026-12-01: added `platos-key` (Hazy Research, "Plato's Key"). It is the corpus's first *functional* test of cross-model concept transfer and changes A-5, A-6, principle 6, evidence level L6, the controls, the targets and bridges B5, B6 and B9.

Updated 2026-12-01 (P0): the §10 decisions are settled and P0 is implemented as `src/ontokit/` (see `ONTOKIT.md`). §11 lists where the implementation departs from this plan.

Updated 2026-12-01 (compute): no model runs locally. Model internals run on rented GPUs (RunPod); API models (OpenRouter) serve only the layers that need no internals. See §5.1. P1 now starts with a remote-workflow step, P1.0 (§8.1).

Updated 2026-12-01 (database seed): an importer that seeds a concept graph from a relational catalog (Postgres, Snowflake, DuckDB), outside the phase roadmap. It adds IR-8, a sixth pipeline (§4.4) and two IR changes. See §12.

## 0. Scope and how to read this

**What "ontology research" means here.** The reading list has no thread called "ontology". The whole corpus, though, is about the questions an ontology toolkit has to answer:

- what the concepts are;
- how they are typed and ordered (hierarchies, lattices, manifolds);
- how they relate;
- whose beliefs they are, and when;
- how they compose into meanings and world models;
- how to tell whether a structure we write down is actually the one a model uses.

This plan therefore treats all nine threads as the evidence base. Classical ontology engineering (OWL, description logics, SKOS, ontology learning from text) is *not* in the corpus (see §9).

**Citations.** Refs are `<doc id>#<section>` and can be read with `uv run research-etl-kit section <ref>` or the `research` MCP server. Section numbers follow the current extraction and can shift if a paper is re-extracted.

**Claim labels.** Following `AGENTS.md`:
- A claim followed by refs is **established**: it reports what the cited paper says.
- A claim marked *Speculative* is our design inference or a research bet.

**How this was produced.** The six thread groups were each read in full (methods, results, limitations, key appendices). Their findings were consolidated, and 12 load-bearing numbers were re-checked against the source sections. All 12 matched. `platos-key` was added later and read in full.

**Source quality.** `platos-key` is an unreviewed blog post with no paper, code or data release. Its rotation formula did not survive extraction. Claims that rest on it are marked "(blog)".

---

## 1. What the research says a modern ontology toolkit must do

Classical ontology tooling treats a concept as a **symbol**: a named class with axioms over it. The corpus says three different things about concepts, and each has design consequences.

### 1.1 A concept is a geometric object with a type, not just a symbol

Binary attributes are directions. The **causal inner product** (introduced by Park et al.) is an inner product, derived from the model's unembedding covariance, under which concepts that can vary independently come out orthogonal. Under it, probe (measurement) and steering (intervention) vectors unify (lrh-geometry#7, #14, #15).

| Concept kind | Geometric form | Refs |
|---|---|---|
| Categorical | polytopes; simplices for "natural" categories | geometry-of-concepts-dissertation#34, #73 |
| Hierarchy | direct sum of orthogonal pieces (WordNet, Gemma-2B) | geometry-of-concepts-dissertation#35, #38 |
| Attributes with thresholds | half-spaces whose intersections form an FCA concept lattice, with meet and join | lattice-representation#7–#13, #20–#22 |
| Ordinal or cyclic (dates, years, colours, character counts, places) | curved manifolds with a metric | origins-manifolds#4, #10; shape-happens#17, #24; manipulate-manifolds#6 |

A one-dimensional direction is the wrong type for ordinal concepts. It cannot be rotated by linear maps (manipulate-manifolds#13). It can also look right when it is not: a 1-D probe reaches R² = 0.985 on a representation that is not a line (manipulate-manifolds#4).

→ The toolkit needs **typed concept geometries** and must test which type fits.

### 1.2 A concept is grounded at a specific place in a specific model, and "decodable" ≠ "used"

Where concepts live varies:
- Other-agent beliefs emerge in the middle layers, while the "oracle" (true world state) is decodable early (brittle-minds#22).
- Truth is more steerable through attention heads than through the residual stream (beliefs-in-heads#11).
- A decoder that reads all positions (LatentQA) beats single-token linear probes (tom-agents-bdi#18).

Decodability and causal use separate:
- Qwen3-14B decodes hierarchies well but cannot be steered by them (hierarchical-concepts#21).
- Cross-domain maps keep accuracy but lose causality (hierarchical-concepts#24).
- Instruction tuning lowers causality (hierarchical-concepts#46).

Geometric fit is not evidence of use either. Manifold stress and task accuracy correlate in one subset (shape-happens#21) but not across the main models (shape-happens#40).

The same split holds *across* models (blog, platos-key#2):
- A closed-form rotation plus one global scale lets one LLM use another's factual-recall keys.
- Transfer accuracy is a median 41%, against 55% for self-swap (swapping in the recipient's own key), so the rotation keeps 73% of that ceiling.
- Choosing swap layers by mutual-kNN similarity, the Platonic Representation paper's main metric, gives only 4.5%.
- Similarity peaks in the first 5% of depth; transfer peaks at 22–38%.

→ Every grounding must record its **locus** (model, revision, layer, head, token position, basis). Every concept must carry **separate measurement and intervention evidence**.

### 1.3 A concept participates in computation, belief and world models

**Relations are often linear maps:**
- Child→parent maps between hidden states (hierarchical-concepts#8, #9).
- An attention head's query–key (QK) matrix "twists" one manifold onto another (manipulate-manifolds#11, #12).
- Edges in attribution graphs (circuit-tracing#7).

**Beliefs are indexed by agent and time.** LLMs answer correctly about current beliefs 63.9% of the time but about beliefs held before an update only 27.7%, near the 25% chance level (dynamic-tom#8). Stating the time explicitly does not change the probed representation (brittle-minds#20). So the model cannot serve as its own belief history.

**World models can be executable.** Language can be translated into probabilistic programs that condition, query and *define* new concepts (word-to-world-models#13, #14, #46–#49). Programs synthesized on demand track human judgments where LLMs alone do not (open-world-cognition#14, #15). Posteriors from such programs can then be distilled back into an LLM:

| Source | R² with human judgments | Ref |
|---|---|---|
| Fine-tuned LLM | 0.775 | prob-programs-inductive#10 |
| Synthesized programs (MSA) | 0.769 | prob-programs-inductive#10 |
| Base LLM | 0.509 | prob-programs-inductive#10 |

**Meaning composes by type.** Grammar types map functorially to meaning spaces (grefenstette-thesis#30). Text can be read as a circuit in which entities are wires and sentences are gates that update them (math-text-structure#14, #15). Equal circuits are proposed to mean equal meanings (distilling-text-circuits#24, #37–#47). A knowledge graph is what remains when gate order is forgotten (distilling-text-circuits#54).

### 1.4 Language is one interface to concepts, not their medium

- Reasoning about others' beliefs, maths, chess and planning do not depend on the brain's language network (language-for-communication-mit#1; the Nature paper is paywalled in the corpus, see §9).
- Reasoning states can live in continuous latent space with no tokens. Coconut's latent states hold several frontier nodes at once on ProsQA (coconut#7, #9).
- Forcing reasoning through the vocabulary creates a "semantic bottleneck" (latent-cot-survey#2).

→ **Concept identity is keyed to representations.** Text labels are optional, and their reliability is measured.

### 1.5 The field's main failure is artifacts, so controls are a feature

The corpus repeatedly shows estimators manufacturing structure:

| Artifact | Ref |
|---|---|
| Set inclusion alone yields hierarchical orthogonality, even with shuffled embeddings | geometry-of-concepts-dissertation#77 |
| Raw spectral concentration is confounded with anisotropy | concepts-whisper#18 |
| The benefit of causal whitening for transport equals that of a random eigenbasis with a matched spectrum | concepts-whisper#14 |
| The apparent cross-modal "convergence" trend largely vanishes under permutation calibration (linear CKA vs capability: r 0.86 → 0.45) | aristotelian-view#25 |
| Fixed-k neighbourhood alignment collapses as the gallery grows (0.135 → 0.008) | platos-cave#3, #7 |
| Autointerp scores reward coherence, not mechanism | llms-annotate-graphs#31 |
| An early target-recovery metric did not replicate | probe-prompting#64 |
| Lattice ground truth was generated by GPT-4o, which makes the benchmark partly circular | lattice-representation#15 |

→ The toolkit's **evidence ledger, null baselines and control suite** are core capabilities, not extras.

---

## 2. Design principles

Each principle follows from the evidence above.

1. **Representation-first identity.** A concept is identified by its groundings. Labels and definitions are annotations with measured quality (§1.4).
2. **Typed geometry.** The supported types are: binary direction, categorical polytope, hierarchy (orthogonal direct sum), attribute half-space (lattice), continuous or cyclic manifold with an explicit metric, and agent-state. Type is a hypothesis to be tested, not an assumption (§1.1).
3. **Measurement ≠ intervention.** Store probe vectors and steering vectors separately. Report decodability and causality as separate numbers, every time (§1.2).
4. **Locus is a parameter.** There are no default layers. Every analysis sweeps layers, heads and token positions, and records the winner along with the sweep (brittle-minds#22; beliefs-in-heads#10; latent-thoughts-tuning#46).
5. **Every claim carries its controls.** The geometry, steering and alignment APIs run the applicable baselines automatically and attach them to the result (§1.5, §4.5).
6. **Calibrate before comparing; swap before claiming transfer.**
   - Cross-model and cross-modal *similarity* claims use permutation-calibrated scores, k/n sweeps and dataset descriptors (aristotelian-view#16–#20; platos-cave#26, #27).
   - A *transfer* claim needs a functional swap test. Similarity metrics must never choose the layers for transfer: layers chosen by mutual-kNN transfer at about a tenth of the rate of layers chosen by transfer (blog, platos-key#2).
   - A transferred concept promises only the fidelity level and task that were verified: topological, isometric up to scale, or metric (origins-manifolds#10).
7. **Backends are swappable.** This covers:
   - feature bases: neurons, per-layer transcoders, cross-layer transcoders (CLTs);
   - probabilistic programming languages (PPLs): WebPPL, Pyro, Gen;
   - semantic categories: vectors, relations, density matrices, neural.
   The corpus disagrees on which is best for each (circuit-tracing#20 vs adag#11; prob-programs-inductive#5; compositional-framework#1).
8. **Explicit time, agent and provenance.** Mental-state and fact records are bitemporal (valid time + record time), agent-indexed and provenance-tagged. Every latent state records how it was produced (latent-cot-survey#6–#19).
9. **Synthetic ground truth is suspect.** Keep human-adjudicated gold sets next to LLM-generated ones. Mark LLM-judged metrics as such (lattice-representation#15; prob-programs-inductive#13; llms-annotate-graphs#7).
10. **Reproducible by construction.** Pin model revisions, fix seeds, hash datasets, and regression-test against published "golden numbers" (§6). This follows `AGENTS.md`.

---

## 3. Capability catalogue

Maturity has three levels:
- **M** (mature): strong multi-model evidence and open code; implement first.
- **E** (emerging): solid evidence but narrow (one model family or synthetic tasks), or expensive.
- **X** (experimental): qualitative evidence only, or known instability; ship behind an `experimental` flag.

### 3.1 Concept model and storage (the IR)

| # | Capability | Basis | Mat. |
|---|---|---|---|
| IR-1 | Concept records with a typed geometry. The types are `Direction`, `Polytope`, `HierarchyNode`, `HalfSpaceAttribute`, `Manifold(metric=…)` and `AgentState`. | §1.1 refs; origins-manifolds#4; shape-happens#11 | M |
| IR-2 | Grounding records: model id and revision, locus (layer, head, token position, basis), inner product used (Euclidean, causal, whitened), measurement vector, intervention vector, subspace or chart. | lrh-geometry#15; hierarchical-concepts#8, #9; beliefs-in-heads#11 | M |
| IR-3 | Typed relations, each pointing to the grounding that realizes it. The kinds are:<br>• subsumption and part-of<br>• lattice meet and join<br>• linear-map relation (W, b)<br>• attribution edge<br>• co-activation weight<br>• causal edge | lattice-representation#11–#13; hierarchical-concepts#8; circuit-tracing#7, #15 | M |
| IR-4 | Evidence ledger: each claim records its test, metric, value, baselines and controls, the intervention spec, seed, dataset hash and refs. Each claim also gets an **evidence level** (§4.6). | §1.5; locate-steer-improve#40 | M |
| IR-5 | Bitemporal, agent-indexed assertions: holder, content, modality (B/D/I, emotion, knowledge), valid-from/valid-to, superseded-by, source turn. | dynamic-tom#5, #7; tom-agents-bdi#6 | M |
| IR-6 | Provenance tags for latent states: horizontal vs vertical, how initialised, how supervised. | latent-cot-survey#6–#19 | E |
| IR-7 | Import and export: WordNet subtrees, Wikidata/ISO hierarchies, BATS pairs. Export to JSON-LD, OWL/SKOS for the symbolic projection, and Parquet/safetensors for vectors. | geometry-of-concepts-dissertation#37; hierarchical-concepts#14; lrh-geometry#35. *OWL/SKOS interop is speculative* (not in corpus) | M |

| IR-8 | Seed from a relational catalog: tables as entity concepts, columns as attribute concepts, foreign keys as named `references` relations, each marked as enforced or only declared. Reads declarations, never rows. | *Speculative*: not in the corpus. The core mapping is the W3C Direct Mapping (§9). The geometry type given to each column is a hypothesis in the sense of §1.1. | E |

### 3.2 Model access

| # | Capability | Basis | Mat. |
|---|---|---|---|
| MA-1 | Hooks for open-weight models (HF transformers / plain torch hooks). Cache the residual stream, per-head outputs, MLP outputs and unembeddings at chosen token positions, with sharding (device_map). | adag#9; shape-happens#15 | M |
| MA-2 | Adapters for published feature dictionaries: Gemma Scope and Llama Scope SAEs and transcoders, the public Gemma-2-2B CLT "clt-hp", and per-layer transcoder training. | concepts-whisper#20; probe-prompting (reproducibility); crv#47 | M |
| MA-3 | Logit access, to support resampling generated programs (PPoT, §3.7) and latent-state readout. | ppot#9; coconut#3 | M |

### 3.3 Geometry engine

| # | Capability | What it computes | Basis | Mat. |
|---|---|---|---|---|
| G-1 | Inner products | Euclidean; causal ⟨u,v⟩ = uᵀCov(γ)⁻¹v; whitening g(y). Null: matched-spectrum Σ with Haar-random eigenvectors. | lrh-geometry#14; concepts-whisper#14 | M |
| G-2 | Concept estimators | • Difference of means from counterfactual pairs, with leave-one-out alignment vs 100K random pairs<br>• LDA with Ledoit–Wolf shrinkage<br>• Logistic probe<br>• Mass-mean probe<br>• Contrastive activation addition (CAA) vector | lrh-geometry#17; geometry-of-concepts-dissertation#37; beliefs-in-heads#7; brittle-minds#16 | M |
| G-3 | Vector features and polytopes | Magnitude-bearing ℓ̄_w; polytope or simplex for categorical concepts; categorical subspace. | geometry-of-concepts-dissertation#34, #73, #74 | E |
| G-4 | Hierarchy-orthogonality checker | The four orthogonalities of Thm 3.3.5, the parent/child steering table, and **mandatory** controls: an independent 70/30 split, shuffled embeddings, random parent. | geometry-of-concepts-dissertation#35, #38, #76, #77 | E |
| G-5 | Child→parent linear maps (LHE) | Averaged-Jacobian maps for each domain and depth, multi-token, at mid layers. Parent vectors via low-rank pseudo-inverse. Rank sweep (peaks at about 150–250). | hierarchical-concepts#8, #9, #13, #23 | M |
| G-6 | FCA half-space lattice | Attribute direction (Σ₊+Σ₋+λI)⁻¹(μ₊−μ₋) with a midpoint threshold. Soft incidence σ(α(v·ℓ−τ)); a δ-cut gives a complete lattice. Concept profiles; soft inclusion, meet (min), join (max). Option to whiten first (*speculative*: the paper did not whiten, lattice-representation#16). | lattice-representation#7–#13, #17, #18, #38 | E |
| G-7 | Manifold fitting (SMDS) | Classical MDS on label distances, then ridge regression (α = 0.1). Held-out stress. Distance library: linear, log, semicircular, circular, cluster, sphere, haversine. Model selection by CV + Friedman/Nemenyi + bootstrap. Shuffled-label control. | shape-happens#10, #11, #15, #37, #42, #45, #46 | M |
| G-8 | Fidelity tests | Homeomorphism (rank order along kNN geodesics); local cosine–distance law; isometry and scale. Reports a **fidelity level**. | origins-manifolds#6, #9, #10 | E |
| G-9 | Feature-family ↔ manifold analysis | PCA of mean residuals per value; features as receptive fields tiling the manifold; ringing/Fourier diagnostics. | manipulate-manifolds#5–#9, #30 | E |
| G-10 | Spectral diagnostics | Energy profile over the eigenbasis of Σ, Gini deviation, spectral centre of mass. Norm-matched random null (required). Unembedding vs activation profiles side by side. | concepts-whisper#13, #15, #18, #23 | M |
| G-11 | Subspace overlap and topology | (1/r)‖V_AᵀV_B‖²_F between domains; persistent-homology Wasserstein distance. | hierarchical-concepts#24, #25, #51 | E |
| G-12 | Dual (Bregman) coordinates | φ(λ) = E[γ\|λ]; primal (AND-like) vs dual (OR-like) interpolation. | geometry-of-concepts-dissertation#43, #44 | X |

### 3.4 Discovery and annotation

| # | Capability | Basis | Mat. |
|---|---|---|---|
| D-1 | Per-prompt attribution graphs over a pluggable basis (neurons/RelP, per-layer transcoders, CLT). Pruned by influence; error nodes kept visible. | circuit-tracing#7, #25; adag#5, #17; crv#49 | M |
| D-2 | Dataset-level feature characterization:<br>• activation profiles<br>• attribution and contribution profiles (BOS excluded)<br>• cross-prompt signatures from probe prompts (CPAS) | circuit-tracing#9; adag#6, #19; probe-prompting#10–#12 | E |
| D-3 | Pluggable groupers that merge features into "supernodes" (candidate concepts):<br>• ADAG spectral clustering<br>• LLM grouping<br>• CPAS rules<br>• manual<br>All scored on one shared harness (§4.5). | adag#7, #11; llms-annotate-graphs#4–#6; probe-prompting#13, #35; circuit-tracing#10 | E |
| D-4 | Labeling with an explainer and a simulator, scored by Pearson r with best-of-n.<br>Interpret Feature/Text Detection with care: the 93.4% figure uses large groups; at sizes comparable to human groups it is 80.8–83.1%, vs 66.6% for humans and 22.1% for random. | adag#8, #21; llms-annotate-graphs#7 | E |
| D-5 | Functional role typing:<br>• SEM-DICT (dictionary-like semantic feature)<br>• SAY-X (output feature that promotes a token)<br>• REL (relational feature)<br>• SEM-CONC (other semantic concept)<br>• REVIEW (uncertain)<br>Thresholds exposed with sensitivity sweeps. | probe-prompting#13, #22, #37, #72 | X |
| D-6 | Global feature-to-feature weights, reweighted by co-activation (TWERA). Flagged as low-reliability: interference, and inhibition is lost. | circuit-tracing#15, #38 | X |
| D-7 | Hypothesis-driven manifold discovery: sweep every concept × distance × layer × position, report ties ("representational polymorphism"). | shape-happens#3, #17 | M |
| D-8 | Graph triage at scale: auto-annotate thousands of graphs, then rank them for human review. | llms-annotate-graphs#11; adag#29 | X |

### 3.5 Causal validation and editing

| # | Capability | Basis | Mat. |
|---|---|---|---|
| V-1 | **Intervention spec** recorded with every causal claim: locus, layer range, attention frozen vs free, multiplier sweep, KL veto. | circuit-tracing#11; probe-prompting#15, #26, #62 | M |
| V-2 | Steering operators (see the operator list below). | brittle-minds#16, #35; beliefs-in-heads#11; manipulate-manifolds#7, #12; shape-happens#20; hierarchical-concepts#13; geometry-of-concepts-dissertation#49, #50; concepts-whisper#27 | M/E/X |
| V-3 | Common steering harness scoring all operators on the same metrics:<br>• target probability<br>• counterfactual-pair mass<br>• off-target KL<br>• rank shifts<br>• perplexity<br>• locality / side effects | geometry-of-concepts-dissertation#52, #82; hierarchical-concepts#44; locate-steer-improve#89, #90 | M |
| V-4 | Separate **suppression** and **targeting** tests against structurally matched random sets and influence-matched top-K sets; paired McNemar test. | probe-prompting#15, #17, #87, #89 | E |
| V-5 | Edit propagation through a hierarchy: edit a parent, score k-hop ancestors as Change vs Preserve, and log "did not move" failures. | hierarchical-concepts#26–#28, #57 | E |
| V-6 | Robustness and perturbation suite: random tokens, misleading statements, time specification, initial belief, distractor "illusion" tokens. | brittle-minds#15, #20; manipulate-manifolds#21 | M |
| V-7 | Belief-likeness scorecard: Accuracy, Use, Coherence (complement rule and P(φ∧ψ) ≤ P(φ) ≤ P(φ∨ψ), from isotonic-calibrated probes), Uniformity across domains. | beliefs-in-heads#4, #10–#13 | E |

Steering operators for V-2, with maturity:
- **M:** additive vector; CAA (contrastive activation addition); ITI (inference-time intervention: per-head shifts along probe directions); head-level mass-mean.
- **E:** subspace mean-substitution patching; SMDS-subspace noise; LHE per-layer norm-scaled edits.
- **X:** dual steering (regularized Newton, α = 5×10⁻³, top-20K-token covariance); spectral-tail projection.

### 3.6 Cross-model and cross-modal alignment

| # | Capability | Basis | Mat. |
|---|---|---|---|
| A-1 | Metric suite: CKA (linear, RBF, unbiased), CCA, SVCCA, PWCCA, RV, RSA, Procrustes, mutual kNN, cycle-kNN, CKNNA. | aristotelian-view#32–#49; platonic-rh#31, #33 | M |
| A-2 | Permutation calibration: order-statistic threshold, s_cal, aggregation-aware max-over-layers, Benjamini–Hochberg FDR, K ≥ 200. | aristotelian-view#16–#20, #24, #25, #73 | M |
| A-3 | Density-robust neighbourhood metrics: query-to-gallery mutual kNN; variable-k IoU; deduplication of many-to-many data; k/n sweeps; truncated-rank RSA/CKA. | platos-cave#25–#27 | E |
| A-4 | Contextualizing baselines: random-init, explicitly aligned VLM and same-modality ceilings; layer × layer heatmaps; compression curves. | where-alignment-emerges#9, #11, #17 | E |
| A-5 | **Concept transfer validated by swapping**:<br>• fit an orthogonal Procrustes rotation (thin SVD) plus one global scale on paired items both models handle<br>• the rotation may be a reflection or semi-orthogonal (different widths)<br>• keep the recipient's scale; a least-squares scale never helped<br>• Wasserstein Procrustes when there are no pairs (87% of paired accuracy)<br>• choose donor and recipient layers on validation *transfer*, split by subject<br>• score by swapping one hidden state and checking the recipient's output, against the self-swap ceiling<br>Afterwards, re-verify the concept's structure and fidelity (G-8) in the recipient. | platos-key#2 (blog) | E |
| A-6 | **Shared hub space**: one rotation per model into a shared, lower-dimensional space instead of one map per pair.<br>• Chaining is the evidence: A→B→C keeps a median 99% of direct A→C accuracy (none of 47 chains below 92%).<br>• Rotations fitted on the top 256 principal components keep 74% (512 keep 87%; 16 keep 4%).<br>• Jointly fitting all models into one space is proposed but untested. | platos-key#3, #5 (blog) | X |

### 3.7 Executable ontology (probabilistic world models)

| # | Capability | Basis | Mat. |
|---|---|---|---|
| W-1 | Backend-neutral world-model IR:<br>• memoized random attributes<br>• derived predicates<br>• higher-order quantifiers<br>• events derived from continuous state<br>• agents as utilities plus a planner<br>Compiled to WebPPL, Pyro and Gen. | word-to-world-models#21, #22, #28, #34, #39, #51; prob-programs-inductive#5 | E |
| W-2 | NL → `condition` / `query` / `define` translator, with the current model code in the prompt to constrain vocabulary. Graded terms ("several", "pretty strong") become *distributions* over thresholds. | word-to-world-models#13–#16, #30, #41 | E |
| W-3 | Growing the ontology from language: `define` new concepts from existing primitives; build a model from a description; edit a model from language. Edits are validated (the paper's own edit demo appears buggy, word-to-world-models#95). | word-to-world-models#46–#53, #95 | X |
| W-4 | On-demand synthesis (MSA): parse → retrieve knowledge + a dependency graph of concepts → synthesize a program → infer. Ensembles over candidate programs. | open-world-cognition#3, #4, #31–#35 | E |
| W-5 | Pluggable inference (rejection, MCMC, sequential Monte Carlo) reporting effective sample size (ESS) and runtime per query. | word-to-world-models#58; open-world-cognition#10 | M |
| W-6 | **Semantic validators** that go beyond "it compiles":<br>• consistency between the dependency graph and the code<br>• unit tests derived from the background text<br>• monotonicity series (S1–S8)<br>• posterior agreement across backends<br>• canonicalizing predicate names | open-world-cognition#4, #32; prob-programs-inductive#5, #10, #13 | E |
| W-7 | Uncertainty over translations, by resampling single-token parts of generated programs from the LLM's logits (PPoT). Kept separate from world uncertainty. | ppot#8, #9, #18, #19 | E |
| W-8 | Distilling posteriors into an LLM by fine-tuning on soft labels (PPT). | prob-programs-inductive#5, #6, #10–#12 | E |

### 3.8 Compositional semantics

| # | Capability | Basis | Mat. |
|---|---|---|---|
| C-1 | Typed functorial composition: pregroup types → meaning spaces. Pluggable semantics: vectors/tensors, relations, density matrices, neural. Flags for operators that are not multilinear (negation, quantifiers). | grefenstette-thesis#30, #87; math-text-structure#9 | E |
| C-2 | Text → circuit through a lambeq `experimental.discocirc` adapter (Bobcat parser + spaCy coreference). Parse failures and coverage are logged separately from model error. | lambeq-discocirc#9–#20 | E |
| C-3 | Queries centred on entities, by discarding wires. Graded entailment via projector inclusion. "Is-a" updates by projector conjugation (order-sensitive). | math-text-structure#10, #17, #19, #21 | X |
| C-4 | Circuit → knowledge-graph projection (forget gate order); circuit equality as a paraphrase test (passive, possessive, relative clause). | distilling-text-circuits#24, #37–#47, #54 | X |
| C-5 | Compositional-generalization harness:<br>• cFact/cScore<br>• productivity, systematicity, substitutivity<br>• overgeneralization<br>• box/fragment-overlap interpretability | compositional-framework#19, #21–#28, #52–#57 | E |

### 3.9 Mental-state and latent-state layer

| # | Capability | Basis | Mat. |
|---|---|---|---|
| S-1 | Perspective-indexed belief probes (protagonist vs oracle) with controls: random-label control task, PCA-k, a sweep from linear probes to sequence decoders. | brittle-minds#9, #11, #14, #19; tom-agents-bdi#18 | M |
| S-2 | BDI read, check and steer: probe or decode B/D/I; consistency across related questions (ALL\*); BDI-conditioned steering. | tom-agents-bdi#6–#10, #15, #16 | E |
| S-3 | Belief trajectory store (IR-5) plus queries: before turn t, after t, when it changed. Pairs the store with probes to test whether prior beliefs are still *represented* even when not *retrieved* (*speculative*). | dynamic-tom#7–#9; brittle-minds#20 | E |
| S-4 | Capturing latent reasoning states: Coconut-style continuous thoughts and fused latents (LT-Tuning). Readout by forced decoding, labelled as **hypotheses**. | coconut#3, #5, #7; latent-thoughts-tuning#14, #15 | X |
| S-5 | Latent-state diagnostics: distance off the embedding manifold, collapse across samples (PCA), entropy per step, check for untied embeddings. | latent-thoughts-tuning#16, #23, #31, #34 | X |

### 3.10 Verification

| # | Capability | Basis | Mat. |
|---|---|---|---|
| R-1 | Graph-based step verifier (CRV), with features at three levels:<br>• global: node counts, top-logit probability and entropy<br>• node: influence, activation statistics, layer histogram, error-node influence<br>• topology: density, centrality, connected components, shortest path<br>Classified by gradient boosting.<br>Results: AUROC 92.47 vs 76.45 on arithmetic; poor zero-shot transfer across domains. | crv#11–#17, #24, #25 | E |
| R-2 | Feature-level repair of reasoning errors (clamping or amplifying a single feature). | crv#30, #61 | X |
| R-3 | Checking ontology structure against model credences: does the model's calibrated credence respect the lattice order (meet ≤ concept ≤ join) and subsumption? *Speculative composition* of V-7 with G-6. | beliefs-in-heads#12; lattice-representation#11–#13 | X |

### 3.11 Interfaces

| # | Capability | Basis |
|---|---|---|
| I-1 | Python API, `typer` CLI, and an **MCP server** that exposes find, ground, validate, steer, query-world-model and diff-ontology, so agents can use the ontology. | Mirrors `research_etl_kit` (cli.py, mcp_server.py) |
| I-2 | Reports: evidence cards per concept, layer-sweep plots, lattice and graph views, alignment heatmaps with null bands. | — |

---

## 4. Architecture

### 4.1 Layers

```
            ┌─────────────────────────────────────────────────────────────┐
 Interfaces │ Python API · CLI (typer) · MCP server · reports             │
            ├─────────────────────────────────────────────────────────────┤
 Reasoning  │ worldmodels/ (W)  compositional/ (C)  mental/ (S)  verify/ (R)│
            ├─────────────────────────────────────────────────────────────┤
 Validation │ interventions/ (V) · controls · evidence ledger · bench/    │
            ├─────────────────────────────────────────────────────────────┤
 Analysis   │ geometry/ (G)  discovery/ (D)  alignment/ (A)               │
            ├─────────────────────────────────────────────────────────────┤
 Access     │ models/ (MA: hooks, cache)  dictionaries/ (SAE, PLT, CLT)   │
            ├─────────────────────────────────────────────────────────────┤
 Core IR    │ Concept · Grounding · Relation · Assertion · Evidence · Prov │
            └─────────────────────────────────────────────────────────────┘
```

### 4.2 Proposed package layout

The working name is `ontokit`. It would be a second package in this repo, so it can reuse the corpus tooling. Heavy dependencies go in optional extras.

```
src/ontokit/
  ir/            schema.py (pydantic), store.py (DuckDB/Parquet + safetensors), io/{jsonld,owl,wordnet,wikidata}.py
  models/        adapters.py, hooks.py, cache.py
  dictionaries/  saes.py, transcoders.py, clt.py
  geometry/      inner_products.py, estimators.py, spectral.py, polytopes.py, hierarchy.py,
                 lattice.py (FCA), lhe.py, manifolds/{smds,distances,fidelity}.py, bregman.py
  discovery/     graphs.py (circuit-tracer / RelP backends), profiles.py, grouping/, labeling/
  interventions/ spec.py, operators/, harness.py, controls.py, metrics.py
  alignment/     metrics.py, calibration.py, sweeps.py
  mental/        assertions.py (bitemporal BDI), probes.py, scorecard.py
  latent/        capture.py, diagnostics.py
  worldmodels/   ir.py, backends/{webppl,pyro,gen}.py, translate.py, synthesize.py, validate.py, ppot.py
  compositional/ lambeq_adapter.py, circuits.py, kg.py, equivalence.py, harness.py
  verify/        crv.py, credence_checks.py
  bench/         registry.py, datasets/, targets.yaml (golden numbers)
  cli.py, mcp_server.py
```

**Extras:**
- `[models]`: torch, transformers
- `[graphs]`: circuit-tracer
- `[ppl]`: pyro; WebPPL through node
- `[compositional]`: lambeq, spacy
- `[topology]`: ripser, persim, POT

The core (IR, lattice, alignment calibration, the world-model IR) runs on a CPU without these extras.

### 4.3 Core data model (sketch)

```python
class Grounding(BaseModel):
    model: str; revision: str
    locus: Locus                      # layer(s), head|None, token_site, basis (resid|head|mlp|sae:<id>|clt:<id>)
    geometry: Literal["euclidean", "causal", "whitened"]
    measure: VectorRef | None         # probe / unembedding-side direction
    intervene: VectorRef | None       # steering / embedding-side direction
    chart: SubspaceRef | ManifoldChart | None
    fidelity: Literal["none", "topological", "isometric_up_to_scale", "metric"] | None

class Concept(BaseModel):
    id: str; type: ConceptType        # Direction | Polytope | HierarchyNode | HalfSpaceAttribute | Manifold | AgentState
    labels: list[Label]               # each with source + measured quality (simulator r, detection score, human?)
    groundings: list[Grounding]
    evidence: list[EvidenceId]

class Evidence(BaseModel):
    claim: str; test: str; metric: str; value: float
    baselines: dict[str, float]       # e.g. random_norm_matched, shuffled_labels, influence_topk
    level: EvidenceLevel              # §4.6
    intervention: InterventionSpec | None
    seed: int; dataset_sha256: str; refs: list[str]   # corpus refs, e.g. "hierarchical-concepts#17"

class TransferMap(BaseModel):        # A-5 / A-6
    source: ModelLocus; target: ModelLocus | Literal["hub"]
    kind: Literal["procrustes_scale", "wasserstein_procrustes", "ridge", "whitened", "mlp"]
    rotation: TensorRef; scale: float; means: tuple[TensorRef, TensorRef]; n_components: int | None
    fit_on: DatasetRef; transfer_acc: float; self_swap_acc: float; evidence: list[EvidenceId]

class Assertion(BaseModel):          # facts and mental states
    holder: AgentId | Literal["world"]; modality: Literal["B","D","I","emotion","knowledge","fact"]
    content: ConceptExpr; valid_from: Time; valid_to: Time | None
    recorded_at: Time; superseded_by: str | None; source: str
```

### 4.4 Main pipelines

1. **Ground an existing ontology**, e.g. a WordNet or Wikidata subtree:
   - Import the hierarchy.
   - Pick a type for each node (binary, categorical, hierarchy) or each attribute (half-space).
   - Estimate groundings (G-2, G-5, G-6), sweeping the locus.
   - Run the hierarchy and lattice checks (G-4, G-6) with controls.
   - Run causal validation (V-3, V-5).
   - Output a concept graph whose evidence levels are attached to every node and edge.
2. **Discover an ontology from a model:**
   - Build attribution graphs on a prompt set (D-1).
   - Characterize, group and label features (D-2 to D-4), and type their roles (D-5).
   - Test the candidate concepts for manifold structure (D-7, G-7, G-8).
   - Validate causally with suppression and targeting tests (V-4).
   - Merge the result into the concept graph as *proposed* concepts.
3. **Build a world model from text:**
   - Translate text into the world-model IR (W-2, W-4).
   - Validate it (W-6).
   - Run inference (W-5).
   - Optionally link world-model variables to model groundings (§7, B4).
4. **Track beliefs in a dialogue:**
   - Write assertions into the bitemporal store (S-3).
   - Probe what the model holds (S-1, S-2).
   - Check coherence (V-7, R-3).
5. **Compare or transfer concepts across models:**
   - Compute calibrated alignment to *describe* similarity (A-1 to A-4).
   - Fit swap-validated transfer maps on held-out items, either directly or through the hub (A-5, A-6).
   - Carry the concept's groundings across.
   - Re-test its structure (hierarchy, lattice, manifold fidelity) in the recipient and assign an evidence level.

6. **Seed an ontology from an organisation's own sources** (*speculative*; added 2026-12-01, see §12):
   - Read a database catalog into a snapshot and import what it declares (IR-8). *Built.*
   - Profile the data, in aggregate only, to infer undeclared keys and subtypes, each scored against a null. *Not built.*
   - Grow the graph from documents and tickets with `define`-style translation (W-2, W-3), recording who said what and when (IR-5). *Not built.*
   - Every item starts at L0 and moves only when sources agree or a person confirms it.

### 4.5 Control suite

Controls run automatically for every applicable test:

| Test family | Built-in controls |
|---|---|
| Concept directions and probes | shuffled labels (Hewitt control task); norm-matched random directions; leave-one-out vs random pairs; PCA-k probes |
| Hierarchy and lattice | independent per-synset split; shuffled embeddings; random parent; Mean and Random baselines |
| Spectral and inner product | norm-matched random vectors; matched-spectrum Haar-random eigenbasis; Euclidean vs causal side by side |
| Manifolds | shuffled-label stress; random subspaces of equal dimension for interventions; tie reporting |
| Steering and patching | random-direction E→ ratio; structurally matched random feature sets; influence-matched top-K; side-effect and locality metrics |
| Alignment | permutation null with aggregation-aware calibration; random-init and same-modality ceilings; k/n sweep |
| Cross-model transfer | self-swap ceiling; random and shuffled rotations; alternative maps compared at the same layers (ridge with and without rescaling, whitened rotation, MLP); Holm-corrected paired tests; layers chosen by similarity reported as a contrast |
| Labels and groups | random grouping; human gold subset; judge-model swap |
| World models | posterior agreement across backends; monotonicity series; split-half human ceiling |

Refs for each control are in the §3 tables.

### 4.6 Evidence levels

The evidence levels follow the survey's ranking of methods by causal strength (locate-steer-improve#40) and the corpus's repeated dissociations.

| Level | Meaning | Minimum test |
|---|---|---|
| L0 | Proposed | a label or grouping only |
| L1 | Decodable | probe beats its control task; selectivity reported |
| L2 | Structured | the geometric type fits better than its controls (orthogonality, lattice, manifold fidelity) |
| L3 | Causal: suppression | ablating or patching changes behaviour more than matched random sets |
| L4 | Causal: targeting | steering produces the *intended* change, beats influence-matched top-K, and side effects stay bounded |
| L5 | Robust | survives the perturbation suite and holds across prompts, domains and seeds |
| L6 | Transferable | a swap test shows the mapped grounding works in the recipient model (beats random and shuffled maps; reported as a fraction of self-swap); structure re-verified there at a stated fidelity level. Calibrated similarity alone does not qualify. |

World-model and compositional claims use a parallel ladder: *executes* → *passes semantic validators* → *agrees across backends* → *fits human judgments within the split-half ceiling*.

---

## 5. Hardware tiers

| Tier | Hardware | What runs |
|---|---|---|
| T0 | CPU / laptop | IR and store; FCA lattice on cached embeddings; alignment calibration (20–52 ms per layer pair with K = 200 on an old GPU, aristotelian-view#66); world-model IR plus PPL inference; small DisCoCirc runs |
| T1 | One 24–48 GB GPU | Gemma-2-2B / Llama-3.2-3B probes, steering, SMDS, Gemma-2-2B CLT graphs (14–24 min per circuit on one L4, probe-prompting reproducibility) |
| T2 | One 80 GB GPU | Llama-3.1-8B probes, LHE, CRV graphs, ADAG; one A100 80GB suffices for where-alignment-emerges (#7) |
| T3 | Multi-GPU / rented | 70B sweeps, training per-layer transcoders (CRV used 4×8 H200, crv#47), full LHE replication (about 900 H200 GPU-hours, hierarchical-concepts#34), the full concepts-whisper 17-model sweep (about 320 GPU-hours, #46) |

**Default target models:** Gemma-2-2B (public SAEs, transcoders and CLT) and Llama-3.1-8B (LHE, CRV, ADAG, beliefs-in-heads). Both are open-weight, and the toolkit requires open weights for everything below the reasoning layer.

### 5.1 Where things run (decided 2026-12-01)

The owner's machine is an M1 Pro with 16 GB, so it is a T0 machine only. All of this section is our decision (*speculative* as to cost and fit until P1.0 has run).

| Where | What runs there |
|---|---|
| Laptop (T0) | The IR and store; every analysis that reads *cached* activations; the bench registry; tests (tiny random models built in-process). No real model is loaded here. |
| Rented GPU pod (RunPod; T1–T3) | Everything that needs a real model's internals: activation caching, and every intervention (steering, patching, ablation), which needs the model in the loop and cannot be done from a cache. |
| API gateway (OpenRouter) | Only work that needs model *outputs*: LLM-judged labelling (D-4), writing probabilistic programs (W-2, W-4), behavioural benchmarks (S-3). |

Why this split works:
- A cache hit needs neither the model nor a GPU, so a run computed on a pod can be analysed on the laptop.
- Activations are stored per prompt, so an interrupted pod resumes without recomputing finished prompts. This makes cheaper interruptible pods usable.
- In half precision Gemma-2-2B is about 5 GB of weights and Llama-3.1-8B about 16 GB, so a 24 GB card should cover activation caching for both. The 80 GB tier is for the heavier methods (LHE Jacobians, attribution graphs).

Limits of the API gateway:
- It never exposes activations, so nothing below the reasoning layer can use it.
- Weights are not pinned. Providers can serve quantized variants and change them without notice. An API model therefore needs its own provenance record (provider, model slug, access date, stated quantization), and its results must never be recorded as evidence about a grounding.
- Token log-probabilities are not available from every provider. PPoT (W-7) needs them, so each provider must be checked before use. *Not yet verified.*

Prices are not recorded here: they change, and none were checked when this was written. Each pod job records its GPU type and wall time so that cost can be worked out from the current price.

---

## 6. Benchmarks and reproduction targets

`bench/targets.yaml` stores published numbers that each module must reproduce, within tolerance, before it counts as done. Only datasets and numbers in the corpus are listed.

| Module | Dataset | Target (source) |
|---|---|---|
| G-2 | BATS 3.0 counterfactual pairs (27 concepts) | 26/27 concepts right-skewed vs random pairs; thing⇒part fails (lrh-geometry#17) |
| G-4 | WordNet synsets with ≥50 tokens, Gemma-2B | parent-contrast steering Δ 5.1–14.4 vs child Δ −0.15–0.38 (geometry-of-concepts-dissertation#38) |
| G-5 | Locations / Persons / Orgs / Organisms / OpenAlex | Llama-3.1-8B Accuracy 0.75, Causality 0.56 vs SVM 0.55/0.35 (hierarchical-concepts#17) |
| V-5 | Same, up to 3 hops | Change 0.30/0.56/0.63, Preserve 0.85 (hierarchical-concepts#28) |
| G-6 | WN-Animal/Plant/Food/Event/Cognition | context-recovery F1 > 78% on physical, > 70% on abstract; subsumption F1 77.1 (lattice-representation#20, #21) |
| G-10 | 17 models, BATS concepts | mean Gini −0.282, all negative (concepts-whisper#15) |
| G-7 | Temporal entity suite + cities | date → circular, duration → log-linear, cities → sphere (shape-happens#17, #24) |
| A-2 | WIT-1024, PRH model set | calibrated linear CKA vs capability r 0.86 → 0.45; mutual kNN ≈ 0.85 (aristotelian-view#25) |
| A-3 | WIT-1024 vs WIT-1M (also LAION-15M) | cross-modal mutual kNN 0.135 → 0.008 at fixed k = 10 (platos-cave#7) |
| A-5 | Factual recall, 16 relations (rebuild: no data released) | transfer median 41% vs self-swap 55% (73% retained); random and shuffled rotations far below; mutual-kNN-selected layers 4.5% (platos-key#2) |
| A-6 | Same, 3-model chains; PCA compression | chains keep 99% of direct accuracy; top-256 PCs keep 74% (platos-key#3) |
| D-4 | 15 circuit-tracer reference graphs (Gemma-2-2B) | Feature Detection 80.8–83.1% at human-comparable group sizes vs human 66.6% (llms-annotate-graphs#7) |
| V-4 | Probe-prompting concept-swap domains | Hit% USA 72.8 vs random 0.7 vs top-K 4.2 (probe-prompting#17) |
| R-1 | CRV Arithmetic / Boolean / GSM8K | Arithmetic AUROC 92.47, FPR@95 37.09 (crv#24) |
| S-1 / V-2 | BigToM | CAA Backward Belief, Llama-2-13b-chat: 31 → 87 (brittle-minds#21) |
| V-7 | True/False statements + logical extensions | Llama top-3 probe accuracy 0.889; negation 0.44–0.67 (beliefs-in-heads#10, #12) |
| S-3 | DToM-Track | post-update 63.9 vs pre-update 27.7 (dynamic-tom#8) |
| S-4 | ProsQA | Coconut 97.0 vs CoT 77.5 (coconut#9) |
| W-4 / W-8 | Model Olympics (MSA data release) | R² with humans 0.769 (MSA), 0.775 (fine-tuned via PPT) (prob-programs-inductive#10) |
| C-2 | SimpleBooks-92 coverage sets | success 0.888 / 0.855 (lambeq-discocirc#19) |
| C-5 | bAbI-6 compositional splits | productivity cScore ≈ 0.52; substitutivity ≈ 0.65 (compositional-framework#59) |
| C-1 | Mitchell & Lapata / transitive / adjective-SVO | ρ 0.17 / 0.21–0.28 / 0.27 vs ceilings 0.40 / 0.62 / 0.48 (grefenstette-thesis#69, #74, #79) |

The code releases named in the papers are listed per thread in the reader notes and should be used as reference implementations where licences allow:
- KihoPark/linear_rep_geometry
- xiongbo010/lattice-representation-hypothesis
- masaki-sakata/linear-hierarchical-encoding
- UKPLab/tmlr2026-manifold-analysis
- ExplainableML/prh-closer-look
- facebookresearch/CRV
- TransluceAI/circuits
- peppinob-ol/attribution-graph-probing
- Supersheep7/beliefs_llms
- gabegrand/world-models
- lio-wong/msa-cogsci-2025-data
- zhang-liyi/llm-inductive
- lambeq

---

## 7. Research bridges the toolkit makes possible (all *speculative*)

Integration is what makes the toolkit worth building. No single paper in the corpus connects these layers. Each bridge below is a candidate 2027 project, sized for a proof of concept (POC) in `pocs/`.

- **B1. Lattice-consistent credences.**
  - Question: do a model's calibrated credences respect the FCA lattice order (P(A∧B) ≤ P(A) ≤ P(A∨B), subsumption ⇒ credence monotonicity)?
  - Combines G-6, V-7, R-3.
  - Builds on beliefs-in-heads#12 and lattice-representation#11–#13.
- **B2. Hierarchy-aware dictionaries.**
  - Question: do SAE/CLT features align with the orthogonal hierarchy basis (ℓ̄_animal, ℓ̄_mammal − ℓ̄_animal, …), or with the co-linear raw parent and child vectors?
  - Both the dissertation and circuit-tracing name this as open (geometry-of-concepts-dissertation#39; circuit-tracing#37).
- **B3. Grounding DisCoCirc wires in LLM entity representations.**
  - Question: do the entity wires of a text circuit correspond to LLM entity representations, and do the gates correspond to measurable state updates?
  - No paper in thread 07 links circuits to transformer internals.
- **B4. World-model variables ↔ internal manifolds.**
  - Question: are the latent variables of a synthesized program (strength, laziness, time) linearly or manifold-decodable from the LLM that wrote it, with matching geometry?
  - word-to-world-models#68 names "probing LLMs for world models" as future work. SMDS (G-7) provides the method.
- **B5. Represented but not retrieved.**
  - Question: in DToM-style dialogues, are pre-update beliefs still linearly decodable even though models answer at chance?
  - Combines S-1 and S-3. Uses dynamic-tom#8 and brittle-minds#20.
  - A related result (blog, platos-key#4): 56% of factual-recall misses are "dark memories", facts the model stores but fails to recall. A rotated key from another model recovers 18% of them, against at most 1.1% for controls.
  - Second arm: can a rotated key from a model that *does* track the earlier belief unlock it?
- **B6. Ontology transfer with stated fidelity.**
  - Task: move a grounded WordNet sub-ontology from Gemma to Llama with swap-validated rotations (A-5).
  - Report what survives at each fidelity and evidence level.
  - Combines A-2, A-5, G-8.
- **B9. Does a rotation carry structure, not just facts?**
  - platos-key tests only single-fact recall (#5).
  - Question: after one rotation, do concept groundings still satisfy:
    - hierarchy orthogonality (G-4);
    - the FCA lattice order (G-6);
    - LHE child→parent maps (G-5);
    - manifold fidelity (G-8)?
  - Question: does a shared hub space (A-6) preserve them for all models at once?
  - Question: why does transfer peak at 22–38% of depth (platos-key#2) when cross-modal similarity peaks in late layers (where-alignment-emerges#9)?
- **B7. Latent search over an ontology.**
  - ProsQA is DAG reachability, effectively subsumption reasoning (coconut#5).
  - Question: does a latent reasoner's frontier state align with lattice or hierarchy groundings of the same concepts?
- **B8. Translation uncertainty vs world uncertainty.**
  - Approach: PPoT-resampled translations (W-7) combined with MSA ensembles (W-4).
  - Test: whether the combination fixes MSA's under-dispersion relative to humans (open-world-cognition#21, #22).

---

## 8. Roadmap for 2027

Each phase ends with reproduction targets from §6 passing in CI on cached fixtures. GPU-dependent targets run on a schedule. Each phase also ships one POC.

| Phase | When | Deliverables | Exit criteria |
|---|---|---|---|
| **P0 Foundations** | Jan | IR (pydantic) + store; evidence ledger; activation cache and hooks for Gemma-2-2B and Llama-3.1-8B; bench registry; CLI/MCP skeleton | round-trip a WordNet subtree with groundings; cache reproducible by hash |
| **P1 Geometry + validation core** | Feb–Apr | **P1.0 remote workflow first (§8.1)**; then G-1, G-2, G-4, G-5, G-6, G-10; V-1, V-2 (M operators), V-3, V-6; S-1; control suite | P1.0 exit criteria (§8.1); then targets for lrh-geometry#17, geometry-of-concepts-dissertation#38, hierarchical-concepts#17, lattice-representation#20, concepts-whisper#15 (subset of models); **POC: B1** |
| **P2 Manifolds + alignment + transfer** | Apr–Jun | G-7, G-8, G-9, G-11; A-1 to A-5 (A-6 experimental); manifold interventions; rebuilt factual-recall swap set | shape-happens#17 shape classes; aristotelian-view#25 calibration result; platos-key#2 transfer median on our model pairs; **POC: B6, then B9** |
| **P3 Discovery + causal harness** | May–Aug | D-1 to D-4, D-7; V-4, V-5; R-1; API-model adapter (OpenRouter) with its own provenance record, for D-4 labelling | llms-annotate-graphs#7, probe-prompting#17 (USA), crv#24 (Arithmetic); **POC: B2** |
| **P4 Mental and latent states** | Jul–Sep | IR-5 store; S-2, S-3; V-7 scorecard; S-4, S-5 (experimental) | brittle-minds#21, dynamic-tom#8, beliefs-in-heads#10; **POC: B5** |
| **P5 Executable + compositional** | Aug–Nov | W-1, W-2, W-4 to W-7; C-1, C-2, C-5; C-3/C-4 experimental | Model Olympics fit (open-world-cognition#14); lambeq-discocirc#19 coverage; compositional-framework#59; **POC: B4** |
| **P6 Integration** | Nov–Dec | the five pipelines in §4.4 end to end; reports; MCP tools; stabilize the experimental flags | one ontology carried through all layers, with evidence cards; **POC: B3 or B8**; 2028 plan |

**Order.** Validation comes before discovery on purpose: concepts that discovery proposes are worthless without the harness that tests them (§1.5).

### 8.1 P1.0: remote workflow (first step of P1)

Nothing in P1 can produce a real result until a real model has been run, and no real model runs locally (§5.1). P1.0 makes "compute on a pod, analyse on the laptop" routine before any geometry module is written. All of it is our design (*speculative*).

**Before the session, the owner must:**
- accept the Gemma and Llama licences on Hugging Face and create a read token;
- have a RunPod account with a network volume (so weights download once, not once per pod).

**Deliverables**

| # | Deliverable | Notes |
|---|---|---|
| 1 | Pod bootstrap script | Clone the repo, `uv sync --extra models`, read the Hugging Face token from the environment, point the Hugging Face cache at the network volume. No secrets in git. |
| 2 | Batched activation caching | Paying per GPU-hour makes this the first code change. Batch only prompts of equal token length, so nothing is padded; batch size stays out of the key; agreement with unbatched runs is checked against a measured tolerance. See "Batching and what the cache guarantees" below. |
| 3 | Cache pack and unpack | One archive per run (run file, shards, digest); unpack verifies the digest. One file per prompt is too slow to copy at 100K prompts. The transfer tool itself (rsync, object storage) is not prescribed. |
| 4 | Job format | An experiment file that a pod runs end to end with one command, producing a concept graph and a cache pack. The laptop merges the graph into its store; merging is idempotent and a conflicting id is an error. Each job records GPU type, wall time and library versions. |
| 5 | Real-model checks | A test marked `gated`, run only on a pod: the hook-point identities of `tests/ontokit/test_hooks.py` on Gemma-2-2B and Llama-3.1-8B at their pinned revisions. This closes the item P0 left unverified (§11). |

**Batching and what the cache guarantees** (decided 2026-12-01)

- **Bucket by token length; never pad.** Padding is where silent, large errors come from: attention masks, left versus right padding, and "last token" meaning a different index in each row. Without padding the hook code runs unchanged and token positions stay exact. Short prompts such as WordNet lemmas fall into few lengths, so buckets are large. Batches should be sized by a token budget, not a prompt count.
- **Batch size is not part of any key.** It is an execution detail, like the GPU model. Keying on it would recompute everything whenever it changed, and would still not give identical bytes, since results can also shift with which prompts share a batch, the card and the library version.
- **Agreement is checked against a tolerance, not a digest.** On a GPU the same prompt computed in a different batch is expected to differ in the last bits, because libraries choose kernels by shape; half precision makes this more visible. *Not yet measured for these models.* Each run therefore recomputes a small seeded sample of prompts unbatched and records the largest deviation in its run file. Each shard records how it was computed (batch size, GPU, library versions), because one run can reuse shards from earlier runs.

| Thing | What it guarantees |
|---|---|
| Run key | The same request. |
| Activations digest | The same stored bytes. It verifies a pod-to-laptop copy exactly. |
| Recomputing | Agreement within the tolerance recorded for the run, not identical bytes. |

The cache is therefore the record: activations are treated like a hashed dataset, computed once and reused, not re-derived. P0's "reproducible by hash" was shown on CPU with one prompt at a time and is not claimed for GPU recomputation.

**Precision.** Gemma-2-2B runs in float32 (about 10 GB, well within a 24 GB card), which keeps batch-dependent differences far smaller than half precision does. Llama-3.1-8B runs in bfloat16, since float32 needs about 32 GB.

**Exit criteria**
- On a pod, the hook identities hold for both default models at their pinned revisions.
- Batched and unbatched caching agree within a stated tolerance: in a CPU test on the tiny models, and on a pod for both default models, with the measured deviation recorded in the run file.
- A cache run computed on a pod, packed, copied and unpacked on the laptop is a hit there with the same activations digest, and the P0 slice (`ground_contrast`) runs from it on CPU with no model loaded.
- A job killed part-way resumes without recomputing finished prompts.
- One WordNet contrast is grounded on Gemma-2-2B, giving the first evidence record measured on a real model. It is a single L1 result under the P0 slice's known limits (bare lemmas, split by lemma), not yet a reproduction target.

**Optional work.** W-8 (distilling posteriors into an LLM), D-6 (global weights), G-12 (dual coordinates) and dual steering are scheduled only if time allows.

---

## 9. Risks, gaps and non-goals

**Risks**
- **Compute.** The full replications are expensive (§5 T3), and every GPU-hour is rented (§5.1). *Mitigation:* reproduce on the default models and subsets, mark which targets are partial, and record GPU type and wall time per job.
- **API models are not pinned** (§5.1). *Mitigation:* a separate provenance record for them, and no grounding evidence from them.
- **Scope of the evidence.**
  - Many results are single-token, English and ≤ 9B (lrh-geometry#36; concepts-whisper#11; beliefs-in-heads#18).
  - Hierarchies are single-parent only (hierarchical-concepts#30).
  - Linear structure fails for cyclic concepts (lattice-representation#43).
  - *Mitigation:* the toolkit must record these limits on each result rather than generalize silently.
- **Synthetic or LLM-judged ground truth** (lattice-representation#15; prob-programs-inductive#13; llms-annotate-graphs#24). *Mitigation:* human gold subsets (principle 9).
- **Transfer evidence is narrow and unreviewed.**
  - A-5 and A-6 rest on one blog post with no code or data.
  - It covers single-fact recall in base models only; post-trained models, multi-hop reasoning and other modalities are untested (platos-key#5).
  - It does not engage the calibration critiques (aristotelian-view; platos-cave).
  - *Mitigation:* reproduce it on our own model pairs before anything depends on it. Replace the citation with the paper when one appears.
- **Parser-bound compositional pipeline.** Nearly all lambeq failures come from the parser (lambeq-discocirc#20), and the theory covers only a restricted fragment (distilling-text-circuits#7, #50).
- **Methods that disagree.**
  - Three different "safe steering" prescriptions.
  - Residual stream vs heads as the locus.
  - Neurons vs transcoders as the basis.
  - The toolkit's job is to make these comparable, not to pick a winner early (§3.5, principle 7).
- **Dual use.** BDI steering raises privacy and manipulation concerns (tom-agents-bdi#26). Steering operators should ship with logging and documented intended uses.

**Corpus gaps to fill before P0** (add to `README.md` and the manifest after verifying links; none are cited here):
- **Repair `language-for-communication`.** The processed copy is only Nature's paywall preview (abstract, references, comments; outline sections 2, 9, 26). Its claims currently come only from the MIT News summary. Fetch the PubMed Central copy, as TOOLKIT.md suggests.
- **Classical ontology engineering:** OWL 2 / description logics, SKOS, ontology alignment and matching. One candidate has been checked: "A Direct Mapping of Relational Data to RDF", Arenas, Bertails, Prud'hommeaux, Sequeda (eds.), W3C Recommendation, 27 September 2012, https://www.w3.org/TR/rdb-direct-mapping/ (link verified 2026-12-01). IR-8 follows it, so it should be the first of these added.
- **LLM-based ontology learning and knowledge-graph construction from text.**
- **Steering and editing benchmarks named only in citations:** MIB, SAEBench, AxBench, CounterFact, ZsRE (locate-steer-improve#89, #90).
- **ToM benchmarks cited but not read:** ToMi, Hi-ToM, OpenToM (brittle-minds#4; dynamic-tom#3).

**Non-goals for 2027**
- Training frontier-scale dictionaries (30M-feature CLTs).
- Analysing internals of closed models.
- Building a description-logic reasoner (export to existing OWL tooling instead).
- Running on quantum hardware (classical tensor contraction is what the corpus actually evaluated, compositional-framework#39).

---

## 10. Open decisions

These need an owner's call before P0. A recommendation is given for each.

1. **Repo layout.** Recommendation: a second package `ontokit` in this repo (uv workspace) that shares the corpus and MCP conventions. Split it out once the IR stabilizes.
2. **Default models.** Recommendation: Gemma-2-2B (T1, public dictionaries) and Llama-3.1-8B (T2, most replications). Add Qwen3 later for the cross-family checks the corpus calls for.
3. **Primary PPL.** Recommendation: a backend-neutral IR with Pyro first (LLMs write Python more reliably, prob-programs-inductive#5) and WebPPL second (the MSA artifacts).
4. **How far to go with the compositional layer.** Recommendation: a lambeq adapter plus the C-5 harness only, until B3 shows that circuit wires can be grounded in LLM internals.
5. **Store.** Recommendation: DuckDB/Parquet for records plus safetensors for vectors. This is local-first and fits the git-ignored `data/` convention.

---

## 11. P0 implementation notes (2026-12-01)

**§10 decisions as taken**
1. Repo layout: `ontokit` is a second package at `src/ontokit/` in the *same* `pyproject.toml`, not a uv workspace member (a member needs its own project directory). Heavy dependencies are extras.
2. Default models: Gemma-2-2B and Llama-3.1-8B, pinned by commit in `src/ontokit/models/registry.yaml`.
3. Primary PPL and 4. the compositional layer: not started.
5. Store: DuckDB/Parquet records plus safetensors vectors under `data/ontokit/`.

**Where the implementation departs from this plan** (all *speculative*: our design, not a paper's)

- **§4.6 evidence levels are a per-rung profile, not one level.** The plan's own §1.2 shows decodable, structured and causal dissociating, so "highest level reached" would hide the main finding. Each subject has a status per rung: supported, refuted, inconclusive, mixed or untested.
- **Evidence is assessed by a versioned rule, not declared.** Records store the value, n, confidence interval and null baselines (as sampled distributions where applicable); the rule compares against the null's tail quantile (§1.5; aristotelian-view#16–#20). The schema's per-level requirements only make a record assessable.
- **§4.3 `Concept.evidence` and `TransferMap.evidence` are gone.** Evidence points at its subjects, one way, so the ledger is append-only and adding evidence does not change a concept's hash.
- **§4.3 `Concept.groundings` is gone.** Groundings are top-level records with typed columns, because principle 4 (sweep every locus) produces hundreds per concept.
- **Concept ids are opaque**, and names such as `animal.n.01` are aliases, to match principle 1.
- **`Locus.basis` is split** into `site` (where in the network) and `basis` (which coordinates). `Grounding.geometry` is named `inner_product`.
- **New records:** `Dataset` (content hash, licence, synthetic and LLM-generated flags, for principle 9) and `Scope` on evidence (the limits §9 says to record).
- **"Cache reproducible by hash" is narrower than it sounds.** P0 shows it on CPU with one prompt at a time. On a GPU, recomputation is expected to agree within a tolerance, not bit for bit, so §8.1 defines what the key, the digest and a recompute each guarantee.
- **Exit criterion strengthened:** the round trip carries a real measurement (a difference-of-means probe with a shuffled-label null) rather than a dummy grounding. On random tiny models its value means nothing; it tests the path.

**Found while seeding §6:** the Plato's Cave numbers are in platos-cave#7 (fixed above; §6 said #3). All other §6 numbers were re-checked against their sections and match. lrh-geometry#17's 27 concepts are 22 from BATS 3.0 plus 4 language pairs and one frequency pair.

**Recommended changes to later phases**

- (Scheduled as P1.0, §8.1.) P1 should start by loading Gemma-2-2B and running the hook-point identity tests on it. Gemma-2 normalizes sublayer outputs before the residual add, so `attn_out` and `mlp_out` are not residual contributions there, which matters for G-5 and for any per-component attribution.
- (Scheduled as P1.0, §8.1.) P1 needs batching in the activation cache before G-2's 100K random pairs are practical.
- The required baseline names per level (`random_matched`, `influence_topk`, `self_swap`, …) are a P0 convention. P1's control suite should own them, and bump the evidence rule version when it does.
- `TransferMap`, `Assertion` and `ManifoldChart` are marked provisional. Each should be revisited in the phase that first produces one (P2, P4, P2), before data accumulates.
- Tolerances in `bench/targets.yaml` are provisional. Set them from observed seed-to-seed variation in P1.

---

## 12. Database seed: implementation notes (2026-12-01)

Everything in this section is our design (*speculative*). No paper in the corpus covers relational schemas; the one outside source is the W3C Direct Mapping (§9).

**Why it exists.** The goal behind it is an ontology built from an organisation's own stores: databases, wikis, tickets, chat. Databases come first because a catalog is the only one of those sources that states its structure outright. This is a different line of work from the rest of the plan, which studies concepts inside models. It shares the IR and the evidence ledger, and nothing else yet.

**What was built** (`src/ontokit/ir/io/sql/`, documented in `ONTOKIT.md`)
- A snapshot format for a catalog, and readers for DuckDB, Postgres and Snowflake. The reader is one standard-library file that also runs without this project, so the person with database access needs only that file and a driver.
- An importer with fixed rules: table to entity, column to attribute, foreign key to `references`, pure join table to a many-to-many relation, Postgres `INHERITS` to `is_a`.
- CLI commands `ontokit sql snapshot` and `ontokit sql import`. `show_concept` (CLI and MCP) lists attribute and reference relations.

**IR changes (schema 0.2.0)**
- Relation kinds `has_attribute` and `references`, with `predicate`, `cardinality` and `optional`. A `references` relation may link a concept to itself.
- Concept type `untyped`, for a concept whose source suggests no geometry. Without it a free-text column would have to be given a type nobody believes.

**Where it departs from what was proposed**
- **A shared primary key is not imported as `is_a`.** It stores subtypes and extension tables alike, and the catalog cannot tell them apart. The pairs are reported as candidates, with an option to promote them. Only Postgres `INHERITS` is a declared subtype.
- **Declared and enforced are recorded separately.** Snowflake does not enforce primary, unique or foreign keys on standard tables (its documentation says so), so a Snowflake graph is a set of claims about the data, not guarantees. Each relation carries an L0 evidence record with metric `enforced`.
- **Evidence records are used, at L0.** L1 to L6 describe model internals and do not apply. L0 is always "supported" under rule `p0.1`, so the status says nothing here; the `enforced` value is what to read.
- **The graph is replaced on each import**, not merged, because a catalog changes and a record's content must match the snapshot it came from. Ids derive from names, so they survive.

**What has and has not been run**
- DuckDB: in the tests.
- Postgres: against a local PostgreSQL 14, including a role that owns nothing. `pg_catalog` is read instead of `information_schema`, which hides other owners' constraints. The `NOT ENFORCED` path of newer servers has not been run.
- Snowflake: against canned rows only, never a live account. Snowflake documents no tabular source for the columns of foreign and unique keys. The extractor uses the undocumented `SHOW IMPORTED KEYS` and `SHOW UNIQUE KEYS`, and falls back to table-level foreign keys from the documented views if they are unavailable. The first live run should be checked by hand.

**Combining catalogs (added the same day)**
- Several snapshots of the same data import as one graph. The motivating case is an operational Postgres database, which enforces its keys, and a Snowflake copy, which does not.
- A matched table is one concept with an alias per catalog. This needed no IR change: names were already aliases, not identity (§2 principle 1).
- Matching is by schema and table name ignoring case, after prefixes and schema equivalences the user states. The report suggests settings for unmatched tables and applies none.
- A relation gets one evidence record per catalog that declares it. This is the first place two sources speak about one claim, and so the first data for the domain evidence ladder below: "declared", "enforced at the source" and "declared by more than one catalog" are now distinguishable, though still all recorded at L0.
- A key enforced at the source is not a tested fact about the copy, which can lag or be filtered. Slice 2 is where that gets tested.

**Context for LLM sessions (added the same day)**
- The purpose of the seed is to improve what a model knows in a session about the organisation's data. `ontokit context` renders a graph as a data map cut to a token budget, and serves four lookups over MCP (`data_map`, `find`, `describe`, `join_path`) from a server separate from the research one.
- The map and the tools use one catalog's names (the one the session queries) and label every join with who enforces it.
- This needed schema 0.3.0. The first slice kept a foreign key's own columns and dropped the columns it points at, and kept no data types, so a join could not be written from the graph. A `references` relation now records its join in each catalog (`joins`), a `has_attribute` relation its column and data type in each (`columns`), and a polytope type its category names.
- A relation counts as gained by a catalog only if that catalog's tables have the key's columns. Before this it was counted whenever both tables existed, which overstated the gain.
- Guidance to the model is in the tool descriptions. The MCP documentation says tools are model-controlled; it does not say that a server's `instructions` reach the model.
- **Not measured.** Whether this improves a model's answers is untested. The corpus supports it by analogy only (word-to-world-models#48; open-world-cognition#4). A test set of real questions, answered with and without the context, is the next step and needs two things from the owner: the questions, and a decision on sending table names to an API to run it.
- It teaches structure, not meaning. Definitions come only from catalog comments. Slice 3 and the document sources are where terminology comes from.

**Next slices**
- **Slice 2, profiling (opt-in, aggregates only).** Infer undeclared foreign keys from inclusion of values; find subtypes from discriminator columns and from null patterns in wide tables; find shared-column parents with formal concept analysis (lattice-representation#5). Evaluation needs no hand labels: hide the declared foreign keys, infer them back, and score against random column pairs of the same type. This is where Snowflake's unenforced keys can be tested against the data.
- **Slice 3, labels (opt-in).** An LLM expands cryptic names into labels, flagged `llm_generated`. It sends schema names to an API, so it must stay opt-in.
- **Open question for slice 2.** A second evidence ladder is needed for domain claims (declared, holds in the data, agrees across sources, confirmed by a person). It should be designed when the second source exists, not before.
- **Deferred within slice 1.** Declared enum values and check constraints as concepts; merging same-named columns across tables; view definitions as lineage; diffing two snapshots.
