# nlp-research

A survey of current (late 2026) NLP research on how ideas, intent and reasoning are represented and quantified, both inside language models and in formal systems built around them.

## Quick start

The reading list below is also in [`resources/manifest.csv`](resources/manifest.csv). To download every resource and turn it into LLM-ready Markdown and JSON in `data/processed/`:

```bash
brew install uv pandoc   # once
make setup               # install the Python environment and check prerequisites
make all                 # fetch, then extract and index
make search Q="causal inner product"
```

Agents can search the corpus through the `research` MCP server in `.mcp.json`, or start from `data/processed/INDEX.md`.

Run `make` to list the other tasks. See [TOOLKIT.md](TOOLKIT.md) for details.

## 1. Concepts as geometry (the Linear Representation Hypothesis)

- **The Linear Representation Hypothesis and the Geometry of Large Language Models** — Park, Choe, Veitch (ICML 2024). Formalizes "concepts are directions"; introduces the causal inner product.
  https://arxiv.org/abs/2311.03658
- **The Geometry of Concepts in Large Language Models** — University of Chicago dissertation (June 2026). Mathematical foundation for the LRH; causal inner product; representation space as a Bregman (dually flat) geometry induced by KL divergence; "dual steering".
  https://knowledge.uchicago.edu/records/6fw2k-5cp75
- **The Lattice Representation Hypothesis of Large Language Models** — Bo Xiong (ICLR 2026). Unifies the LRH with Formal Concept Analysis: linear attribute directions with thresholds induce a concept lattice via half-space intersections.
  https://arxiv.org/abs/2603.01227
- **Linear Representations of Hierarchical Concepts in Language Models** — Sakata, Heinzerling, Ito, Yokoi, Inui (2026). Hierarchies (Japan ⊂ Eastern Asia ⊂ Asia) encoded as interpretable linear maps.
  https://arxiv.org/abs/2604.07886
- **Concepts Whisper While Syntax Shouts: Spectral Anti-Concentration and the Dual Geometry of Transformer Representations** (May 2026). A critical check on causal-alignment measures across 17 models.
  https://arxiv.org/abs/2605.01609

## 2. Beyond directions: feature manifolds

- **When Models Manipulate Manifolds: The Geometry of a Counting Task** — Gurnee, Ameisen, Kauvar, Tarng, Pearce, Olah, Batson (Anthropic, 2026). Character counts live on curved low-dimensional manifolds; attention heads "twist" them to compute.
  https://arxiv.org/abs/2601.04480 · https://transformer-circuits.pub/2025/linebreaks/index.html
- **The Origins of Representation Manifolds in Large Language Models** (2025). Features formalized as metric spaces.
  https://arxiv.org/abs/2505.18235
- **Shape Happens: Automatic Feature Manifold Discovery in LLMs via Supervised Multi-Dimensional Scaling** (2025).
  https://arxiv.org/abs/2510.01025

## 3. Reasoning as traceable circuits (mechanistic interpretability)

- **Circuit Tracing: Revealing Computational Graphs in Language Models** — Anthropic (2025). Attribution graphs over sparse features.
  https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- **Circuit-based Reasoning Verification (CRV)** (2025–2026). Attribution-graph structure detects reasoning errors; targeted feature interventions correct them.
  https://arxiv.org/abs/2510.09312
- **Automated Circuit Interpretation via Probe Prompting** — Birardi, Paulo (2026).
  https://arxiv.org/abs/2511.07002
- **ADAG: Automatically Describing Attribution Graphs** — Arora, Wu, Steinhardt, Schwettmann (2026).
  https://arxiv.org/abs/2604.07615
- **LLMs Can Annotate Attribution Graphs** (2026).
  https://arxiv.org/abs/2608.02632
- **Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic Interpretability in LLMs** (Findings of ACL 2026).
  https://aclanthology.org/2026.findings-acl.502.pdf

## 4. Intent, belief and theory of mind

- **Brittle Minds, Fixable Activations: Understanding Belief Representations in Language Models** — Bortoletto, Ruhdorfer, Shi, Bulling (Findings of EMNLP 2025). Belief probes; activation edits correct ToM errors.
  https://arxiv.org/abs/2406.17513
- **LLM Beliefs Are in Their Heads** — Corona Mendozza, Søgaard (ACL 2026).
  https://aclanthology.org/2026.acl-long.1905.pdf
- **Dynamic Theory of Mind as a Temporal Memory Problem: Evidence from Large Language Models** (March 2026). Models track current beliefs but struggle to retrieve prior ones.
  https://arxiv.org/abs/2603.14646
- **Enhancing Conversational Agents with Theory of Mind: Aligning Beliefs, Desires, and Intentions** — Jafari et al. (2025).
  https://arxiv.org/abs/2502.14171

## 5. Reasoning beyond words (latent reasoning)

- **Training Large Language Models to Reason in a Continuous Latent Space (Coconut)** — Hao et al., Meta FAIR (2024–2025). Continuous thoughts encode multiple next steps, enabling breadth-first search.
  https://arxiv.org/abs/2412.06769
- **Reasoning Beyond Language: A Comprehensive Survey on Latent Chain-of-Thought Reasoning** — Chen et al. (2025). Paper list: https://github.com/EIT-NLP/Awesome-Latent-CoT
  https://arxiv.org/abs/2505.16782
- **Latent Thoughts Tuning: Bridging Context and Reasoning with Fused Information in Latent Tokens** (ICML 2026).
  https://arxiv.org/abs/2602.10229

## 6. Language into a formal "language of thought"

- **From Word Models to World Models: Translating from Natural Language to the Probabilistic Language of Thought** — Wong, Grand, Lew, Goodman, Mansinghka, Andreas, Tenenbaum (2023). "Rational meaning construction": LLMs translate language into probabilistic programs.
  https://arxiv.org/abs/2306.12672
- **Modeling Open-World Cognition as On-Demand Synthesis of Probabilistic Models** — Wong, Collins, et al. (2025). Model Synthesis Architecture; fits human judgments better than LM-only baselines.
  https://arxiv.org/abs/2507.12547
- **Using Probabilistic Programs to Train Inductive Reasoning in Large Language Models** — Zhang, Jagadish, et al. (Princeton, May 2026).
  https://arxiv.org/abs/2606.09856
- **Probabilistic Programs of Thought** — Garg et al. (UCLA StarAI, 2026).
  https://starai.cs.ucla.edu/papers/GargPPoT26.pdf

## 7. Designed compositional math (category theory)

- **The Mathematics of Text Structure** — Coecke (2019). Introduces DisCoCirc; Text meaning as circuits.
  https://arxiv.org/abs/1904.03478
- **Distilling Text into Circuits** — Wang-Mascianica, Liu, Coecke (2023).
  https://arxiv.org/abs/2301.10595
- **Towards a Comparative Framework for Compositional AI Models** — Tiffany Duneau (2025).
  https://arxiv.org/abs/2507.02940
- **Evaluating DisCoCirc in Translation Tasks & its Limitations (Bengali–English)** — Moon (2025).
  https://arxiv.org/abs/2511.08601
- **Efficient Generation of Parameterised Quantum Circuits (lambeq DisCoCirc module)** (2025).
  https://arxiv.org/abs/2505.13208
- **Category-Theoretic Quantitative Compositional Distributional Models of Natural Language Semantics** — Grefenstette (thesis, 2013). Background.
  https://arxiv.org/abs/1311.1539

## 8. Do models converge on a shared representation?

- **The Platonic Representation Hypothesis** — Huh, Cheung, Wang, Isola (ICML 2024).
  https://arxiv.org/abs/2405.07987
- **Revisiting the Platonic Representation Hypothesis: An Aristotelian View** — Gröger, Wen, Brbić (ICML 2026). After calibration, convergence is mostly in local neighborhoods, not global geometry.
  https://arxiv.org/abs/2602.14486
- **Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale** — Koepke, Zverev, Ginosar, Efros (2026).
  https://arxiv.org/abs/2604.18572
- **Where Does Alignment Emerge and What Does It Mean? A Closer Look at the Platonic Representation Hypothesis** (NeurIPS 2026).
  https://neurips.cc/virtual/2026/157279
- **Plato's Key** — Cheng, Liu, Yau, Ré (Hazy Research blog, Nov 2026). Functional test of convergence: a closed-form rotation plus global scale lets one LLM use another's factual-recall "keys" (median 73% of self-swap accuracy across 20 pairs). Layers chosen by mutual-kNN similarity transfer poorly. Blog post only; no paper or code yet.
  https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

## 9. Language and thought (neuroscience context)

- **Language is primarily a tool for communication rather than thought** — Fedorenko, Piantadosi, Gibson (*Nature*, 2024).
  https://www.nature.com/articles/s41586-024-07522-w
  MIT summary: https://news.mit.edu/2024/what-is-language-for-0703

## Suggested starting points

1. Park, Choe & Veitch — the math of concept geometry.
2. Anthropic, "When Models Manipulate Manifolds" — a fully worked example.
3. Wong et al., "From Word Models to World Models" — the cognitive-science approach.
