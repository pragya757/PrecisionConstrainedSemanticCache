# Precision-Constrained Semantic Caching for LLM Serving

A semantic caching pipeline for LLM APIs that prioritizes **response correctness over hit rate**. Most caching systems chase high hit rates and end up returning the wrong answer 14–18% of the time. This pipeline takes the opposite stance: it would rather call the LLM again than risk serving an incorrect cached response.

Companion code for the paper *"Precision-Constrained Semantic Caching for LLM Serving"* (SRM Institute of Science and Technology × Samsung R&D Institute India–Bangalore).

## How it works

Every incoming query runs through four stages before anything is served from cache. The key design rule: **validators can only reject a candidate, never approve one.** If any check fails, or if confidence lands below threshold, the pipeline always falls back to a fresh LLM call rather than risk a wrong answer.

```mermaid
flowchart TD
    Q["Incoming Query"] --> S1

    subgraph S1["Stage 1 · Entity & Aspect Extraction"]
        direction LR
        A1["spaCy NER<br/>(en_core_web_trf)"]
        A2["Dependency-parse<br/>negation arcs"]
        A3["Temporal reference<br/>tagging"]
    end

    S1 --> S2

    subgraph S2["Stage 2 · Dense Retrieval"]
        direction LR
        B1["all-mpnet-base-v2<br/>768-d embeddings"]
        B2["FAISS IVF index<br/>top-k = 5"]
        B3["Keep candidates<br/>sim ≥ θmin (0.80)"]
        B1 --> B2 --> B3
    end

    S2 --> S3

    subgraph S3["Stage 3 · Heuristic Validators (sequential, early-exit)"]
        direction TB
        C1["Negation check<br/>polarity must match"]
        C2["Entity check<br/>Jaccard overlap ≥ η (0.70)"]
        C3["Temporal check<br/>within TTL window"]
        C4["Hierarchy check<br/>no hypernym/hyponym mismatch"]
        C1 -->|pass| C2 -->|pass| C3 -->|pass| C4
    end

    S3 -->|any check fails| REJECT["Reject candidate"]
    S3 -->|all pass| S4

    subgraph S4["Stage 4 · Cache Decision"]
        D1{"Confidence ≥ θaccept (0.85)?"}
    end

    D1 -->|Yes| CACHE["✅ Serve Cached Response"]
    D1 -->|No| LLM["🔁 Call Fresh LLM"]
    REJECT --> LLM

    style CACHE fill:#1f7a3f,color:#fff
    style LLM fill:#7a3f1f,color:#fff
    style REJECT fill:#5c2626,color:#fff
```

**Stage-by-stage:**

1. **Entity & Aspect Extraction** — Pulls named entities, negation markers, and temporal references out of the query using spaCy NER and dependency-parse negation arcs (this catches modal negation like "unable to" and privative forms like "without," which keyword matching misses).
2. **Dense Retrieval** — Embeds the query with `all-mpnet-base-v2` and retrieves the top-5 most similar past queries via FAISS, keeping only candidates above a 0.80 similarity floor.
3. **Validation** — Each surviving candidate is checked against four validators in sequence: negation polarity, entity overlap (Jaccard ≥ 0.70), temporal freshness (TTL by content type), and concept-hierarchy compatibility. A single failure at any point removes the candidate.
4. **Cache Decision** — The highest-scoring candidate that survives all validators is served **only if** its confidence clears 0.85. Otherwise, the query goes to the LLM like normal.

## Folder structure

```
query-similarity-system/
├── core/
│   ├── pipeline.py           # 4-stage orchestrator
│   ├── entity_extractor.py   # NER, canonicalization
│   ├── entity_blocker.py     # Blocking rules (person, time, negation)
│   ├── detectors.py          # Aspect / Temporal / Route / Negation / PartialName / PAIntent
│   ├── semantic_scorer.py    # Embedding-based similarity
│   └── decision_engine.py    # Final accept/reject logic
├── models/
│   ├── ner_model.py          # NER with case-insensitive fallback
│   ├── embedding_model.py    # Sentence embeddings
│   └── cross_encoder_model.py # Optional re-ranking
├── utils/
│   └── helpers.py            # Text processing, caching utilities
├── tests/
│   ├── evaluate_50_pairs.py  # Accuracy evaluation
│   ├── quick_test.py         # Quick validation tests
│   └── test_pairs.json       # Test dataset
├── templates/
│   └── index.html            # Web UI
├── config.py                 # Thresholds and feature flags
├── app.py                    # Flask app
└── requirements.txt
```

## Outcomes

- **89.8% cache precision** at a **38.1% hit rate** across 3,000 benchmark pairs (STS-B, MRPC, QQP) — a statistically significant +4.1 pp improvement over GPTCache
- **82.4% acceptable response reuse**, measured directly with an LLM-as-judge study on 250 query pairs, rather than relying on paraphrase labels alone
- **200 ms average end-to-end latency** on an RTX 4060
- **89.8% vs. 78.3%** — the full validator stack lifts cache precision by 11.5 points over embedding similarity alone; negation detection is the single largest contributor (+9.0 pp)

Full ablations, per-dataset breakdowns, and limitations are documented in the paper.

## Installation

```bash
git clone <repository-url>
cd query-similarity-system

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# First run only
python -c "from models.ner_model import NERModel; NERModel()._lazy_load()"
python -c "from models.embedding_model import EmbeddingModel; EmbeddingModel()._lazy_load()"
```

## Usage

```bash
python app.py
# → http://localhost:5000
```

```python
from core.pipeline import SimilarityPipeline

pipeline = SimilarityPipeline()

pipeline.compare("What is AI?", "Define artificial intelligence")
# → SIMILAR

pipeline.compare("Turn on the lights", "Don't turn on the lights")
# → NOT_SIMILAR

pipeline.compare("Call Ramesh", "Call Ramesh Singh")
# → CLARIFY
```

## License

MIT
