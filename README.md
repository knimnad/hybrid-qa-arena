# Hybrid QA Arena

A comprehensive mini-project for building, fine-tuning, and evaluating hybrid search systems combining dense (SBERT) and sparse (BM25) retrieval with Reciprocal Rank Fusion (RRF) using Weaviate. This repository demonstrates the full pipeline from data preparation to model evaluation, including advanced retrieval techniques and adapter-based fine-tuning.

## Project Overview

This project explores modern information retrieval (IR) techniques for question answering (QA) systems. It integrates dense vector search (SBERT embeddings), sparse search (BM25), and hybrid fusion (RRF) within the Weaviate vector database. The workflow covers data preparation, model fine-tuning, hybrid search implementation, and systematic evaluation.

### Key Features
- **Dense Vector Search**: Uses SBERT embeddings for semantic search.
- **BM25 Sparse Search**: Utilizes Weaviate's built-in BM25 for keyword-based retrieval.
- **Hybrid Search with RRF**: Combines dense and sparse results using Reciprocal Rank Fusion for improved accuracy.
- **Adapter-based Fine-tuning**: Efficiently fine-tune models using adapters.
- **Evaluation Arena**: Systematic evaluation and comparison of different retrieval strategies.

## Repository Structure

```
hybrid_qa_arena/
├── requirements.txt           # Python dependencies
├── data/                      # Datasets and evaluation results
│   ├── evaluation_results.jsonl
│   ├── evaluation_summary.json
│   ├── golden_test_set.jsonl
│   ├── intern_results.jsonl
│   ├── librarian_results.jsonl
│   ├── qa_progress.jsonl
│   └── train.jsonl
├── notebooks/                 # Jupyter notebooks for each stage
│   ├── 01_data_factory.ipynb         # Data preparation
│   ├── 02_finetuning_intern.ipynb    # Adapter fine-tuning
│   ├── 03_rag_librarian.ipynb        # Retrieval-Augmented Generation
│   ├── 04_evaluation_arena.ipynb     # Evaluation and analysis
│   └── outputs/               # Model checkpoints and adapter files
│       └── uber_intern_adapter/
│           ├── adapter_config.json
│           ├── adapter_model.safetensors
│           ├── ...
│           └── checkpoint-*/
├── src/                      # Source code
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── config.yaml       # Project configuration
│   └── services/
│       ├── __init__.py
│       └── llm_services.py   # LLM and retrieval services
```

## Technical Details

### Data Preparation
- All datasets are stored in the `data/` directory in JSONL format.
- `01_data_factory.ipynb` handles data cleaning, splitting, and formatting for training and evaluation.

### Model Fine-tuning
- Adapter-based fine-tuning is performed in `02_finetuning_intern.ipynb`.
- Checkpoints and adapter files are saved in `notebooks/outputs/uber_intern_adapter/`.

### Hybrid Search Implementation
- Dense search uses SBERT embeddings.
- Sparse search uses BM25 on the `content` property.
- Hybrid search is implemented with RRF (Reciprocal Rank Fusion) using Weaviate’s `HybridFusion.RANKED`.
- Example hybrid search function:

```python
def hybrid_search(query: str, top_k: int = None, alpha: float = None):
    """
    Weaviate hybrid search: Dense (SBERT) + BM25 with RRF fusion.
    Args:
        query: Search query
        top_k: Number of results (default from config)
        alpha: Balance between BM25 (0) and vector (1). Default 0.5.
    Returns:
        List of dicts with doc, score, doc_id
    """
    if top_k is None:
        top_k = config["similarity_top_k"]
    if alpha is None:
        alpha = config["alpha"]
    query_vector = embeddings.embed_query(query)
    response = collection.query.hybrid(
        query=query,
        vector=query_vector,
        alpha=alpha,
        fusion_type=HybridFusion.RANKED,  # Reciprocal Rank Fusion
        limit=top_k,
        return_metadata=MetadataQuery(score=True, explain_score=True),
    )
    return response
```

### Evaluation Arena
- `04_evaluation_arena.ipynb` provides scripts for evaluating and comparing retrieval strategies.
- Results are stored in `data/evaluation_results.jsonl` and summarized in `data/evaluation_summary.json`.

## Setup & Usage

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run notebooks in order** for data preparation, fine-tuning, retrieval, and evaluation.
3. **Configure settings** in `src/config/config.yaml` as needed.
4. **Hybrid search** can be used via the provided function in `src/services/llm_services.py`.

## Credits
- Built with [Weaviate](https://weaviate.io/), [SBERT](https://www.sbert.net/), and [AdapterHub](https://adapterhub.ml/).

## License
MIT License
