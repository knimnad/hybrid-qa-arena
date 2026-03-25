"""
LLM and Embedding Factory Functions — Mini Project 01
Adapted from Week 03 bootcamp patterns.
Centralized factory functions to avoid code duplication across notebooks.
"""

import os
from typing import Dict, Any


# ============================================================================
# LangChain LLM Factory
# ============================================================================

def get_llm(config: Dict[str, Any]):
    """
    Return a LangChain-compatible chat model based on config.
    Supports: groq, openai, gemini, openrouter, ollama.
    """
    provider = config["llm_provider"]

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config["llm_model"],
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            timeout=config.get("request_timeout", 30),
        )

    elif provider == "openrouter":
        openrouter_provider = config.get("openrouter_provider", "openai")
        openrouter_model = config.get("openrouter_model", "gpt-4o-mini")
        model_name = f"{openrouter_provider}/{openrouter_model}"

        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            model=model_name,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            timeout=config.get("request_timeout", 30),
        )

    elif provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=config["llm_model"],
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            timeout=config.get("request_timeout", 30),
        )

    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=config["llm_model"],
            temperature=config["temperature"],
            max_output_tokens=config["max_tokens"],
        )

    elif provider == "ollama":
        from langchain_community.llms import Ollama
        return Ollama(
            model=config["llm_model"],
            temperature=config["temperature"],
        )

    else:
        raise ValueError(f"Unknown llm_provider: {provider}")


# ============================================================================
# LangChain Embeddings Factory
# ============================================================================

def get_text_embeddings(config: Dict[str, Any]):
    """
    Return LangChain embeddings based on config.
    Supports: sbert, openai, cohere.
    """
    provider = config["text_emb_provider"]
    model_name = config["text_emb_model"]

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model_name)

    elif provider == "cohere":
        from langchain_cohere import CohereEmbeddings
        return CohereEmbeddings(model=model_name)

    elif provider == "sbert":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        model_kwargs = {"device": "cpu"}

        encode_kwargs = {}
        if config.get("normalize_embeddings", True):
            encode_kwargs["normalize_embeddings"] = True

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )

    else:
        raise ValueError(f"Unknown text_emb_provider: {provider}")


# ============================================================================
# Cross-Encoder Reranker Factory
# ============================================================================

def get_reranker(config: Dict[str, Any]):
    """
    Return a sentence-transformers CrossEncoder for reranking.
    """
    from sentence_transformers import CrossEncoder
    model_name = config.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    return CrossEncoder(model_name)


# ============================================================================
# Utility Functions
# ============================================================================

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    import yaml
    from pathlib import Path

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Ensure config.yaml exists at the specified path."
        )

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    return config


def validate_api_keys(config: Dict[str, Any], verbose: bool = True) -> Dict[str, bool]:
    """Check which API keys are available in the environment."""
    import warnings

    api_keys = {
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY"),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "OPENROUTER_API_KEY": os.getenv("OPENROUTER_API_KEY"),
        "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY"),
        "WEAVIATE_API_KEY": os.getenv("WEAVIATE_API_KEY"),
    }

    availability = {}
    for key, value in api_keys.items():
        availability[key] = value is not None
        if verbose and not value:
            warnings.warn(f"{key} not found in environment")

    return availability


def print_config_summary(config: Dict[str, Any]) -> None:
    """Print a formatted summary of the configuration."""
    print("Config loaded:")
    print(f"  LLM: {config['llm_provider']} / {config['llm_model']}")
    print(f"  Embeddings: {config['text_emb_provider']} / {config['text_emb_model']}")
    print(f"  Reranker: {config.get('reranker_model', 'N/A')}")
    print(f"  Temperature: {config['temperature']}")
    print(f"  Weaviate collection: {config.get('weaviate_collection', 'N/A')}")
