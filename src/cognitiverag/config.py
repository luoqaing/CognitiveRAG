"""Configuration settings for CognitiveRAG."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMMode(str, Enum):
    LOCAL = "local"
    OPENAI = "openai"


class QdrantMode(str, Enum):
    MEMORY = "memory"
    LOCAL = "local"
    REMOTE = "remote"


class GraphMode(str, Enum):
    EMBEDDED = "embedded"
    NEO4J = "neo4j"


class CognitiveRAGConfig(BaseSettings):
    """Unified settings supporting zero-infra local mode and production Qdrant + Neo4j + OpenAI."""

    model_config = SettingsConfigDict(
        env_prefix="COGRAG_",
        env_file=".env",
        extra="ignore",
    )

    llm_mode: LLMMode = LLMMode.LOCAL
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_chat_model: str = Field(default="gpt-4o-mini", alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")

    # Vector store (Qdrant)
    qdrant_mode: QdrantMode = QdrantMode.MEMORY
    qdrant_path: str = "./data/qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    embedding_dim: int = Field(default=384, ge=64)

    # Knowledge Graph (Neo4j or embedded NetworkX mirror)
    graph_mode: GraphMode = GraphMode.EMBEDDED
    graph_path: Optional[str] = None
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="password", alias="NEO4J_PASSWORD")

    # Chunking & retrieval hyperparameters
    chunk_max_chars: int = Field(default=680, ge=200)
    chunk_min_chars: int = Field(default=120, ge=40)
    semantic_similarity_threshold: float = Field(default=0.18, ge=0.0, le=1.0)
    working_memory_capacity: int = Field(default=8, ge=2)
    rrf_k: int = Field(default=60, ge=1)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    vector_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    top_k: int = Field(default=4, ge=1, le=20)
