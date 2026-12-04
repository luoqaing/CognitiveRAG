"""FastAPI REST API & Interactive Web Console for CognitiveRAG."""

from cognitiverag.api.server import app, create_app

__all__ = ["app", "create_app"]
