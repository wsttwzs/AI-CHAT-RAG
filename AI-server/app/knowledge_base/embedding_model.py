"""封装知识库向量化模型的创建逻辑。"""

from __future__ import annotations

from langchain_community.embeddings import DashScopeEmbeddings

from app.config import settings


def create_embedding_model() -> DashScopeEmbeddings:
    """创建知识库文档向量化阶段使用的嵌入模型客户端。"""

    if not settings.dashscope_api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is required for ingestion")

    return DashScopeEmbeddings(
        model=settings.embedding_model,
        dashscope_api_key=settings.dashscope_api_key,
    )
