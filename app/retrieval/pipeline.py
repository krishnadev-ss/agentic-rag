from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from llama_index.core import QueryBundle, SimpleDirectoryReader
from llama_index.core.postprocessor import LongContextReorder, SentenceTransformerRerank
from llama_index.core.schema import Document, NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever

from app.core.utils import checksum_bytes, dedupe_preserve_order
from app.llm.base import LLMProvider
from app.schemas.llm import QueryRewriteResult, UsageRecord
from app.db.repositories import Repository
from app.retrieval.vector_store import VectorStoreManager


class RetrievalService:
    def __init__(self, settings: Any, llm_provider: LLMProvider, vector_store: VectorStoreManager) -> None:
        self.settings = settings
        self.llm_provider = llm_provider
        self.vector_store = vector_store
        self.reranker = SentenceTransformerRerank(
            model="cross-encoder/ms-marco-MiniLM-L-2-v2",
            top_n=settings.rerank_top_n,
        )
        self.reorderer = LongContextReorder()

    async def ingest_paths(self, paths: Sequence[Path], repository: Repository) -> Dict[str, Any]:
        ingested = 0
        skipped = 0
        created_chunks = 0
        sources: List[str] = []

        for path in paths:
            payload = path.read_bytes()
            checksum = checksum_bytes(payload)
            if await repository.get_document_by_checksum(checksum):
                skipped += 1
                continue

            documents = await asyncio.to_thread(self._load_documents, path)
            prepared_docs = self._prepare_documents(documents, path)
            nodes = await self.vector_store.insert_documents(prepared_docs)
            await repository.add_document(
                source_path=str(path),
                title=path.name,
                checksum=checksum,
                chunk_count=len(nodes),
                metadata_json={"source_type": path.suffix.lstrip(".")},
            )
            ingested += 1
            created_chunks += len(nodes)
            sources.append(str(path))

        return {
            "ingested_documents": ingested,
            "created_chunks": created_chunks,
            "skipped_documents": skipped,
            "sources": sources,
        }

    async def retrieve(
        self,
        query: str,
        session_context: Sequence[str],
        long_term_context: Sequence[str],
    ) -> Tuple[Dict[str, Any], UsageRecord]:
        index = await self.vector_store.get_index()
        if index is None:
            return (
                {
                    "rewritten_queries": [query],
                    "keywords": [],
                    "top_chunks": [],
                    "raw_hits": [],
                },
                UsageRecord(model="retrieval-none", input_tokens=0, output_tokens=0, total_tokens=0),
            )

        rewrite_prompt = self._build_rewrite_prompt(query, session_context, long_term_context)
        rewrite_result = await self.llm_provider.generate_structured(
            QueryRewriteResult,
            system_prompt=(
                "You optimize search queries for hybrid retrieval. "
                "Return concise rewrites and focused keywords."
            ),
            user_prompt=rewrite_prompt,
        )
        rewritten_queries = dedupe_preserve_order([query] + rewrite_result.parsed.rewritten_queries)
        hit_sets = []
        for rewritten_query in rewritten_queries[:4]:
            hit_sets.append(await asyncio.to_thread(self._run_vector_search, index, rewritten_query))
            hit_sets.append(await asyncio.to_thread(self._run_keyword_search, index, rewritten_query))

        fused = self._reciprocal_rank_fusion(hit_sets)
        reranked = await asyncio.to_thread(
            self.reranker.postprocess_nodes,
            fused[: self.settings.retrieval_top_k],
            QueryBundle(query_str=query),
        )
        reordered = await asyncio.to_thread(
            self.reorderer.postprocess_nodes,
            reranked,
            QueryBundle(query_str=query),
        )
        compressed = self._compress_context(query, reordered[: self.settings.rerank_top_n])

        return (
            {
                "rewritten_queries": rewritten_queries,
                "keywords": rewrite_result.parsed.keywords,
                "raw_hits": [self._serialize_hit(node) for node in fused[: self.settings.retrieval_top_k]],
                "top_chunks": compressed,
            },
            rewrite_result.usage,
        )

    def _load_documents(self, path: Path) -> List[Document]:
        return SimpleDirectoryReader(input_files=[str(path)]).load_data()

    def _prepare_documents(self, documents: Sequence[Document], path: Path) -> List[Document]:
        prepared = []
        for position, document in enumerate(documents):
            document.metadata = {
                **document.metadata,
                "source": str(path),
                "title": path.name,
                "doc_position": position,
            }
            prepared.append(document)
        return prepared

    def _run_vector_search(self, index: Any, query: str) -> List[NodeWithScore]:
        retriever = index.as_retriever(similarity_top_k=self.settings.retrieval_top_k)
        return list(retriever.retrieve(query))

    def _run_keyword_search(self, index: Any, query: str) -> List[NodeWithScore]:
        retriever = BM25Retriever.from_defaults(
            docstore=index.docstore,
            similarity_top_k=self.settings.retrieval_top_k,
        )
        return list(retriever.retrieve(query))

    def _reciprocal_rank_fusion(self, hit_sets: Sequence[Sequence[NodeWithScore]]) -> List[NodeWithScore]:
        fused_scores: Dict[str, float] = defaultdict(float)
        node_lookup: Dict[str, NodeWithScore] = {}
        for hit_set in hit_sets:
            for rank, hit in enumerate(hit_set, start=1):
                node_id = hit.node.node_id
                fused_scores[node_id] += 1.0 / (60 + rank)
                if hit.score is not None:
                    fused_scores[node_id] += max(hit.score, 0.0) / 100.0
                node_lookup[node_id] = hit

        ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        fused_hits = []
        for node_id, score in ordered:
            node_with_score = node_lookup[node_id]
            node_with_score.score = score
            fused_hits.append(node_with_score)
        return fused_hits

    def _compress_context(self, query: str, nodes: Sequence[NodeWithScore]) -> List[Dict[str, Any]]:
        query_terms = set(query.lower().split())
        compressed = []
        for node in nodes:
            sentences = [item.strip() for item in node.text.split(". ") if item.strip()]
            scored_sentences = []
            for sentence in sentences:
                sentence_terms = set(sentence.lower().split())
                overlap = len(query_terms & sentence_terms)
                score = overlap / max(len(query_terms), 1)
                scored_sentences.append((sentence, score))
            scored_sentences.sort(key=lambda item: item[1], reverse=True)
            selected = [sentence for sentence, score in scored_sentences[:3] if score > 0]
            if not selected:
                selected = sentences[:2]
            compressed.append(
                {
                    "chunk_id": node.node.node_id,
                    "score": round(float(node.score or 0.0), 4),
                    "source": node.node.metadata.get("source", "unknown"),
                    "title": node.node.metadata.get("title"),
                    "text": ". ".join(selected)[:1400],
                    "token_estimate": math.ceil(len(" ".join(selected).split()) * 1.2),
                }
            )
        return compressed

    def _serialize_hit(self, node: NodeWithScore) -> Dict[str, Any]:
        return {
            "chunk_id": node.node.node_id,
            "source": node.node.metadata.get("source", "unknown"),
            "title": node.node.metadata.get("title"),
            "score": round(float(node.score or 0.0), 4),
            "text": node.text[:800],
        }

    def _build_rewrite_prompt(
        self,
        query: str,
        session_context: Sequence[str],
        long_term_context: Sequence[str],
    ) -> str:
        return (
            "Query: {query}\n"
            "Recent session context:\n{session}\n"
            "Relevant long-term memory:\n{long_term}\n"
            "Return rewrites that improve recall for vector and keyword search."
        ).format(
            query=query,
            session="\n".join(session_context[-5:]) or "None",
            long_term="\n".join(long_term_context[:3]) or "None",
        )
