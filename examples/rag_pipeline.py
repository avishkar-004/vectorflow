"""
================================================================================
FILE: rag_pipeline.py
PURPOSE: Retrieval-Augmented Generation (RAG) Pipeline Example
================================================================================

This example demonstrates how to build a RAG system using VectorFlow.

WHAT IS RAG?
------------
RAG = Retrieval-Augmented Generation

Process:
1. User asks a question
2. Retrieve relevant documents from vector database
3. Pass documents + question to LLM
4. LLM generates answer based on retrieved context

WHY RAG?
--------
- LLMs have limited context (knowledge cutoff)
- RAG provides up-to-date information
- Reduces hallucinations (answers based on facts)
- Can cite sources

EXAMPLE USE CASES:
------------------
1. Customer support chatbot (search KB articles)
2. Document Q&A (search company docs)
3. Code assistant (search codebase)
4. Research assistant (search papers)

RAG PIPELINE ARCHITECTURE:
--------------------------
┌─────────────┐
│ User Query  │
└──────┬──────┘
       │
       ▼
┌─────────────────────────┐
│ 1. Generate Embedding   │ ← OpenAI Embeddings
└──────┬──────────────────┘
       │
       ▼
┌─────────────────────────┐
│ 2. Search Vector DB     │ ← VectorFlow
│    (Find top-K docs)    │
└──────┬──────────────────┘
       │
       ▼
┌─────────────────────────┐
│ 3. Build Prompt         │ ← Combine query + docs
│    (Query + Context)    │
└──────┬──────────────────┘
       │
       ▼
┌─────────────────────────┐
│ 4. Call LLM             │ ← OpenAI GPT-4
│    (Generate Answer)    │
└──────┬──────────────────┘
       │
       ▼
┌─────────────┐
│   Answer    │
└─────────────┘

================================================================================
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from vectorflow.storage.vector_store import VectorStore
from vectorflow.storage.metadata_store import MetadataStore
from vectorflow.index.hnsw import HNSWIndex
from vectorflow.embeddings.openai_client import OpenAIEmbeddings
import numpy as np


class RAGPipeline:
    """
    Simple RAG pipeline for question answering.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        index: HNSWIndex,
        embeddings: OpenAIEmbeddings
    ):
        """
        Initialize RAG pipeline.

        Args:
            vector_store: Vector storage
            metadata_store: Metadata storage
            index: Search index
            embeddings: Embeddings client
        """
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.index = index
        self.embeddings = embeddings

    def add_documents(self, documents: list[dict]) -> None:
        """
        Add documents to the knowledge base.

        Args:
            documents: List of dicts with 'text' and optional 'metadata'
        """
        print(f"Adding {len(documents)} documents to knowledge base...")

        # Generate embeddings for all documents
        texts = [doc["text"] for doc in documents]
        embeddings = self.embeddings.embed_batch(texts)

        # Add to vector store
        embeddings_array = np.array(embeddings, dtype=np.float32)
        internal_ids = self.vector_store.add_vectors(embeddings_array)

        # Add metadata
        for i, doc in enumerate(documents):
            metadata = doc.get("metadata", {})
            metadata["text"] = doc["text"]  # Store original text

            self.metadata_store.insert_metadata(
                internal_ids[i],
                f"doc_{internal_ids[i]}",
                metadata
            )

            # Add to index
            # Note: Batch insert would be more efficient
            # self.index.insert(internal_ids[i])

        print(f"Added {len(documents)} documents successfully!")

    def query(self, question: str, top_k: int = 3) -> dict:
        """
        Answer a question using RAG.

        Args:
            question: User's question
            top_k: Number of documents to retrieve

        Returns:
            Dict with answer and sources
        """
        print(f"\nQuestion: {question}")
        print("=" * 60)

        # Step 1: Generate embedding for question
        print("1. Generating question embedding...")
        question_embedding = self.embeddings.embed(question)
        question_array = np.array(question_embedding, dtype=np.float32)

        # Step 2: Search vector database
        print(f"2. Searching for {top_k} relevant documents...")
        # results = self.index.search(question_array, top_k=top_k)

        # Stub: Return empty results (index may not be built)
        results = []

        # Step 3: Retrieve document texts
        print("3. Retrieving document texts...")
        documents = []
        for internal_id, score in results:
            metadata = self.metadata_store.get_metadata(internal_id)
            if metadata:
                documents.append({
                    "text": metadata["metadata"].get("text", ""),
                    "score": score,
                    "metadata": metadata["metadata"]
                })

        # Step 4: Build prompt
        print("4. Building prompt for LLM...")
        context = "\n\n".join([doc["text"] for doc in documents])

        prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer:"""

        # Step 5: Call LLM (stub)
        print("5. Generating answer... (stub)")
        answer = "[This is where GPT-4 would generate an answer]"

        print("\nAnswer:", answer)
        print("\nSources:")
        for i, doc in enumerate(documents, 1):
            print(f"{i}. Score: {doc['score']:.3f}")
            print(f"   {doc['text'][:100]}...")

        return {
            "question": question,
            "answer": answer,
            "sources": documents,
            "prompt": prompt
        }


def main():
    """
    Example usage of RAG pipeline.
    """
    print("=" * 60)
    print("VectorFlow RAG Pipeline Example")
    print("=" * 60)

    # Initialize components
    print("\nInitializing components...")

    vector_store = VectorStore(dimension=1536, filepath="data/rag_vectors.npy")
    metadata_store = MetadataStore("data/rag_metadata.db")
    embeddings = OpenAIEmbeddings(api_key="your-api-key-here")

    # Note: HNSW index stub (would need full implementation)
    # index = HNSWIndex(vector_store, M=16, ef_construction=200)

    # Create RAG pipeline (without index for now)
    # rag = RAGPipeline(vector_store, metadata_store, index, embeddings)

    # Example documents
    documents = [
        {
            "text": "VectorFlow is a high-performance vector database built for AI applications.",
            "metadata": {"source": "docs", "page": 1}
        },
        {
            "text": "The database uses HNSW indexing for fast similarity search.",
            "metadata": {"source": "docs", "page": 2}
        },
        {
            "text": "VectorFlow supports distributed sharding across multiple servers.",
            "metadata": {"source": "docs", "page": 3}
        }
    ]

    # Add documents
    # rag.add_documents(documents)

    # Example queries
    questions = [
        "What is VectorFlow?",
        "How does VectorFlow achieve fast search?",
        "Does VectorFlow support distribution?"
    ]

    # Answer questions
    # for question in questions:
    #     result = rag.query(question, top_k=2)
    #     print("\n" + "=" * 60 + "\n")

    print("\nRAG Pipeline Example Complete!")
    print("\nNote: This is a stub example for learning purposes.")
    print("In production, you would:")
    print("1. Use actual OpenAI API for embeddings")
    print("2. Build HNSW index for fast search")
    print("3. Use GPT-4 for answer generation")
    print("4. Add error handling and logging")


if __name__ == "__main__":
    main()
