"""True hybrid retrieval: dense (FastEmbed + Chroma) fused with sparse BM25. Retrieval only, no LLM or API key needed.

Run `python ocr_pdf.py` once first (the PDF is scanned and has no text layer).
Usage: python hybrid_search.py "what causes heart attacks"
"""
import sys

import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

query = " ".join(sys.argv[1:]) or "what causes heart attacks"
embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")

documents = SimpleDirectoryReader("data", required_exts=[".txt"]).load_data()
collection = chromadb.EphemeralClient().get_or_create_collection("quickstart")
storage_context = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=collection))
nodes = SentenceSplitter().get_nodes_from_documents(documents)
index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)

dense = index.as_retriever(similarity_top_k=4)
sparse = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=4)
# Reciprocal-rank fusion of the two ranked lists; num_queries=1 disables LLM query rewriting (MockLLM is a placeholder that is never called)
hybrid = QueryFusionRetriever([dense, sparse], similarity_top_k=3, num_queries=1, mode="reciprocal_rerank", use_async=False, llm=MockLLM())

for rank, hit in enumerate(hybrid.retrieve(query), 1):
    print(f"[{rank}] score={hit.score:.4f}  {hit.text[:160]!r}")
