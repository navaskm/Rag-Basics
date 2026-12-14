from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_cohere import CohereRerank
from dotenv import load_dotenv
import os

load_dotenv()
cohere_api_key = os.getenv("CO_API_KEY")


chunks = [
    # 1–10: Reranking fundamentals
    "Reranking is a second-stage retrieval process that reorders initially retrieved documents based on their relevance to a user query.",
    "A reranker improves search quality by examining the relationship between a search query and each retrieved document.",
    "Traditional retrieval systems often retrieve several candidate documents, but the first results are not always the most relevant.",
    "A reranking system takes candidate documents from a retriever and sorts them according to relevance scores.",
    "The main purpose of reranking in RAG is to provide the language model with more useful and relevant context.",
    "Reranking usually happens after the initial retrieval stage and before the generation stage in a RAG pipeline.",
    "A retrieval system may return twenty documents, while a reranker selects the five most relevant documents.",
    "Reranking can improve answer quality by reducing irrelevant information in the context supplied to an LLM.",
    "A reranker does not normally search the entire document collection; it evaluates candidates returned by an initial retriever.",
    "The retrieval and reranking stages work together to balance search speed and result relevance.",

    # 11–20: Retrieval and reranking pipeline
    "A typical RAG pipeline contains document ingestion, text splitting, embedding generation, indexing, retrieval, reranking, and answer generation.",
    "The retriever performs the first search and collects candidate documents from a vector database or keyword index.",
    "The reranker receives the user's query and candidate documents, calculates relevance scores, and sorts the candidates.",
    "After reranking, the top-ranked documents are passed to the language model as context.",
    "Increasing the number of retrieved candidates can improve recall but may also increase reranking cost.",
    "A retrieval pipeline can retrieve fifty candidates and use a reranker to select the five best results.",
    "The initial retrieval stage should prioritize finding potentially relevant documents rather than producing a perfect final ranking.",
    "Reranking helps identify relevant documents that may appear lower in the initial retrieval results.",
    "The final context selection stage can remove low-scoring documents before sending information to an LLM.",
    "A well-designed RAG pipeline evaluates both retrieval quality and the quality of the final generated answer.",

    # 21–30: Cross-encoder models
    "A cross-encoder processes the query and document together as one input to predict their relevance.",
    "Cross-encoders can capture detailed interactions between query words and document content.",
    "A cross-encoder typically produces a relevance score for each query-document pair.",
    "Cross-encoder reranking is often more accurate than simple embedding similarity for comparing individual query-document pairs.",
    "A cross-encoder must evaluate each candidate document separately, which can make it slower for large candidate sets.",
    "The query and document are usually combined into a single token sequence before being processed by a cross-encoder.",
    "Cross-encoder models are commonly used in the second stage of neural information retrieval systems.",
    "A cross-encoder does not necessarily produce a probability; its output may be an uncalibrated relevance score.",
    "The BERT architecture can be fine-tuned as a cross-encoder for query-document relevance classification.",
    "Cross-encoders are useful when ranking accuracy is more important than the computational cost of scoring candidates.",

    # 31–40: Bi-encoders and embeddings
    "A bi-encoder independently converts a query and document into vector embeddings.",
    "Bi-encoders allow document embeddings to be calculated and stored before a user submits a query.",
    "Vector search compares query embeddings with document embeddings using a similarity metric.",
    "Cosine similarity measures the angle between two vectors and is commonly used for semantic search.",
    "Bi-encoders are efficient for large-scale retrieval because document vectors can be reused across multiple queries.",
    "Sentence Transformers provides models for generating sentence and paragraph embeddings.",
    "A bi-encoder may retrieve semantically related documents even when they do not contain the exact query keywords.",
    "Embedding models represent text as numerical vectors that capture semantic information.",
    "A vector database can perform approximate nearest-neighbor search over stored document embeddings.",
    "Bi-encoder retrieval is often followed by cross-encoder reranking to improve the ordering of candidate documents.",

    # 41–50: Relevance scores and ranking
    "A relevance score estimates how closely a document matches the information requested in a query.",
    "A reranker sorts documents from the highest relevance score to the lowest relevance score.",
    "A score of 0.95 is not automatically better than 0.80 across different reranker models because score scales can differ.",
    "Relevance scores should be interpreted according to the model that produced them.",
    "The top-k parameter controls how many results are returned after ranking.",
    "A reranker can assign a low score to a document that shares keywords with the query but does not answer the question.",
    "A document with different wording may receive a high relevance score if its meaning closely matches the query.",
    "Ranking quality depends on the query, candidate documents, model, and relevance criteria.",
    "A threshold can be used to remove documents whose reranking scores are below an application-specific cutoff.",
    "The highest-scoring document is not always sufficient to answer a complex question, so multiple relevant documents may be needed.",

    # 51–60: Popular reranking models and tools
    "BGE Reranker models are designed to score the relevance between queries and passages.",
    "BAAI provides BGE reranker models that can be used in retrieval-augmented generation applications.",
    "The BGE reranker can be used after a vector retriever to reorder candidate passages.",
    "Cohere Rerank provides an API for ranking documents according to their relevance to a search query.",
    "Sentence Transformers includes CrossEncoder utilities for loading and using cross-encoder models.",
    "The cross-encoder/ms-marco-MiniLM-L-6-v2 model is commonly used for passage reranking experiments.",
    "The jina-reranker family provides models designed for relevance scoring and document reranking.",
    "Hugging Face hosts pretrained reranking models that developers can download and run locally.",
    "A reranking API can reduce local hardware requirements by performing relevance scoring on a remote service.",
    "Model selection should consider accuracy, inference speed, memory usage, language support, and deployment cost.",

    # 61–70: LangChain and practical implementation
    "LangChain can connect retrievers and reranking components to build retrieval-augmented generation pipelines.",
    "A document reranker can be implemented as a custom component that accepts a query and a list of Document objects.",
    "The page_content property of a LangChain Document contains the text that can be evaluated by a reranker.",
    "Document metadata can preserve information such as source filenames, page numbers, and document identifiers during reranking.",
    "A custom reranking function can calculate scores for all candidate documents and sort them in descending order.",
    "A reranking pipeline should preserve the original document metadata so the application can identify the source of an answer.",
    "The number of candidate documents passed to a cross-encoder should be limited to control inference time.",
    "A LangChain retriever can be used to obtain initial candidates before applying a separate reranking step.",
    "A reranking component should handle empty candidate lists without producing an error.",
    "A production reranking implementation should include error handling, logging, latency measurement, and model configuration.",

    # 71–80: Evaluation and performance
    "Mean Reciprocal Rank measures how highly the first relevant result appears in a ranked list.",
    "Normalized Discounted Cumulative Gain evaluates ranking quality while considering the positions of relevant documents.",
    "Precision at K measures the proportion of the top K retrieved results that are relevant.",
    "Recall at K measures how many of all known relevant documents appear among the top K results.",
    "A reranker should be evaluated using queries with human-labeled relevance judgments.",
    "Comparing retrieval results before and after reranking helps measure whether the second-stage model improves ranking quality.",
    "Inference latency measures how long a reranker takes to score and order candidate documents.",
    "Batching multiple query-document pairs can improve reranking throughput on suitable hardware.",
    "Large reranker models may improve relevance quality but require more memory and processing time.",
    "A useful reranking benchmark should include realistic queries, relevant passages, irrelevant passages, and ranking metrics.",

    # 81–90: Advanced reranking concepts
    "Listwise reranking considers the relative ordering of multiple candidate documents rather than evaluating only one pair at a time.",
    "Pointwise reranking assigns an independent relevance score to each query-document pair.",
    "Pairwise ranking trains a model to determine which of two candidate documents is more relevant to a query.",
    "A reranker trained on domain-specific data may perform better on specialized terminology than a general-purpose model.",
    "Hard negative examples are documents that appear relevant but do not actually satisfy the query.",
    "Training with hard negatives can help a reranker distinguish between closely related but different topics.",
    "Long-document reranking may require truncation, passage splitting, or aggregation of multiple passage scores.",
    "Multilingual rerankers can evaluate query-document relevance across supported languages.",
    "Hybrid retrieval combines lexical and semantic search before applying a reranking model.",
    "A reranker can improve hybrid search by evaluating the meaning of each candidate against the complete query.",

    # 91–100: Real-world RAG scenarios
    "In a customer support chatbot, reranking can prioritize help articles that directly address a user's reported problem.",
    "In a medical research search system, reranking can prioritize passages that directly discuss the requested research topic.",
    "In a legal document assistant, reranking can identify clauses that are more relevant to a user's legal question.",
    "In an e-commerce search engine, reranking can prioritize product descriptions that best match a customer's requirements.",
    "In a code documentation assistant, reranking can select API documentation that matches the developer's programming question.",
    "In a company knowledge base, reranking can prioritize internal policies that directly answer employee questions.",
    "In a PDF question-answering system, reranking can identify the most relevant passages from many extracted document chunks.",
    "In a multi-document RAG system, reranking can reduce duplicate or unrelated passages before answer generation.",
    "A RAG system should instruct the language model to answer from retrieved evidence and acknowledge when the context is insufficient.",
    "The goal of reranking is not simply to return the highest number of documents but to place the most useful evidence at the top."
]

# Convert to Document objects from langchain_core
documents = [Document(page_content=chunk, metadata={"source": f"chunk_{i}"}) for i, chunk in enumerate(chunks)]

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma(
    collection_name="hybrid_search",
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)
# Add documents to vector database
vector_store.add_documents(documents)
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 15})

# BM25 retriever setup
bm25_retriever = BM25Retriever.from_documents(documents, k=15)

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.7, 0.3]
)
print("\n Setting up Reranker" + "\n\n\n")

query = "How does a cross-encoder reranker improve document relevance in a RAG pipeline, and how is it different from a bi-encoder?"



print("STEP: 1 Hybrid Search Results")
print("-" * 60)

retrieved_docs = hybrid_retriever.invoke(query) # Get top 25 documents from hybrid search

# show the top 10 retrieved documents
for i, doc in enumerate(retrieved_docs, 1):
    print(f"{i:2d}. {doc.page_content}")

print(f"\n Retrieved {len(retrieved_docs)} total chunks for reranking" + "\n\n\n")



print("STEP: 2 After cohere reranking top (10) results")
print("-" * 60)

# Initialize the Cohere reranker
cohere_reranker = CohereRerank(model="rerank-v5.0-fast", top_n=10, cohere_api_key=cohere_api_key)

# Rerank the reviewed document
reranked_docs = cohere_reranker.compress_documents(retrieved_docs, query)

# Show reranked results
for i, doc in enumerate(reranked_docs, 1):
    print(f"{i:2d}. {doc.page_content}")



print("\n" + "="*80)
print("ANALYSIS")
print("mixed relevant and irrelevant results")
print("most relevant info at the top")
print("notice how reranking moved the most contextually relevant chunks higher")

print("\n" + "="*80)
print("KEY IMPROVEMENT AFTER RERANKING")
print("-"*40)

hybrid_top5 = [doc.page_content for doc in retrieved_docs[:5]]
reranked_top5 = [doc.page_content for doc in reranked_docs[:5]]

print("BEFORE (hybrid top 5)")
for i, content in enumerate(hybrid_top5, 1):
    print(f"{i}. {content}")

print("")

print("AFTER (reranked top 5)")
for i, content in enumerate(reranked_top5, 1):
    print(f"{i}. {content}")



print("\n" + "="*80)
print("FINAL: RAG with reranked context")
print("-"*40)

# Use top 5 reranked documents as context for RAG
top_ranked = reranked_docs[:5]

combined_input = f"""Based on the following documents, answer the question: {query}

Documents:{chr(10).join([f"- {doc.page_content}" for doc in top_ranked])}

please provide a clear, helpful answer to the question using the information from the documents above.
"""

llm = ChatGroq(model="qwen/qwen3.8-27b",temperature=0, max_tokens=700)
message = [
    SystemMessage(content="You are a helpful assistant that provides detailed answers based on the provided documents."),
    HumanMessage(content=combined_input)
]
result = llm.invoke(message)

print("\n Generated Answer:")
print("-" * 40)
print(result.content)