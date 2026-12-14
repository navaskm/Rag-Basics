# from langchain.retrievers import EnsembleRetriever, BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

chunks = [
    "Python is a high-level programming language widely used for web development, automation, data science, and artificial intelligence.",
    "Machine learning is a branch of artificial intelligence that enables computers to learn patterns from data without explicit programming.",
    "Deep learning uses artificial neural networks with multiple layers to process complex data such as images, audio, and text.",
    "Natural Language Processing (NLP) enables computers to understand, interpret, and generate human language.",
    "Retrieval Augmented Generation (RAG) combines information retrieval with large language models to generate context-aware answers.",
    "Vector databases store numerical representations of data called embeddings and support similarity-based searches.",
    "ChromaDB is an open-source vector database commonly used to store and retrieve document embeddings in AI applications.",
    "BM25 is a keyword-based ranking algorithm that retrieves documents based on query term frequency and inverse document frequency.",
    "Hybrid search combines keyword-based retrieval and semantic vector search to improve search accuracy and relevance.",
    "Hugging Face provides pretrained transformer models, datasets, and tools for natural language processing and machine learning.",
    "Embeddings convert text into numerical vectors that represent semantic meaning and relationships between words or sentences.",
    "LangChain is a framework for developing applications powered by large language models, including chatbots and RAG systems.",
    "Large Language Models (LLMs) are AI models trained on massive text datasets to understand and generate human-like language.",
    "Cosine similarity measures the similarity between two vectors by calculating the cosine of the angle between them.",
    "Recursive Character Text Splitter divides large documents into smaller chunks using a hierarchy of separators.",
    "Reciprocal Rank Fusion (RRF) combines multiple ranked search result lists into one unified ranking.",
    "MongoDB is a NoSQL database that stores information in flexible JSON-like documents instead of traditional relational tables.",
    "PostgreSQL is an open-source relational database management system that supports SQL, transactions, indexing, and JSON data.",
    "Reranking improves search results by evaluating retrieved documents against a query and sorting them by relevance.",
    "Multi-query retrieval generates multiple variations of a user query to retrieve relevant documents from different search perspectives."
]

# Convert to Document objects from langchain_core
documents = [Document(page_content=chunk, metadata={"source": f"chunk_{i}"}) for i, chunk in enumerate(chunks)]

print("Sample data")
for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}: {chunk}")
print("-" * 60 + "\n\n\n")


# Vector retriever setup
print("Setting up Vector Retriever")
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma(
    collection_name="hybrid_search",
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)
# Add documents to vector database
vector_store.add_documents(documents)
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# Test semantic search
# test_query = "What is the role of embeddings in AI?" # Work in semantic search but would't work with keyword search
test_query = "How does hybrid search improve the accuracy of information retrieval in a RAG system, and what roles do BM25 and vector search play?"

print(f"\nTest query: {test_query}")
test_docs = vector_retriever.invoke(test_query)
for doc in test_docs:
    print(f"Found: {doc.page_content}")
print("-" * 60 + "\n\n\n")



# BM25 retriever setup
print("\nSetting up BM25 Retriever")
bm25_retriever = BM25Retriever.from_documents(documents, k=2)

# Test exact keyword matching search
test_query = "How does hybrid search improve the accuracy of information retrieval in a RAG system, and what roles do BM25 and vector search play?" # Works in semantic search but wouldn't work with keyword search
print(f"\nTest query: {test_query}")
test_docs = bm25_retriever.invoke(test_query)
for doc in test_docs:
    print(f"Found: {doc.page_content}")
print("-" * 60 + "\n\n\n")



# Hybrid retriever (combining BM25 and vector search)
print("\nSetting up Hybrid Retriever")
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

test_query = "How does hybrid search improve the accuracy of information retrieval in a RAG system, and what roles do BM25 and vector search play?"
print(f"\nTest query: {test_query}")

hybrid_docs = hybrid_retriever.invoke(test_query)
for i, doc in enumerate(hybrid_docs, 1):
    print(f"Found {i}: {doc.page_content}")
print("-" * 60 + "\n\n\n")



combined_input = f"""based on the following documents, answer the question: {test_query}
Documents:
{chr(10).join([f"- {doc.page_content}" for doc in hybrid_docs])}

Please provide a detailed answer to the question using the information from the documents above.
\n\n"""

llm = ChatGroq(model="qwen/qwen3.8-27b",temperature=0, max_tokens=700)
message = [
    SystemMessage(content="You are a helpful assistant that provides detailed answers based on the provided documents."),
    HumanMessage(content=combined_input)
]
result = llm.invoke(message)

print(f"\n\n\nFinal Answer:\n{result.content}")