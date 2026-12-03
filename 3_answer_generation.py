from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
persistent_directory = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
  persist_directory=persistent_directory,
  embedding_function=embedding_model,
  collection_metadata={"hnsw:space": "cosine"}
)

query = "Who invented Java?"

retriever = db.as_retriever(search_kwargs={"k": 5})
relevant_docs = retriever.invoke(query)

print(f"User query: {query}")
print("Relevant documents:")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")



# Combine the query and relevant documents contents
combined_input = f"""Based on the following documents, please answer the question: {query}

Documents:
{chr(10).join([f"-- {doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from the documents. If you can't find the answer in the documents, say "I don't have enough information to answer the question based on the provided documents."
"""

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    max_tokens=512
)

message = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input)
]

result = model.invoke(message)

print("\n---  Generated Answer: ---")
print("Content only")
print(result.content)