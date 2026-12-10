from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

# Setup
persistent_directory = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = ChatGroq(
  model="openai/gpt-oss-20b",
  api_key=os.getenv("GROQ_API_KEY"),
  temperature=0
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

class QueryVariations(BaseModel):
  queries: list[str]

# Query
original_query = "Explain Python without mentioning its history."
print(f"Query: {original_query}\n")


# -----------------------------------------------
# Step 1: Generate multiple query variations
# -----------------------------------------------
llm_with_tools = llm.with_structured_output(QueryVariations, method="json_mode")

prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:
Original query: {original_query}
return 3 alternative queries that rephrase or approach that same question from different angles.

Return valid JSON matching this structure:
{{
    "queries": [
        "query 1",
        "query 2",
        "query 3"
    ]
}}
"""

response = llm_with_tools.invoke(prompt)
query_variations = response.queries

print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"Variation {i}: {variation}")

print("\n" + "-" * 60 + "\n")



# -----------------------------------------------
# Step 2: Search with each query variation and store results
# -----------------------------------------------

retriever = db.as_retriever(search_kwargs={"k":5}) # Get more docs for better RRF
all_retrieval_result = [] # Store all result for RRF

for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")

    docs = retriever.invoke(query)
    all_retrieval_result.append(docs) # Store for RRF calculation
    
    print(f"Retrieved {len(docs)} documents for query variation {i}:\n")

    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")
    
    print("-" * 50)

print("\n" + "+" * 60)
print("Multi-Query Retrieval Complete!")