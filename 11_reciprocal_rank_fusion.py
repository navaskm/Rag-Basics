from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel
from dotenv import load_dotenv
from collections import defaultdict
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



# -----------------------------------------------
# Step 3: Apply reciprocal rank fusion (RRF)
# -----------------------------------------------

def reciprocal_rank_fusion(chunk_lists, k=60, verbose=True):

    if verbose:
        print(f"\n" + "=" * 60)
        print(f"Applying Reciprocal Rank Fusion (RRF) to {len(chunk_lists)} result sets...")
        print("="*60 )
        print(f"\n using k={k}")
        print("Calculating RRF scores.../n")

    # data structures for RRF calculation
    rrf_score = defaultdict(float) # Will store: {chunk_content: rrf_score}
    all_unique_chunks = {} # Will store: {chunk_content: actual_chunk_object}

    # For verbose output - track chunk IDs
    chunk_id_map = {}
    chunk_counter = 1

    # Go throw each retrieval results
    for query_index, chunks in enumerate(chunk_lists, 1):

      if verbose:
         print(f"Processing Query {query_index} results")

      # Go through each chunk in the result set
      for position, chunk in enumerate(chunks, 1):

        # Use chunk content as unique identifier
        chunk_content = chunk.page_content

        # Assign a simple ID if we have't see this chunk before
        if chunk_content not in chunk_id_map:
          chunk_id_map[chunk_content] = f"Chunk_{chunk_counter}"
          chunk_counter += 1

        chunk_id = chunk_id_map[chunk_content]

        # Store the chunk object (in case we have't seen it before)
        all_unique_chunks[chunk_content] = chunk

        # Calculate RRF position score for this chunk
        position_score = 1 / (k + position)

        # add to RRF score
        rrf_score[chunk_content] += position_score

        if verbose:
          print(f"Position {position}: {chunk_id} + {position_score:.4f} (running total: {rrf_score[chunk_content]:.4f})")
          print(f"Preview : {chunk_content[:80]}...\n")

      if verbose:
        print()


    # sort chunk by RRF score (highest first)
    sorted_chunks = sorted(
       [(all_unique_chunks[chunk_content], score) for chunk_content, score in rrf_score.items()],
       key=lambda x: x[1], # sort by RRF sort
       reverse=True # highest score first
    )

    if verbose:
        print(f"\n" + "=" * 60)
        print(f"RRF Complete!: Processed {len(sorted_chunks)} unique chunks from {len(chunk_lists)} queries.")
        print("="*60 )
        print()

    return sorted_chunks

# Apply RRF to our retrieved results
fused_results = reciprocal_rank_fusion(all_retrieval_result, k=60, verbose=True)



# -----------------------------------------------
# Step 4: Display final fused results
# -----------------------------------------------

print("\n" + "=" * 60)
print(f"FINAL RRF RANKING")
print("="*60 )

print (f"\nTop {min(10, len(fused_results))} documents after RRF fusion\n")

for rank, (doc, rrf_score) in enumerate(fused_results[:10], 1):
    print(f"Rank {rank}: RRF Score: {rrf_score:.4f}")
    print(f"Document Preview: {doc.page_content[:200]}...\n")
    print("-" * 60)

print(f"RRF Complete! Fused {len(fused_results)} unique documents from {len(query_variations)}")