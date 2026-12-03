from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()
persistent_directory = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
  persist_directory=persistent_directory,
  embedding_function=embedding_model,
  collection_metadata={"hnsw:space": "cosine"}
)

model = ChatGroq(
  model="openai/gpt-oss-20b",
  temperature=0.3,
  max_tokens=512
)

call_history = []


def ask_question(query):
  print(f"\nYou asked: {query}")

  if call_history:
    message = [
        SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewrite question."),
      ] + call_history + [
        HumanMessage(content=f"New question: {query}")
      ]

    result = model.invoke(message)
    search_question = result.content.strip()
    print(f"Searching for : {search_question}")

  else:
    search_question = query
   

  # find the relevant document
  retriever = db.as_retriever(search_kwargs={"k": 3})
  docs = retriever.invoke(search_question)

  print(f"Found {len(docs)} relevant documents.")
  for i, doc in enumerate(docs, 1):
    # Show first two lines of each document
    lines = doc.page_content.split("\n")[:2]
    preview = '\n'.join(lines)
    print(f"Document {i} preview:\n{preview}\n")

  # create final prompt
  combined_input = f"""Based on the following documents, please answer the question: {query}

    Documents:
      {"\n".join([f"-- {doc.page_content}" for doc in docs])}

      Please provide a clear, helpful answer using only the information from the documents. If you can't
      find the answer in the documents, say "I don't have enough information to answer the question based on the provided documents."
  """

  message = [
    SystemMessage(content="You are a helpful assistant. that answers questions based on the provided documents. If you can't find the answer in the documents, say 'I don't have enough information to answer the question based on the provided documents.'")
  ] + call_history + [
    HumanMessage(content=combined_input)
  ]

  result = model.invoke(message)
  answer = result.content

  call_history.append(HumanMessage(content=query))
  call_history.append(AIMessage(content=answer))

  print("\n---  Generated Answer: ---")
  print(answer)

  return answer



def start_chat():
  print("Welcome to the chat! Type 'exit' to quit.")

  while True:
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
      print("Goodbye!")
      break

    ask_question(user_input)



if __name__ == "__main__":
    start_chat()