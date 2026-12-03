import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter

# from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()



def load_documents(doc_path = "docs"):

  """Load documents from the specified directory using DirectoryLoader and TextLoader."""
  print(f"Loading documents from: {doc_path}")

  # Check if directory exists
  if not os.path.exists(doc_path):
    raise FileNotFoundError(f"The specified directory does not exist: {doc_path}")

  # load all .txt files from the docs directory
  loader = DirectoryLoader(doc_path, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
  documents = loader.load()

  if len(documents) == 0:
    raise ValueError(f"No documents found in the specified directory: {doc_path}")

  for i, doc in enumerate(documents[:2]): # show first two documents
    print(f"\nDocument {i+1}")
    print(f" Source: {doc.metadata['source']}")
    print(f" Content Length: {len(doc.page_content)} characters")
    print(f" Content Preview: {doc.page_content[:100]}...")  # print first 100 characters
    print(f" Metadata: {doc.metadata}")

  return documents



def split_documents(documents, chunk_size=800, chunk_overlap=0):

  """Split documents into chunks using CharacterTextSplitter."""
  print(f"\nSplitting documents into chunks with chunk size: {chunk_size} and overlap: {chunk_overlap}")

  text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
  chunks = text_splitter.split_documents(documents)

  print(f"Total chunks created: {len(chunks)}")

  if chunks:
    for i, chunk in enumerate(chunks[:5]): # show first five chunks
      print(f"\n=== Chunk {i+1} ===")
      print(f" Source: {chunk.metadata['source']}")
      print(f" Content Length: {len(chunk.page_content)} characters")
      print(f"Content")
      print(chunk.page_content)
      print("" * 50)

    if len(chunks) > 5:
      print(f"\n...and {len(chunks) - 5} more chunks.")

  return chunks



def create_embeddings(chunks, persist_directory="db/chroma_db"):
  
  """Create embeddings for the chunks and store them in a Chroma vector store."""
  print(f"\nCreating embeddings and storing them in Chroma vector store at: {persist_directory}")

  # Create embeddings
  # embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
  embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
  )

  # Create Chroma vector store
  vector_store = Chroma.from_documents(
    chunks,
    embedding=embedding_model,
    persist_directory=persist_directory,
    collection_metadata={"hnsw:space": "cosine"}
  )

  print(f"Embeddings created and stored successfully in: {persist_directory}")
  return vector_store




def main():

  print("Main function started")

  # Load documents
  documents = load_documents(doc_path="docs")

  # Split documents into chunks
  chunks = split_documents(documents)

  # Create embeddings for the chunks and store them in a Chroma vector store
  vectorstore = create_embeddings(chunks)

if __name__ == "__main__":
  main()