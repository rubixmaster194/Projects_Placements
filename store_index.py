from dotenv import load_dotenv
import os

print("1. Starting...")

from langchain_community.document_loaders import PyPDFLoader
from src.helper import (
    filter_to_minimal_docs,
    text_splitter,
    download_embeddings,
)

print("2. Imports successful")

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

print("3. API key loaded:", PINECONE_API_KEY is not None)

from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key=PINECONE_API_KEY)

print("4. Connected to Pinecone client")

loader = PyPDFLoader(
    r"D:\Project\Projects_Placements\data\The-Gale-Encyclopedia-of-Medicine-3rd-Edition-staibabussalamsula.ac_.id_.pdf"
)

print("5. Loading PDF...")

extracted = loader.load()

print("6. Pages loaded:", len(extracted))

filter_data = filter_to_minimal_docs(extracted)

print("7. Documents filtered")

text_chunks = text_splitter(filter_data)

print("8. Chunks:", len(text_chunks))

print("9. Loading embedding model...")

embedding = download_embeddings()

print("10. Embedding model loaded")

index_name = "medical-chatbot-new"

if not pc.has_index(index_name):
    print("11. Creating index...")
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
    )
    print("12. Index created")

print("13. Getting index")

index = pc.Index(index_name)

print("14. Uploading documents")

from langchain_pinecone import PineconeVectorStore

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embedding,
    index_name=index_name,
)

print("15. Finished!")