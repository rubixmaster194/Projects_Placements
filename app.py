from flask import Flask, request, render_template
from dotenv import load_dotenv
import os

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore

from src.helper import download_embeddings
from src.prompt import system_prompt

# ==========================================================
# Load Environment Variables
# ==========================================================

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ==========================================================
# Flask App
# ==========================================================

app = Flask(__name__)

# ==========================================================
# Embedding Model
# ==========================================================

embedding = download_embeddings()

# ==========================================================
# Load Existing Pinecone Index
# ==========================================================

index_name = "medical-chatbot-new"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embedding
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

# ==========================================================
# LLM
# ==========================================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0.2,
    max_tokens=512
)

# ==========================================================
# Prompt
# ==========================================================

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}")
    ]
)

# ==========================================================
# RAG Chain
# ==========================================================

question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

# ==========================================================
# Routes
# ==========================================================

@app.route("/")
def home():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():

    user_input = request.form.get("msg")

    if not user_input:
        return "Please enter a message."

    print("="*60)
    print("USER :", user_input)

    response = rag_chain.invoke(
        {
            "input": user_input
        }
    )

    answer = response["answer"]

    print("BOT :", answer)
    print("="*60)

    return answer


# ==========================================================
# Run App
# ==========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=8080,
        debug=True
    )