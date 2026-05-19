import os
from fastapi import FastAPI
from pydantic import BaseModel
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from fastapi.middleware.cors import CORSMiddleware
from langchain_ollama import ChatOllama


app = FastAPI(title="Garments Support Bot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


PDF_FILE = "document.pdf"
DB_PATH = "faiss_index"

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if os.path.exists(DB_PATH):
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
else:
    loader = PyPDFLoader(PDF_FILE)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)
    vector_db = FAISS.from_documents(texts, embeddings)
    vector_db.save_local(DB_PATH)


@tool
def search_in_pdf(query: str) -> str:
    """Useful for searching info from the company documents."""
    docs = vector_db.similarity_search(query, k=3)
    return "\n\n".join([doc.page_content for doc in docs])

model = ChatOllama(
    model="llama3.1:8b", 
    temperature=0.1,
    base_url="http://127.0.0.1:11434"
)
checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[search_in_pdf],
    system_prompt="You are an office support assistant. Use the search_in_pdf tool for document-related queries.",
    checkpointer=checkpointer,
)


class ChatRequest(BaseModel):
    message: str
    thread_id: str


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": request.message}]},
        config=config
    )
    return {"reply": result["messages"][-1].content}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)