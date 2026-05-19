import os
import json
import re
from fastapi import FastAPI
from pydantic import BaseModel
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import SystemMessage, HumanMessage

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


db_is_valid = False
if os.path.exists(DB_PATH) and os.path.exists(PDF_FILE):
    pdf_time = os.path.getmtime(PDF_FILE)
    db_time = os.path.getmtime(os.path.join(DB_PATH, "index.faiss"))
    if db_time > pdf_time:
        db_is_valid = True

if db_is_valid:
    print("Loading existing FAISS index...")
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
else:
    print("New PDF detected or Index missing. Re-indexing PDF documents...")
    loader = PyPDFLoader(PDF_FILE)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    texts = text_splitter.split_documents(documents)
    vector_db = FAISS.from_documents(texts, embeddings)
    vector_db.save_local(DB_PATH)



@tool
def search_in_pdf(query: str) -> str:
    """Useful for searching info from the company documents."""
    docs = vector_db.similarity_search(query, k=2)
    return "\n\n".join([doc.page_content for doc in docs])


model = ChatOllama(
    model="llama3.1:8b", 
    temperature=0.0, 
    base_url="http://127.0.0.1:11434"
)
checkpointer = InMemorySaver()


system_prompt_text = (
    "You are a strict, precise corporate support bot. Your only job is to answer the User's Question based strictly on the provided Document Context.\n"
    "STRICT LAWS:\n"
    "1. Read the Document Context and locate the exact answer for the user's question.\n"
    "2. Output ONLY the clean answer sentence. Do NOT mention other questions, other answers, or unrelated terms.\n"
    "3. Do NOT include phrases like 'The direct answer is:' or 'Based on the context:'. Just start speaking the answer directly.\n"
    "4. Do NOT output any question markers, bullet points, numbers, or labels like Q: or A:.\n"
    "5. If the answer cannot be found in the context, say 'Information not found in the documents.'"
)

agent = create_agent(
    model=model,
    tools=[search_in_pdf],
    system_prompt=system_prompt_text,
    checkpointer=checkpointer,
)


class ChatRequest(BaseModel):
    message: str
    thread_id: str



def clean_retrieved_text(text: str) -> str:
    text = re.sub(r'\d+\.\s*[qQ]:', '', text)
    text = re.sub(r'[qQ]:', '', text)
    text = re.sub(r'[aA]:', '', text)
    return text.strip()


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    raw_context = search_in_pdf_inner(request.message)
    
    cleaned_context = clean_retrieved_text(raw_context)
    

    messages = [
        SystemMessage(content=system_prompt_text),
        HumanMessage(content=f"Document Context:\n{cleaned_context}\n\nUser Question: {request.message}")
    ]
    
    async def event_generator():
        async for chunk in model.astream(messages):
            if chunk.content:
                yield chunk.content

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def search_in_pdf_inner(query: str) -> str:
    docs = vector_db.similarity_search(query, k=2)
    return "\n\n".join([doc.page_content for doc in docs])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)