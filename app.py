import os
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

PDF_FILE = "document.pdf"
loader = PyPDFLoader(PDF_FILE)
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(documents)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.from_documents(texts, embeddings)


@tool
def search_in_pdf(query: str) -> str:
    docs = vector_db.similarity_search(query, k=3)
    return "\n\n".join([doc.page_content for doc in docs])


model = init_chat_model("ollama:llama3.1", temperature=0.2)

checkpointer = InMemorySaver()

SYSTEM_PROMPT = """You are a helpful assistant. 
Use the 'search_in_pdf' tool to find relevant information from the uploaded document. 
If the information is not in the document, tell the user that you couldn't find it."""

agent = create_agent(
    model=model,
    tools=[search_in_pdf],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

print("\n--- AI Agent Ready (Write 'exit' to close the chat) ---")

thread_id = "user_session_1"

while True:
    user_input = input("\nyou: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    
    print("thinking...")
    

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"configurable": {"thread_id": thread_id}}
    )
    
    print(f"\nbot: {result['messages'][-1].content}")