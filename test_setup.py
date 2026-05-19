import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ১. পিডিএফ লোড করার টেস্ট
print("--- ১. পিডিএফ লোড করা হচ্ছে ---")
loader = PyPDFLoader("document.pdf") # আপনার ফাইলের নাম দিন
pages = loader.load_and_split()
print(f"সফল! পিডিএফে মোট {len(pages)} টি পেজ পাওয়া গেছে।")

# ২. এম্বেডিং মডেল টেস্ট (এটি প্রথমবার রান হতে সময় নেবে)
print("\n--- ২. এম্বেডিং মডেল লোড হচ্ছে (ধৈর্য ধরুন...) ---")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ৩. ভেক্টর স্টোর (FAISS) টেস্ট
print("\n--- ৩. ইনডেক্স তৈরি করা হচ্ছে ---")
vector_db = FAISS.from_documents(pages, embeddings)
print("সফল! আপনার নলেজ বেস তৈরি হয়েছে।")

# ৪. সার্চ টেস্ট
query = "What is this document about?" # পিডিএফে আছে এমন কিছু লিখে সার্চ দিন
docs = vector_db.similarity_search(query)
print(f"\nসার্চ রেজাল্ট: {docs[0].page_content[:200]}...")