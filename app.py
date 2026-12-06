import os
from dotenv import load_dotenv

# Document Loader
from langchain_community.document_loaders import PyPDFLoader

# Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Vector Store
from langchain_community.vectorstores import FAISS

# Groq
from langchain_groq import ChatGroq

# Prompt
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ==============================
# Load API Key
# ==============================

groq_api_key = os.getenv("GROQ_API_KEY")

if groq_api_key is None:
    print("Groq API Key not found!")
    exit()

# ==============================
# Load PDF
# ==============================

loader = PyPDFLoader("sample.pdf")

documents = loader.load()

print("Pages Loaded :", len(documents))

# ==============================
# Split Text
# ==============================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

docs = splitter.split_documents(documents)

print("Chunks :", len(docs))

# ==============================
# Embeddings
# ==============================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==============================
# Vector Database
# ==============================

db = FAISS.from_documents(
    docs,
    embeddings
)

retriever = db.as_retriever(search_kwargs={"k":3})

print("Vector Store Ready!")

# ==============================
# LLM
# ==============================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)
# ==============================
# Prompt
# ==============================

prompt = ChatPromptTemplate.from_template(
"""
You are a helpful assistant.

Answer ONLY from the context.

Context:
{context}

Question:
{question}
"""
)

# ==============================
# Chat Loop
# ==============================

print("\n===== RAG Chatbot =====")

while True:

    question = input("\nAsk Question (type exit): ")

    if question.lower() == "exit":
        break

    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    chain = prompt | llm

    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    print("\nAnswer:\n")
    print(response.content)
