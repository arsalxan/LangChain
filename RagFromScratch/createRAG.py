import os
import numpy as np
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI  # or use langchain_openai
from langchain_core.messages import HumanMessage, SystemMessage

# Load environment variables (e.g., Google API key)
load_dotenv()

# 1️⃣ Load and read the document
loader = TextLoader("langChainIntro.txt")  # Your text file
documents = loader.load()

# 2️⃣ Split document into manageable chunks
text_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0)
docs = text_splitter.split_documents(documents)

# 3️⃣ Convert text chunks into embeddings
embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
doc_texts = [doc.page_content for doc in docs]
doc_embeddings = embedder.embed_documents(doc_texts)  # returns list of vectors

# 4️⃣ Define cosine similarity function
def cosine_similarity(vec1, vec2):
    vec1, vec2 = np.array(vec1), np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# 5️⃣ Retrieve top-k most relevant documents manually
def retrieve_relevant_docs(query, top_k=3):
    query_embedding = embedder.embed_query(query)
    scores = [cosine_similarity(query_embedding, doc_emb) for doc_emb in doc_embeddings]
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [(doc_texts[i], scores[i]) for i in top_indices]

# 6️⃣ Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")  # or gemini-pro / openai model

# 7️⃣ Full RAG pipeline
def rag_pipeline(query):
    relevant_docs = retrieve_relevant_docs(query)
    context = "\n\n".join([doc for doc, _ in relevant_docs])
    prompt = f"Use the following context to answer:\n\n{context}\n\nQuestion: {query}"
    
    messages = [
        SystemMessage(content="You are a helpful AI assistant."),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    return response.content

# 8️⃣ Test
if __name__ == "__main__":
    query = "Summarise LangChain"
    answer = rag_pipeline(query)
    
    print("\n=== Query ===")
    print(query)
    print("\n=== Answer ===")
    print(answer)
