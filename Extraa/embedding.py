from dotenv import load_dotenv
load_dotenv()

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
from langchain_community.vectorstores import DocArrayInMemorySearch

vstore=DocArrayInMemorySearch.from_texts(
    ["Arsalan is 22 year old", "Aman is a nickname of Arsalan"],
    embeddings
)
retreiver=vstore.as_retriever() 
# print(retreiver.get_relevant_documents("How old is Arsalan"))# it will give the documents related to the question

# we can create a runnable map 
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
from langchain_core.runnables import RunnableMap
from langchain_core.prompts import ChatPromptTemplate

template="You are a expert assistant answer the following question based on this context: {context}" \
"question :{question}"

prompt=ChatPromptTemplate.from_template(template)

chain=RunnableMap({
    "context":lambda x:retreiver.get_relevant_documents(x["question"]),
    "question":lambda x:x["question"]
})|prompt|model|StrOutputParser()

print(chain.invoke({"question":"What is age of Aman"}))



