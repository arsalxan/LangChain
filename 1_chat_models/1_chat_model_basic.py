# Chat Model Documents: https://python.langchain.com/v0.2/docs/integrations/chat/
# OpenAI Chat Model Documents: https://python.langchain.com/v0.2/docs/integrations/chat/openai/

from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env
load_dotenv()

# Create a ChatOpenAI model
# model = ChatOpenAI(model="gpt-4o")
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# Invoke the model with a message
result = model.invoke("Tell me all about Langchain and create bullet points notes")
# print("Full result:")
# with open("langChainIntro.txt","w") as f:
#     f.write(str(result.content))
# print(result)
# print("Content only:")
print(result.content)
