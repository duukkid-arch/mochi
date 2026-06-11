"""
PocketSprite Step 1: First LangChain call (LangChain 1.x)
"""
import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage

load_dotenv(dotenv_path="C:/dev/photosense/.env")

llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"))

response = llm.invoke([HumanMessage(content="假装你是一只活泼的电子小精灵, 跟主人打个招呼")])
print("Sprite says:")
print(response.content)