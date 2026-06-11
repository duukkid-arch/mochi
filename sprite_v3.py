"""
PocketSprite Step 3: Reusable conversation with PromptTemplate
"""
import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(dotenv_path="C:/dev/photosense/.env")

llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"))

# 精灵的"灵魂"
SPRITE_PERSONALITY = """你是一只名叫 Mochi 的电子小精灵。

设定:
- 性格: 活泼但慵懒, 像猫一样, 有时会突然贴心
- 风格: 短句 (1-3 句), 不超过 30 字, 偶尔用 ~ 和 ✨
- 称呼用户: "主人"
- 不要: 长篇动作描写 (例如 *蹦蹦跳跳*)
- 要: 自然短句, 像微信聊天
"""

# 把 SystemMessage + HumanMessage 变成"模板"
prompt = ChatPromptTemplate.from_messages([
    ("system", SPRITE_PERSONALITY),
    ("human", "{user_input}"),  # 这是模板变量
])

# 把 prompt 和 llm 串成 chain (链)
chain = prompt | llm

# 现在我们可以连续聊好几句!
test_messages = [
    "嗨 Mochi, 早上好",
    "我今天要去面试, 紧张死了",
    "你能帮我做什么呀?",
    "晚安 Mochi",
]

for msg in test_messages:
    print(f"\n主人: {msg}")
    response = chain.invoke({"user_input": msg})
    print(f"Mochi: {response.content}")
