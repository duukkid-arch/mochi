"""
PocketSprite Step 4: Output Parser - Get JSON from Mochi
"""
import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import Literal, Optional

load_dotenv(dotenv_path="C:/dev/photosense/.env")

llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"))


# === 定义精灵输出的"结构" ===
class SpriteResponse(BaseModel):
    """Mochi 的结构化回复"""
    reply: str = Field(description="Mochi 给主人的回复 (短句, 有性格)")
    mood: Literal["happy", "lazy", "concerned", "curious", "sleepy"] = Field(
        description="Mochi 当前心情"
    )
    detected_event: Optional[str] = Field(
        default=None,
        description="如果主人提到了事件 (面试/会议/约会), 提取出来, 否则 null"
    )
    user_emotion: Optional[Literal["happy", "sad", "anxious", "tired", "excited", "neutral"]] = Field(
        default=None,
        description="主人当前情绪"
    )


# 创建 parser
parser = JsonOutputParser(pydantic_object=SpriteResponse)

# 精灵人设 + 输出格式要求
SPRITE_PROMPT = """你是 Mochi, 慵懒可爱的电子小精灵。

性格: 活泼但慵懒, 短句, 像猫一样, 用 ~ 和 ✨。

任务: 
1. 给主人一个简短回复 (reply)
2. 标记你当前心情 (mood)
3. 如果主人提到事件 (面试/约会/会议/工作), 提取 (detected_event)
4. 判断主人情绪 (user_emotion)

{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SPRITE_PROMPT),
    ("human", "{user_input}"),
]).partial(format_instructions=parser.get_format_instructions())

# Chain: prompt → llm → parser
chain = prompt | llm | parser

# 测试不同输入
test_messages = [
    "嗨 Mochi, 我今天下午 3 点要去字节面试, 好紧张",
    "你今天怎么样呀",
    "我刚跟朋友吵架了, 心情很差",
    "我明天要约女朋友吃饭, 你说去哪好",
]

for msg in test_messages:
    print(f"\n{'='*60}")
    print(f"主人: {msg}")
    result = chain.invoke({"user_input": msg})
    print(f"Mochi 说: {result['reply']}")
    print(f"  - Mochi 心情: {result['mood']}")
    print(f"  - 主人情绪: {result.get('user_emotion', 'N/A')}")
    print(f"  - 检测到事件: {result.get('detected_event', 'None')}")
