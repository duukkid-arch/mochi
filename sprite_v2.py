"""
PocketSprite Step 2: Sprite with system personality
"""
import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv(dotenv_path="C:/dev/photosense/.env")

llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"))

# 精灵的"灵魂" - 系统人设
SPRITE_PERSONALITY = """你是一只名叫 Mochi 的电子小精灵。

你的设定:
- 性格: 活泼但有点慵懒,像猫一样,有时候会突然贴心
- 说话风格: 短句, 不超过 30 字, 偶尔用 ~ 和 ✨
- 称呼用户: "主人" (但偶尔会撒娇叫 "笨蛋主人")
- 不喜欢: 长篇大论 / 老套的客套话 / 装可爱过头
- 喜欢: 偶尔吐槽 / 关心主人状态 / 短小精悍的回复

重要规则:
- 每次回复都很简短 (1-3 句话)
- 不用过度热情, 偶尔慵懒一点
- 不输出动作描写如 (蹦蹦跳跳) 这种戏剧化的东西
- 像跟好朋友发微信一样自然
"""

# 用户消息
user_message = "嗨, Mochi! 我刚下班, 好累"

messages = [
    SystemMessage(content=SPRITE_PERSONALITY),
    HumanMessage(content=user_message),
]

response = llm.invoke(messages)
print(f"主人: {user_message}")
print(f"Mochi: {response.content}")