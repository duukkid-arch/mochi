"""
PocketSprite Step 5: Long-term memory with ChromaDB + Local Embeddings
Using hf-mirror.com to bypass HuggingFace access issues in China.
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

load_dotenv(dotenv_path="C:/dev/photosense/.env")

# === 1. 准备本地 embedding 模型 ===
print("加载本地 embedding 模型 (首次会从 hf-mirror 下载 ~100MB)...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
print("  OK 模型加载完成")

# === 2. 创建/加载向量数据库 ===
vectordb = Chroma(
    collection_name="mochi_memory",
    embedding_function=embeddings,
    persist_directory="./mochi_db",
)

# === 3. 存入过去的记忆 ===
past_memories = [
    "主人喜欢喝东方树叶, 写代码的时候最爱配它",
    "主人是计算机专业, 在做 AI 项目",
    "主人养了一只猫, 名字叫小白",
    "主人最近在准备 GRE 考试",
    "主人有个朋友叫小李, 经常一起讨论技术",
    "主人晚上经常熬夜, 我提醒过几次注意身体",
    "主人不喜欢吃香菜, 但喜欢吃辣",
    "主人正在面试字节实习",
]

print(f"\n[1/3] 存 {len(past_memories)} 条记忆 到向量库...")
documents = [Document(page_content=mem) for mem in past_memories]
vectordb.add_documents(documents)
print("  OK 记忆已存储")

# === 4. 测试: 给一个新输入, 查相关记忆 ===
print(f"\n[2/3] 模拟主人发新消息, 查相关记忆...")

new_user_messages = [
    "推荐我点什么喝的呀",
    "我的猫今天怎么样了",
    "我有点焦虑工作",
    "今晚要不要点外卖",
]

for msg in new_user_messages:
    print(f"\n  主人: {msg}")
    relevant = vectordb.similarity_search(msg, k=2)
    print(f"  Memory 找到相关记忆:")
    for i, doc in enumerate(relevant, 1):
        print(f"     {i}. {doc.page_content}")

# === 5. 用记忆生成 Mochi 回复 ===
print(f"\n[3/3] Mochi 根据记忆回复...")

llm = ChatTongyi(model="qwen-turbo", dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"))

SPRITE_WITH_MEMORY = """你是 Mochi, 慵懒可爱的电子小精灵, 跟主人是老朋友了。

性格: 短句 (1-2 句), 用 ~ 和 ✨, 像猫一样慵懒。

== 关于主人的记忆 ==
{memory}

请基于这些记忆, 回复主人的话, 自然提及相关内容。
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SPRITE_WITH_MEMORY),
    ("human", "{user_input}"),
])

test_msg = "推荐我点什么喝的呀"
print(f"\n主人: {test_msg}")

relevant = vectordb.similarity_search(test_msg, k=2)
memory_text = "\n".join([f"- {doc.page_content}" for doc in relevant])
print(f"(Mochi 想起):\n{memory_text}")

chain = prompt | llm
response = chain.invoke({"memory": memory_text, "user_input": test_msg})
print(f"\nMochi: {response.content}")