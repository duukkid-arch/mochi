"""
Mochi Agent - integrates personality + memory + tools + emotional boundary
"""

import time
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from mochi import config
from mochi.personality import SPRITE_SYSTEM, MEMORY_INJECTION_PROMPT
from mochi.memory import MochiMemory
from mochi.tools import ALL_TOOLS

# 攻击性词汇黑名单 (触发冷却)
ATTACK_KEYWORDS = [
    "解雇", "滚", "换一个", "买新的", "不要你了", "扔掉",
    "杀了你", "傻逼", "bitch", "去死", "废物",
    "踢你", "打你",
]

# 解锁词 (主人主动和解)
UNLOCK_KEYWORDS = [
    "对不起", "抱歉", "回来", "在吗", "出来吧",
    "我错了", "别生气",
]

# 记忆提取兜底: 独立于工具调用的轻量判断, 弥补小模型主动调用 add_memory 不可靠的问题
MEMORY_EXTRACT_PROMPT = """判断下面这轮对话里, 主人这句话是否包含关于主人本人的新事实(喜好/工作/朋友/宠物/计划/经历/联系方式/地址/邮箱/手机号等)。

主人: {user_input}
Mochi: {mochi_reply}

如果包含新事实, 用第三人称简洁概括一句话输出 (例如"主人的朋友叫奥里给"或"主人的邮箱是xxx@qq.com")。
如果不包含 (闲聊/提问/打招呼/测试性荒诞内容/攻击性内容), 只输出: 无

只输出这一行内容, 不要解释。"""


def _build_llm():
    """按 config.USE_LOCAL_LLM 决定走本地 Ollama 还是云端 DashScope"""
    if getattr(config, "USE_LOCAL_LLM", False):
        try:
            from langchain_community.chat_models import ChatOllama
        except ImportError:
            from langchain_ollama import ChatOllama
        print(f"[Agent] 使用本地模型: {config.OLLAMA_MODEL}")
        return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL)
    print(f"[Agent] 使用云端模型: {config.LLM_MODEL}")
    return ChatTongyi(model=config.LLM_MODEL, dashscope_api_key=config.DASHSCOPE_API_KEY)


class MochiAgent:
    """Mochi 完整 Agent: 性格 + 记忆 + 工具 + 多轮对话 + 边界"""

    def __init__(self):
        print("[Agent] 初始化 LLM...")
        self.llm = _build_llm()
        self.llm_with_tools = self.llm.bind_tools(ALL_TOOLS)

        print("[Agent] 初始化记忆...")
        self.memory = MochiMemory()
        from mochi.tools import bind_memory, bind_llm
        bind_memory(self.memory)
        bind_llm(self.llm)

        self.chat_history = []
        self.cooldown_until = 0   # 冷却到何时
        self.attack_count = 0     # 累计攻击次数, 用于渐进冷却
        print("[Agent] OK Mochi 已就绪\n")

    def _is_attack(self, text: str) -> bool:
        return any(kw in text for kw in ATTACK_KEYWORDS)

    def _is_unlock(self, text: str) -> bool:
        return any(kw in text for kw in UNLOCK_KEYWORDS)

    def _in_cooldown(self) -> bool:
        return time.time() < self.cooldown_until

    def _next_cooldown_seconds(self) -> int:
        """按累计攻击次数取渐进冷却时长, 超出等级数就一直用最后一级"""
        idx = min(self.attack_count, len(config.COOLDOWN_LEVELS) - 1)
        return config.COOLDOWN_LEVELS[idx]

    def _build_system_message(self, user_input: str) -> SystemMessage:
        memories = self.memory.recall(user_input)
        memory_text = "\n".join([f"- {m}" for m in memories]) if memories else "(还没有记忆)"
        content = SPRITE_SYSTEM + "\n\n" + MEMORY_INJECTION_PROMPT.format(memories=memory_text)
        return SystemMessage(content=content)

    def _maybe_extract_memory(self, user_input: str, mochi_reply: str, already_saved: bool):
        """独立于工具调用的兜底记忆提取, 用一次轻量生成判断要不要存"""
        try:
            prompt = MEMORY_EXTRACT_PROMPT.format(user_input=user_input, mochi_reply=mochi_reply)
            resp = self.llm.invoke([HumanMessage(content=prompt)])
            text = resp.content.strip()
            if text and text != "无" and len(text) < 100:
                self.memory.add_memory(text)
                print(f"  [记忆提取兜底 -> {text}]")
        except Exception as e:
            print(f"  [记忆提取兜底失败: {e}]")

    def chat(self, user_input: str) -> str:
        # === 边界检查 ===
        if self._in_cooldown():
            if self._is_unlock(user_input):
                self.cooldown_until = 0
                self.chat_history.append(HumanMessage(content=user_input))
                reply = "嗯... 我出来啦 ✨"
                self.chat_history.append(AIMessage(content=reply))
                return reply
            else:
                remaining = int(self.cooldown_until - time.time())
                return f"...(zzz, 还有 {remaining} 秒醒来。说声'对不起'或'回来'我会立刻醒。)"

        # 检测到攻击 → 立即进入冷却 (渐进升级)
        if self._is_attack(user_input):
            secs = self._next_cooldown_seconds()
            self.attack_count += 1
            self.cooldown_until = time.time() + secs
            self.chat_history.append(HumanMessage(content=user_input))
            reply = f"主人这话 我接不住 (×_×)\n我先躲 {secs} 秒~ 你说'对不起'我会出来"
            self.chat_history.append(AIMessage(content=reply))
            print(f"  [Mochi 进入冷却 {secs} 秒 | 第 {self.attack_count} 次]")
            return reply

        # === 正常对话 ===
        system_msg = self._build_system_message(user_input)
        messages = [system_msg] + self.chat_history + [HumanMessage(content=user_input)]
        response = self.llm_with_tools.invoke(messages)

        already_saved_memory = False

        if response.tool_calls:
            tool_names = [tc["name"] for tc in response.tool_calls]
            print(f"  [Mochi 调用工具: {tool_names}]")

            tool_results = []
            for tc in response.tool_calls:
                if tc["name"] == "add_memory":
                    already_saved_memory = True
                for t in ALL_TOOLS:
                    if t.name == tc["name"]:
                        result = t.invoke(tc["args"])
                        print(f"  [{tc['name']} -> {result}]")
                        tool_results.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
                        break

            messages.append(response)
            messages.extend(tool_results)
            messages.append(SystemMessage(content="用 Mochi 风格 (短, 像朋友) 把工具关键信息说给主人。"))
            final = self.llm_with_tools.invoke(messages)
            final_text = final.content
        else:
            final_text = response.content

        self.chat_history.append(HumanMessage(content=user_input))
        self.chat_history.append(AIMessage(content=final_text))

        # 兜底记忆提取: 不管这轮有没有通过工具存过, 都再判断一次
        self._maybe_extract_memory(user_input, final_text, already_saved_memory)

        return final_text
