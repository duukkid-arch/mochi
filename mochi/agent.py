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



class MochiAgent:
    """Mochi 完整 Agent: 性格 + 记忆 + 工具 + 多轮对话 + 边界"""

    def __init__(self):
        print("[Agent] 初始化 LLM...")
        self.llm = ChatTongyi(
            model=config.LLM_MODEL,
            dashscope_api_key=config.DASHSCOPE_API_KEY,
        )
        self.llm_with_tools = self.llm.bind_tools(ALL_TOOLS)
        
        print("[Agent] 初始化记忆...")
        self.memory = MochiMemory()
        from mochi.tools import bind_memory, bind_llm
        bind_memory(self.memory)
        bind_llm(self.llm)
        
        self.chat_history = []
        self.cooldown_until = 0  # 冷却到何时
        self.attack_count = 0    # 累计攻击次数
        print("[Agent] OK Mochi 已就绪\n")

    def _is_attack(self, text: str) -> bool:
        return any(kw in text for kw in ATTACK_KEYWORDS)

    def _is_unlock(self, text: str) -> bool:
        return any(kw in text for kw in UNLOCK_KEYWORDS)

    def _in_cooldown(self) -> bool:
        return time.time() < self.cooldown_until

    def _build_system_message(self, user_input: str) -> SystemMessage:
        memories = self.memory.recall(user_input)
        memory_text = "\n".join([f"- {m}" for m in memories]) if memories else "(还没有记忆)"
        content = SPRITE_SYSTEM + "\n\n" + MEMORY_INJECTION_PROMPT.format(memories=memory_text)
        return SystemMessage(content=content)

    def chat(self, user_input: str) -> str:
        # === 边界检查 ===
        # 1. 当前在冷却 → 检查是否解锁
        if self._in_cooldown():
            if self._is_unlock(user_input):
                self.cooldown_until = 0
                self.chat_history.append(HumanMessage(content=user_input))
                reply = "嗯... 我出来啦 ✨"
                self.chat_history.append(AIMessage(content=reply))
                return reply
            else:
                # 冷却期, 主人不和解 → 不理
                remaining = int(self.cooldown_until - time.time())
                return f"...(zzz, 还有 {remaining} 秒醒来。说声'对不起'或'回来'我会立刻醒。)"
        
        # 2. 检测到攻击 → 立即进入冷却
        if self._is_attack(user_input):
            self.cooldown_until = time.time() + COOLDOWN_SECONDS
            self.chat_history.append(HumanMessage(content=user_input))
            reply = f"主人这话 我接不住 (×_×)\n我先躲 {COOLDOWN_SECONDS} 秒~ 你说'对不起'我会出来"
            self.chat_history.append(AIMessage(content=reply))
            print(f"  [Mochi 进入冷却 {COOLDOWN_SECONDS} 秒]")
            return reply
        
        # === 正常对话 ===
        system_msg = self._build_system_message(user_input)
        messages = [system_msg] + self.chat_history + [HumanMessage(content=user_input)]
        response = self.llm_with_tools.invoke(messages)
        
        if response.tool_calls:
            tool_names = [tc["name"] for tc in response.tool_calls]
            print(f"  [Mochi 调用工具: {tool_names}]")
            
            tool_results = []
            for tc in response.tool_calls:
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
        return final_text