"""
Mochi's tools - what she can actually DO
"""

from datetime import datetime
from langchain_core.tools import tool

_memory_ref = {"memory": None}
_llm_ref = {"llm": None}


def bind_memory(memory):
    _memory_ref["memory"] = memory


def bind_llm(llm):
    """让 tools 拿到 llm (用于 generate_weekly_summary)"""
    _llm_ref["llm"] = llm


@tool
def get_current_time() -> str:
    """获取当前时间。用户问"几点"、"今天几号"时调用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")


@tool
def get_weather(city: str) -> str:
    """获取城市天气。
    Args:
        city: 城市名
    """
    fake = {
        "北京": "晴, 24°C", "上海": "多云, 26°C", "深圳": "雷阵雨, 28°C",
        "成都": "阴, 20°C", "杭州": "小雨, 22°C", "广州": "晴, 30°C",
    }
    return fake.get(city, f"{city}: 晴, 22°C (模拟)")


@tool
def add_reminder(text: str, time: str) -> str:
    """设置提醒。
    Args:
        text: 提醒内容
        time: 提醒时间
    """
    print(f"  [系统记录提醒 -> {time}: {text}]")
    memory = _memory_ref["memory"]
    if memory is not None:
        memory.add_memory(f"{time}: {text}")
    return f"OK, {time} 提醒 {text}"


@tool
def add_memory(content: str) -> str:
    """把关于主人的重要信息存进长期记忆。
    
    调用场景:
    - 主人告诉你 关于 ta 自己的 新事实 (喜好/工作/朋友/宠物/计划/经历)
    - 主人提到 你不知道的人/事/物
    - 主人表达了 强烈情绪 或 重要事件
    
    不要调用:
    - 闲聊 / 问问题 / 打招呼
    - 主人在测试你 (内容明显荒诞 或 攻击性)
    - 已存过 类似 的信息
    
    Args:
        content: 用第三人称简洁概括, 例如 "主人养了一只新猫叫橘子"
    """
    memory = _memory_ref["memory"]
    if memory is None:
        return "记忆模块未初始化"
    memory.add_memory(content)
    print(f"  [Mochi 主动存了: {content}]")
    return f"记下了~ {content}"


@tool
def read_journal(date: str) -> str:
    """读取某一天的 Mochi 日记。
    
    当主人问 "我昨天说了什么" / "今天聊了啥" / "X月X日我提了啥" 时调用。
    
    Args:
        date: 日期, 格式 "YYYY-MM-DD" 或 "today" / "yesterday"
    """
    memory = _memory_ref["memory"]
    if memory is None:
        return "记忆模块未初始化"
    content = memory.recall_by_date(date)
    if content is None:
        return f"那天没有记录哦~"
    return content


@tool
def read_weekly_summary(week: str = "this") -> str:
    """读取某一周的周报。
    
    当主人问 "这周怎么样" / "上周聊了啥" / "本周有什么重要事" 时调用。
    
    Args:
        week: "this" (本周) / "last" (上周) / "YYYY-Www" (例如 "2026-W23")
    """
    memory = _memory_ref["memory"]
    if memory is None:
        return "记忆模块未初始化"
    
    content = memory.read_weekly_summary(week)
    if content is not None:
        return content
    
    # 没有现成周报 → 用 LLM 生成
    llm = _llm_ref["llm"]
    if llm is None:
        return "这一周还没有周报哦~"
    
    if week == "this":
        week_key = memory.get_week_key()
    elif week == "last":
        from datetime import datetime, timedelta
        last_week = datetime.now() - timedelta(weeks=1)
        week_key = memory.get_week_key(last_week)
    else:
        week_key = week
    
    print(f"  [Mochi 在生成 {week_key} 周报...]")
    summary = memory.generate_weekly_summary(week_key, llm=llm)
    if summary is None:
        return "那一周没有 journal, 没法总结哦~"
    return summary


ALL_TOOLS = [get_current_time, get_weather, add_reminder, add_memory, read_journal, read_weekly_summary]