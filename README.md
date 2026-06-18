# Mochi V1.0 — LLM Agent 电子精灵

> 基于 LangChain + ChromaDB 的模块化 AI Agent,实现长期记忆、工具调用、分层时间记忆、情绪边界感。

灵感来源:[Akashic Agent](https://github.com/kachofugetsu09/akashic-agent)(三链路设计理念)+ Stanford 2023 Generative Agents 论文。**代码层 100% 独立实现**,应用场景从陪伴型伴侣重新设计为电子精灵伙伴。

---

## ✨ 核心能力

- **🧠 分层时间记忆**:ChromaDB 语义检索 + 每日 Journal + LLM 自动生成周报
- **🛠 工具调用**:Mochi 自主决定调用 `add_memory` / `read_journal` / `read_weekly_summary` / `get_time` / `get_weather` / `add_reminder`
- **💛 个性化对话**:5 种心情模式 (元气/慵懒/关心/调皮/边界),解决"客服话术化"
- **🛡 情绪边界**:被攻击 → 真退出对话 (渐进冷却 60s/5min/30min/永久),不卑微道歉
- **📝 严格记忆规则**:LLM 不编造未存在的事实
- **🔁 多轮对话连贯**:基于 LangChain 1.x 的 `MessagesPlaceholder` 实现

---

## 🏗️ 架构
mochi/

├── init.py

├── config.py           # 配置 (LLM / 数据库 / 冷却)

├── personality.py      # Mochi 人设 prompt

├── memory.py           # 分层记忆 (向量库 + Journal + Summary)

├── tools.py            # 工具集 (6 个工具)

├── agent.py            # 核心 Agent (整合 LLM + Memory + Tools + Cooldown)

└── main.py             # CLI 入口
mochi_db_v1/

├── chroma.sqlite3      # ChromaDB 向量库

├── journal/

│   └── YYYY-MM-DD.md   # 每日日记

└── summary/

└── YYYY-Www.md     # 每周周报 (LLM 自动生成)
### 三层记忆设计

| 层级 | 存储 | 用途 | 检索方式 |
|------|------|------|----------|
| Layer 1 | ChromaDB | 语义检索 | embedding 相似度 |
| Layer 2 | Journal markdown | 按日期回忆 | `read_journal(date)` |
| Layer 3 | Weekly Summary | 长期回顾 | LLM 自动 rollup |

---

## 🚀 快速开始

### 1. 环境

```bash
conda create -n mochi python=3.10
conda activate mochi
pip install langchain langchain-community langchain-chroma sentence-transformers dashscope python-dotenv
```

### 2. 配置 API Key

新建 `.env` 文件:
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxx
(去阿里云通义 dashscope 申请,前 100 万 token 免费)

### 3. 跑

```bash
python -m mochi.main
```

首次启动选 `y` 灌入示例记忆,然后开聊:
主人: 你好 Mochi

Mochi: 主人来啦~ 想我了没
主人: 我下周一要面试字节

[Mochi 主动存了: 主人下周一面试字节]

Mochi: 加油呀~ 字节稳的 ✨
主人: 我这周怎么样

[Mochi 调用工具: ['read_weekly_summary']]

[Mochi 在生成 2026-W25 周报...]

Mochi: 这周你忙坏了,一边做 AI 项目一边准备面试...
---

## 🎭 5 种心情模式

| 模式 | 触发场景 | 示例 |
|------|----------|------|
| 元气 | 主人开心 | "主人来啦~ 想我了没" |
| 慵懒 | 随意闲聊 | "嗯... 在的 zzz" |
| 关心 | 主人累/不开心 | "唔, 累了哇... 抱抱" |
| 调皮 | 主人开玩笑 | "切, 主人才不行" |
| 边界 | 主人骂你 | "好嘞~ 我安静会儿" |

---

## 🛡 边界机制

被攻击 → 真退出对话,不再回应,直到主人说"对不起"才出来:
主人: 你被解雇了

[Mochi 进入冷却 60 秒 (第 1 次)]

Mochi: 主人这话 我接不住 (×_×) 我先躲 60 秒~
主人: 滚

Mochi: ...(zzz, 还有 55 秒醒来。说声'对不起'或'回来'我会立刻醒。)
主人: 对不起

Mochi: 嗯... 我出来啦 ✨
冷却时长**渐进升级**:60s → 5min → 30min → 永久(本次会话)。

---

## 🔧 工具列表

| 工具 | 功能 |
|------|------|
| `get_current_time` | 获取当前时间 |
| `get_weather(city)` | 获取天气 (mock 数据,可接和风 API) |
| `add_reminder(text, time)` | 设置提醒 |
| `add_memory(content)` | Mochi 主动把新事实存进长期记忆 |
| `read_journal(date)` | 按日期读取 Mochi 日记 |
| `read_weekly_summary(week)` | 读取/生成周报 |

---

## 🧪 技术栈

- **Python 3.10**
- **LangChain 1.3.7** (LLM 编排)
- **LangChain Community** (ChatTongyi)
- **ChromaDB** (向量数据库)
- **sentence-transformers** (paraphrase-multilingual-MiniLM-L12-v2, 384 维)
- **Qwen-Turbo** (主 LLM,阿里通义)

---

## 🙏 致谢

本项目借鉴了以下设计理念(代码完全独立实现):

- [Akashic Agent](https://github.com/kachofugetsu09/akashic-agent) - 三链路架构思想
- [Generative Agents (Stanford, 2023)](https://arxiv.org/abs/2304.03442) - 长期记忆 + 反思设计

---

## 📄 LICENSE

MIT