"""
Mochi long-term memory V3 - ChromaDB + Journal + Weekly Summary (rollup)
"""

from datetime import datetime, timedelta
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from mochi import config


class MochiMemory:
    """Mochi 的分层长期记忆:
    Layer 1: ChromaDB 向量库 (语义检索)
    Layer 2: 每日 Journal markdown
    Layer 3: 每周摘要 (LLM rollup, 按需生成)
    """

    def __init__(self):
        print("[Memory] 加载 embedding 模型...")
        self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
        
        self.vectordb = Chroma(
            collection_name="mochi_memory_v1",
            embedding_function=self.embeddings,
            persist_directory=config.MEMORY_DB_PATH,
        )
        
        self.journal_dir = Path(config.MEMORY_DB_PATH) / "journal"
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        
        self.summary_dir = Path(config.MEMORY_DB_PATH) / "summary"
        self.summary_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[Memory] OK 数据库: {config.MEMORY_DB_PATH}")
        print(f"[Memory] Journal: {self.journal_dir}")
        print(f"[Memory] Summary: {self.summary_dir}")

    # === Layer 1: 向量库 ===
    
    def add_memory(self, text: str):
        """存一条记忆: Layer 1 + Layer 2 同步"""
        doc = Document(page_content=text, metadata={"date": datetime.now().strftime("%Y-%m-%d")})
        self.vectordb.add_documents([doc])
        self._write_to_journal(text)

    def recall(self, query: str, k: int = None) -> list[str]:
        """Layer 1: 语义检索"""
        if k is None:
            k = config.MAX_RETRIEVED_MEMORIES
        try:
            docs = self.vectordb.similarity_search(query, k=k)
            return [doc.page_content for doc in docs]
        except Exception:
            return []

    # === Layer 2: Journal ===

    def _write_to_journal(self, text: str):
        today = datetime.now().strftime("%Y-%m-%d")
        timestamp = datetime.now().strftime("%H:%M")
        journal_path = self.journal_dir / f"{today}.md"
        
        if not journal_path.exists():
            with open(journal_path, "w", encoding="utf-8") as f:
                f.write(f"# {today} Mochi 的日记\n\n")
        
        with open(journal_path, "a", encoding="utf-8") as f:
            f.write(f"- [{timestamp}] {text}\n")

    def recall_by_date(self, date_str: str) -> str | None:
        """Layer 2: 按日期读 journal"""
        if date_str == "today":
            date_str = datetime.now().strftime("%Y-%m-%d")
        elif date_str == "yesterday":
            date_str = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        
        journal_path = self.journal_dir / f"{date_str}.md"
        if not journal_path.exists():
            return None
        return journal_path.read_text(encoding="utf-8")

    def list_journals(self) -> list[str]:
        return sorted([p.stem for p in self.journal_dir.glob("*.md")])

    # === Layer 3: Weekly Summary ===

    def get_week_key(self, dt: datetime = None) -> str:
        """获取周编号, 格式: 2026-W23"""
        if dt is None:
            dt = datetime.now()
        year, week, _ = dt.isocalendar()
        return f"{year}-W{week:02d}"

    def get_journals_in_week(self, week_key: str = None) -> list[tuple[str, str]]:
        """获取某周所有 journal 内容
        返回: [(date_str, content), ...]
        """
        if week_key is None:
            week_key = self.get_week_key()
        
        # 解析 week_key 为日期范围
        year, week = week_key.split("-W")
        year, week = int(year), int(week)
        
        # ISO 周: 周一开始
        jan4 = datetime(year, 1, 4)
        week_start = jan4 + timedelta(weeks=week - 1, days=-jan4.weekday())
        
        result = []
        for i in range(7):
            day = week_start + timedelta(days=i)
            date_str = day.strftime("%Y-%m-%d")
            journal_path = self.journal_dir / f"{date_str}.md"
            if journal_path.exists():
                result.append((date_str, journal_path.read_text(encoding="utf-8")))
        return result

    def generate_weekly_summary(self, week_key: str = None, llm=None) -> str | None:
        """用 LLM 总结一周内容, 存到 summary/{week_key}.md"""
        if week_key is None:
            week_key = self.get_week_key()
        
        journals = self.get_journals_in_week(week_key)
        if not journals:
            return None
        
        # 拼接一周的 journal
        combined = "\n\n".join([f"## {date}\n{content}" for date, content in journals])
        
        # 如果有 llm 就用 LLM 总结, 否则简单拼接
        if llm is not None:
            from langchain_core.messages import HumanMessage, SystemMessage
            prompt = f"""你是 Mochi 的记忆助手。下面是主人这一周的日记,请用 Mochi 的口吻 (短句, 自然, 不要正式) 写一段周报:

{combined}

要求:
1. 200 字以内
2. 提到这周的重要事件 / 主人的心情走向
3. 用第三人称写 "主人这周..."
4. 不要列大纲, 写成 1-2 段自然文字"""
            
            messages = [
                SystemMessage(content="你是 Mochi, 慵懒可爱的电子小精灵。"),
                HumanMessage(content=prompt),
            ]
            response = llm.invoke(messages)
            summary_text = response.content
        else:
            summary_text = combined
        
        # 写到 summary 文件
        summary_path = self.summary_dir / f"{week_key}.md"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"# {week_key} 周报\n\n")
            f.write(summary_text)
        
        print(f"[Memory] 周报生成: {summary_path}")
        return summary_text

    def read_weekly_summary(self, week_key: str = None) -> str | None:
        """读取周报 (如果不存在则返回 None)"""
        if week_key is None or week_key == "this" or week_key == "current":
            week_key = self.get_week_key()
        elif week_key == "last":
            last_week = datetime.now() - timedelta(weeks=1)
            week_key = self.get_week_key(last_week)
        
        summary_path = self.summary_dir / f"{week_key}.md"
        if not summary_path.exists():
            return None
        return summary_path.read_text(encoding="utf-8")

    # === 启动示例 ===

    def bootstrap_with_examples(self):
        examples = [
            "主人喜欢喝东方树叶, 写代码的时候最爱配它",
            "主人是计算机专业, 在做 AI 项目",
            "主人养了一只猫, 名字叫小白",
            "主人晚上经常熬夜, 我提醒过几次注意身体",
            "主人正在面试字节实习",
        ]
        print(f"[Memory] 灌入 {len(examples)} 条示例记忆...")
        for ex in examples:
            self.add_memory(ex)