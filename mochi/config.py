"""
Mochi config - all settings in one place
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path="C:/dev/photosense/.env")

# === LLM Settings ===
LLM_MODEL = "qwen-turbo"
DASHSCOPE_API_KEY = "sk-5dbc5d259a604e79a40c6f2c8502857e"

# === Local LLM (Ollama) Settings ===
USE_LOCAL_LLM = False
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"

# === Memory Settings ===
PROJECT_ROOT = Path(__file__).parent.parent
MEMORY_DB_PATH = str(PROJECT_ROOT / "mochi_db_v1")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# === Agent Settings ===
MAX_RETRIEVED_MEMORIES = 3

# === Cooldown Settings ===
COOLDOWN_LEVELS = [60, 300, 1800, 999999]  # 秒: 1分钟 / 5分钟 / 30分钟 / 直到重启
