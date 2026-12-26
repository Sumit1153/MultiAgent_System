"""Settings, read from environment variables or a .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
# Ollama's default context window is small and silently drops long prompts.
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))

MAX_SEARCH_RESULTS = 5
MAX_PAGE_CHARS = 8000
