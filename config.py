"""Settings for the chatbot. The values match the original notebook."""

import os

from dotenv import load_dotenv


load_dotenv()


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gemini-3.8-flash"


TRANSCRIPT_LANGUAGES = ["en"]


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4


MAX_HISTORY_TURNS = 3


def has_api_key() -> bool:
    """Return True if the Gemini API key is available."""
    return bool(os.getenv("GOOGLE_API_KEY"))
