"""Settings from .env plus the rule constants every layer shares."""
import os
from dotenv import load_dotenv

load_dotenv()


def _num(name, default, cast=float):
    return cast(os.getenv(name) or default)


DATABASE_URL = os.environ["DATABASE_URL"]
JWT_SECRET = os.getenv("JWT_SECRET", "")

# AI providers (OpenAI-compatible endpoints). Model ids live in .env only.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = 768
LLM_TIMEOUT = _num("LLM_TIMEOUT", 8)          # seconds per call; chain is Groq -> Gemini -> guided mode
EMBED_QUERY_TIMEOUT = _num("EMBED_QUERY_TIMEOUT", 2)
PORT = _num("PORT", 8000, int)
SELF_MCP_URL = os.getenv("SELF_MCP_URL", f"http://127.0.0.1:{PORT}/mcp")  # Genie calls its own MCP server
# Browser origins allowed to call /mcp (Origin check). Requests without an Origin header (CLI clients) pass.
ALLOWED_ORIGINS = [o for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o] + [
    "http://localhost:*", "http://127.0.0.1:*"]
ALLOW_ABLATION = os.getenv("ALLOW_ABLATION") == "1"  # lets the eval runner disable Genie-side guardrails
# List prices, USD per 1M tokens (input, output), for the eval cost report (free tiers bill $0).
# Groq gpt-oss-120b $0.15/$0.60 and Gemini 3.5 Flash-Lite $0.30/$2.50 as listed Dec 2026; check before relying on them.
PRICES = {"openai/gpt-oss-120b": (0.15, 0.60), "gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.5-flash": (0.30, 2.50),
          "gemini-embedding-001": (0.15, 0.0)}

# Rules
CONFIRMATION_TTL_SECONDS = _num("CONFIRMATION_TTL_SECONDS", 300, int)
HIGH_VALUE_THRESHOLD_INR = _num("HIGH_VALUE_THRESHOLD_INR", 2000, int)
RIDER_SPEED_KMPH = _num("RIDER_SPEED_KMPH", 25)
ROAD_FACTOR = _num("ROAD_FACTOR", 1.35)
HANDOFF_MINUTES = _num("HANDOFF_MINUTES", 3)
SIM_SPEED = _num("SIM_SPEED", 1)
QTY_CAP = 25
MAX_RESULTS = 8
MAX_PER_RESTAURANT = 2
RRF_K = 60
DIET_ORDER = ["nonveg", "eggetarian", "veg", "jain"]  # least to most strict
ALLERGENS = ["dairy", "gluten", "soy", "peanut", "tree_nut", "egg", "shellfish"]
CANCELLABLE = ("PLACED", "ACCEPTED")
