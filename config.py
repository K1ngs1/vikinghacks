import os

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# Available Groq LPU models (fastest first)
MODELS = {
    "llama-3.3-70b":  "llama-3.3-70b-versatile",
    "llama-3.1-8b":   "llama-3.1-8b-instant",
    "mixtral-8x7b":   "mixtral-8x7b-32768",
    "gemma2-9b":      "gemma2-9b-it",
}

DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 2048
TEMPERATURE = 0.7

GPU_MODEL = "meta-llama/llama-3.3-70b-instruct"
