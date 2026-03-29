# LPU Execution Engine

A lightning-fast, terminal-based AI chat interface that simulates a minimalistic trading terminal.
Powered by Groq's Language Processing Units (LPU) and OpenRouter (for traditional GPU benchmarks), this tool gives you real-time inferences with deep latency/throughput diagnostics for AI models side-by-side.

## Features
- **Trading/Hacker Terminal UI:** Clean, borders-free green/red/white terminal layout powered by [Rich](https://github.com/Textualize/rich).
- **Execution Receipts:** After every API request, the console drops an execution ticket summarizing deep metrics like Time-to-First-Token (TTFT), Output Yield, Average Chunk Tick, and total Tokens-per-Second.
- **Hardware Benchmarks:** Submit a query to see sequential side-by-side speed metrics between an LPU response and a standard GPU fallback.  
- **Live Markdown Streaming:** See streaming tokens appear seamlessly in white-text just like physical ticker tape.

## Getting Started

1. Clone the repository down to your machine.
2. Ensure you have Python 3 installed.
3. Install the dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the root directory tracking your API Keys:
```env
GROQ_API_KEY=gsk_your_groq_api_key
OPENROUTER_API_KEY=sk-or-v1-your_openrouter_api_key
```

5. Run it! Have the terminal dynamically pull the environment variables like so:
```bash
set -a && source .env && set +a && python3 main.py
```

## Available Commands inside the Terminal / Engine
Type these in directly into the `>` prompt at any point.

- `/help` - Show the active command list.
- `/clear` - Flush the AI's short-term conversation context.
- `/speed` - Quick latency benchmark using an automatic system prompt.
- `/model <name>` - Switch between supported models (e.g. `llama-3.3-70b`, `mixtral-8x7b`).
- `/models` - Matrix display of all currently tracked asset identifiers.
- `/stats` - Open the Market Summary showing your session's Peak TOK/S, requests taken, and total usage.
- `/quit` - Close and end the interface.

---
_Built rapidly for Viking Hacks._
