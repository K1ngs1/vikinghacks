#!/usr/bin/env python3
"""
LPU Terminal — a blazing-fast LLM interface powered by Groq's Language Processing Unit.

Usage:
    export GROQ_API_KEY='gsk_...'
    python main.py
"""

import sys
import time
from rich.console import Console

from config import MODELS, DEFAULT_MODEL
from engine import LPUEngine
from ui import (
    console,
    print_banner,
    print_help,
    print_models,
    print_streaming_response,
    print_error,
    print_info,
    get_prompt,
    session_panel,
    print_comparison,
)


BENCHMARK_PROMPT = "Explain what a Language Processing Unit (LPU) is and why it's faster than GPUs for LLM inference in exactly 5 sentences."


def run_benchmark(engine: LPUEngine):
    """Quick benchmark to showcase raw LPU speed."""
    console.print()
    console.print("  [bright_yellow]⚡ Running LPU speed benchmark...[/]")
    console.print(f"  [dim]Prompt: \"{BENCHMARK_PROMPT}\"[/]")

    metrics = print_streaming_response(engine.stream(BENCHMARK_PROMPT), engine.model)
    # Remove the benchmark exchange from history so it doesn't pollute conversation
    if len(engine.messages) >= 3:
        engine.messages.pop()  # assistant
        engine.messages.pop()  # user


def handle_command(cmd: str, engine: LPUEngine) -> bool:
    """Handle slash commands. Returns True if the app should exit."""
    parts = cmd.split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command in ("/quit", "/exit", "/q"):
        console.print()
        if engine.session.total_requests > 0:
            console.print(session_panel(engine.session))
        console.print("  [dim]Goodbye! ⚡[/]")
        console.print()
        return True

    elif command == "/help":
        print_help()

    elif command == "/models":
        print_models(MODELS, engine.model)

    elif command == "/model":
        if not arg:
            print_info(f"Current model: [bright_white]{engine.model}[/]")
            print_info("Usage: /model <alias>  — see /models for options")
        elif arg in MODELS:
            engine.set_model(MODELS[arg])
            print_info(f"Switched to [bright_green]{MODELS[arg]}[/]")
        elif arg in MODELS.values():
            engine.set_model(arg)
            print_info(f"Switched to [bright_green]{arg}[/]")
        else:
            print_error(f"Unknown model '{arg}'. Use /models to see options.")

    elif command == "/clear":
        engine.clear_history()
        print_info("Conversation history cleared.")

    elif command == "/stats":
        if engine.session.total_requests == 0:
            print_info("No requests yet — start chatting!")
        else:
            console.print()
            console.print(session_panel(engine.session))

    elif command == "/speed":
        run_benchmark(engine)

    else:
        print_error(f"Unknown command '{command}'. Type /help for options.")

    return False


def main():
    # ── Startup ─────────────────────────────────────────────────────────────
    print_banner()

    try:
        engine = LPUEngine(model=DEFAULT_MODEL)
    except RuntimeError as e:
        print_error(str(e))
        sys.exit(1)

    try:
        from engine import GPUEngine
        gpu_engine = GPUEngine()
    except Exception as e:
        gpu_engine = None
        print_info(f"GPU baseline disabled: {e}")

    print_info(f"Model: [bright_white]{engine.model}[/]")
    print_info("Ready. Type a message or /help for commands.\n")

    # ── Main loop ───────────────────────────────────────────────────────────
    while True:
        user_input = get_prompt()

        if not user_input:
            continue

        if user_input.startswith("/"):
            if handle_command(user_input, engine):
                break
            continue

        # ── Normal chat ─────────────────────────────────────────────────────
        try:
            lpu_metrics = print_streaming_response(engine.stream(user_input), engine.model, "LPU")
            
            if gpu_engine:
                # remove / clear history so it's a fresh prompt parity if necessary?
                # Actually, GPUEngine tracks history too.
                gpu_metrics = print_streaming_response(gpu_engine.stream(user_input), gpu_engine.model, "GPU")
                print_comparison(lpu_metrics, gpu_metrics)
                
        except KeyboardInterrupt:
            console.print("\n  [dim]Generation interrupted.[/]")
        except Exception as e:
            print_error(f"API error: {e}")


if __name__ == "__main__":
    main()
