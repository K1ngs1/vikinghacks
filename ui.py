"""Minimalistic Rich-powered terminal UI for the LPU inference system."""

import sys
import time
from rich.console import Console
from rich.table import Table
from rich.text import Text

from engine import SpeedMetrics, SessionStats

console = Console()

def print_banner():
    """Minimalistic startup banner."""
    console.print("  [dim white]Type /help for operations[/]")
    console.print()


def metrics_panel(m: SpeedMetrics, model: str) -> Table:
    """Build a minimalistic speed-metrics table without borders."""
    table = Table(show_header=False, box=None, padding=(0, 2), expand=False)
    # Keys in red, values in white
    table.add_column("key", style="red")
    table.add_column("val", style="white", justify="right")

    table.add_row("ASSET/MODEL:",           f"{model}")
    table.add_row("TTFT (LATENCY):",        f"{m.time_to_first_token*1000:.1f} MS")
    table.add_row("EXECUTION TIME:",        f"{m.total_time:.3f} S")
    table.add_row("OUTPUT YIELD:",          f"{m.completion_tokens:,}")
    table.add_row("THROUGHPUT:",            f"{m.tokens_per_second:.1f} TOK/S")
    table.add_row("AVG CHUNK TICK:",        f"{m.avg_chunk_latency_ms:.2f} MS")
    table.add_row("TOTAL VOL (TOKENS):",    f"{m.total_tokens:,}")

    return table


def session_panel(s: SessionStats) -> Text:
    """Minimalistic session summary."""
    parts = [
        f"[red]REQ:[/] [white]{s.total_requests}[/]",
        f"[red]VOL:[/] [white]{s.total_prompt_tokens + s.total_completion_tokens:,}[/]",
        f"[red]AVG:[/] [white]{s.avg_tok_per_sec:.1f} TOK/S[/]",
        f"[red]PEAK:[/] [white]{s.peak_tok_per_sec:.1f} TOK/S[/]",
        f"[red]UPTIME:[/] [white]{s.total_time:.2f}S[/]",
    ]
    
    text = Text.from_markup("  " + "  |  ".join(parts))
    return text


def print_streaming_response(stream_gen, model: str, engine_name: str = "LPU"):
    """Print tokens as they arrive, returning metrics."""
    latest_metrics = None
    
    console.print()
    console.print(f"  [bold red]{engine_name}[/] [bold white]>[/] ", end="")

    for delta, metrics in stream_gen:
        if delta:
            console.print(delta, end="", style="white", highlight=False)
        latest_metrics = metrics

    console.print()  # newline after streaming
    console.print()

    if latest_metrics:
        # Render the table slightly indented
        padded_table = Table.grid()
        padded_table.add_row("  ", metrics_panel(latest_metrics, model))
        console.print(padded_table)

    return latest_metrics

def print_comparison(lpu_m: SpeedMetrics, gpu_m: SpeedMetrics):
    if not (lpu_m and gpu_m): return
    table = Table(title="PERFORMANCE COMPARISON", title_style="bold red", show_header=True, box=None, padding=(0, 2), header_style="bold red")
    table.add_column("METRIC", style="red")
    table.add_column("LPU", style="white", justify="right")
    table.add_column("GPU", style="white", justify="right")
    table.add_column("DIFF", style="white", justify="right")

    if gpu_m.time_to_first_token > 0 and lpu_m.time_to_first_token > 0:
        ttft_diff = gpu_m.time_to_first_token / lpu_m.time_to_first_token
        table.add_row("TTFT", f"{lpu_m.time_to_first_token*1000:.1f} MS", f"{gpu_m.time_to_first_token*1000:.1f} MS", f"{ttft_diff:.1f}X FASTER")
        
    if gpu_m.tokens_per_second > 0 and lpu_m.tokens_per_second > 0:
        tok_diff = lpu_m.tokens_per_second / gpu_m.tokens_per_second
        table.add_row("THROUGHPUT", f"{lpu_m.tokens_per_second:.1f} T/S", f"{gpu_m.tokens_per_second:.1f} T/S", f"{tok_diff:.1f}X FASTER")

    console.print()
    
    padded_table = Table.grid()
    padded_table.add_row("  ", table)
    console.print(padded_table)
    console.print()


def print_help():
    help_table = Table(
        title="Commands",
        title_style="bold red",
        show_header=False,
        box=None,
        padding=(0, 2),
    )
    help_table.add_column("CMD", style="red")
    help_table.add_column("DESC", style="white")

    commands = [
        ("/model <name>",   "Switch model"),
        ("/models",         "List available models"),
        ("/stats",          "Show session stats"),
        ("/clear",          "Clear history"),
        ("/speed",          "Run benchmark"),
        ("/help",           "Show help"),
        ("/quit",           "Exit terminal"),
    ]
    for cmd, desc in commands:
        help_table.add_row(cmd, desc)

    console.print()
    console.print(help_table)
    console.print()


def print_models(models: dict, current: str):
    table = Table(
        title="Available Models",
        title_style="bold red",
        show_header=False,
        box=None,
        padding=(0, 2),
    )
    table.add_column("TICKER", style="red")
    table.add_column("IDENTIFIER", style="dim white")
    table.add_column("ACTIVE", style="white")

    for alias, model_id in models.items():
        active = "<<" if model_id == current else ""
        table.add_row(alias.upper(), model_id, active)

    console.print()
    console.print(table)
    console.print()


def print_error(msg: str):
    console.print(f"  [red]! {msg}[/]")


def print_info(msg: str):
    console.print(f"  [dim white]* {msg}[/]")


def get_prompt() -> str:
    """Show minimal input prompt."""
    try:
        console.print()
        user_input = console.input("  [white]>[/] ")
        return user_input.strip()
    except (EOFError, KeyboardInterrupt):
        return "/quit"
