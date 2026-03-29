"""LPU inference engine — wraps the Groq API and tracks speed metrics."""

import time
from dataclasses import dataclass, field
from openai import OpenAI
from groq import Groq
from config import GROQ_API_KEY, OPENROUTER_API_KEY, DEFAULT_MODEL, GPU_MODEL, MAX_TOKENS, TEMPERATURE


@dataclass
class SpeedMetrics:
    """Real-time speed metrics for a single generation."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    time_to_first_token: float = 0.0
    total_time: float = 0.0
    chunks_received: int = 0
    chunk_times: list = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        if self.total_time <= 0:
            return 0.0
        return self.completion_tokens / self.total_time

    @property
    def avg_chunk_latency_ms(self) -> float:
        if not self.chunk_times:
            return 0.0
        return (sum(self.chunk_times) / len(self.chunk_times)) * 1000


@dataclass
class SessionStats:
    """Accumulated stats across the whole session."""
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_time: float = 0.0
    peak_tok_per_sec: float = 0.0

    @property
    def avg_tok_per_sec(self) -> float:
        if self.total_time <= 0:
            return 0.0
        return self.total_completion_tokens / self.total_time

    def record(self, metrics: SpeedMetrics):
        self.total_requests += 1
        self.total_prompt_tokens += metrics.prompt_tokens
        self.total_completion_tokens += metrics.completion_tokens
        self.total_time += metrics.total_time
        if metrics.tokens_per_second > self.peak_tok_per_sec:
            self.peak_tok_per_sec = metrics.tokens_per_second


class LPUEngine:
    """Streams completions from Groq's LPU and yields (token, metrics) tuples."""

    def __init__(self, model: str = DEFAULT_MODEL, system_prompt: str | None = None):
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY not set. Export it:  export GROQ_API_KEY='gsk_...'"
            )
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = model
        self.system_prompt = system_prompt or (
            "You are a blazing-fast AI assistant powered by Groq's LPU hardware. "
            "Be concise, precise, and helpful."
        )
        self.messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        self.session = SessionStats()

    def set_model(self, model_id: str):
        self.model = model_id

    def clear_history(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def stream(self, user_input: str):
        """Yield (delta_text, metrics) for each streamed chunk."""
        self.messages.append({"role": "user", "content": user_input})

        metrics = SpeedMetrics()
        start = time.perf_counter()
        first_token_received = False

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            stream=True,
        )

        full_response = ""
        for chunk in response:
            now = time.perf_counter()

            delta = chunk.choices[0].delta.content if chunk.choices[0].delta.content else ""
            if delta and not first_token_received:
                metrics.time_to_first_token = now - start
                first_token_received = True

            if delta:
                metrics.chunks_received += 1
                metrics.chunk_times.append(now - start if metrics.chunks_received == 1 else now - (start + sum(metrics.chunk_times)))
                full_response += delta

            # Pull usage from the final chunk if available
            if hasattr(chunk, "x_groq") and chunk.x_groq and hasattr(chunk.x_groq, "usage") and chunk.x_groq.usage:
                usage = chunk.x_groq.usage
                metrics.prompt_tokens = usage.prompt_tokens
                metrics.completion_tokens = usage.completion_tokens
                metrics.total_tokens = usage.total_tokens

            if chunk.choices[0].finish_reason is not None:
                metrics.total_time = now - start
                # Estimate token count from text if usage not provided
                if metrics.completion_tokens == 0:
                    metrics.completion_tokens = max(1, len(full_response.split()))
                    metrics.total_tokens = metrics.prompt_tokens + metrics.completion_tokens

            yield delta, metrics

        # Ensure total_time is set
        if metrics.total_time == 0:
            metrics.total_time = time.perf_counter() - start

        self.messages.append({"role": "assistant", "content": full_response})
        self.session.record(metrics)

class GPUEngine:
    """Streams completions from OpenAI (GPU) and yields metrics."""

    def __init__(self, model: str = GPU_MODEL, system_prompt: str | None = None):
        if not OPENROUTER_API_KEY:
            raise RuntimeError(
                "OPENROUTER_API_KEY not set. Add it to your .env file."
            )
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
        )
        self.model = model
        self.system_prompt = system_prompt or (
            "You are a helpful AI assistant running on a normal GPU. "
            "Be concise, precise, and helpful."
        )
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.session = SessionStats()

    def set_model(self, model_id: str):
        self.model = model_id

    def clear_history(self):
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def stream(self, user_input: str):
        """Yield (delta_text, metrics) for each streamed chunk."""
        self.messages.append({"role": "user", "content": user_input})

        metrics = SpeedMetrics()
        start = time.perf_counter()
        first_token_received = False
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            stream=True,
            stream_options={"include_usage": True}
        )

        full_response = ""
        for chunk in response:
            now = time.perf_counter()

            if len(chunk.choices) > 0 and chunk.choices[0].delta:
                delta = chunk.choices[0].delta.content or ""
            else:
                delta = ""

            if delta and not first_token_received:
                metrics.time_to_first_token = now - start
                first_token_received = True

            if delta:
                metrics.chunks_received += 1
                if metrics.chunks_received == 1:
                    metrics.chunk_times.append(now - start)
                else:
                    metrics.chunk_times.append(now - (start + sum(metrics.chunk_times)))
                full_response += delta

            # Pull usage from the final chunk if available
            if hasattr(chunk, "usage") and chunk.usage:
                metrics.prompt_tokens = chunk.usage.prompt_tokens
                metrics.completion_tokens = chunk.usage.completion_tokens
                metrics.total_tokens = chunk.usage.total_tokens

            if len(chunk.choices) > 0 and chunk.choices[0].finish_reason is not None:
                metrics.total_time = now - start
                # Estimate token count from text if usage not provided
                if metrics.completion_tokens == 0:
                    metrics.completion_tokens = max(1, len(full_response.split()))
                    metrics.total_tokens = metrics.prompt_tokens + metrics.completion_tokens

            yield delta, metrics

        # Ensure total_time is set
        if metrics.total_time == 0:
            metrics.total_time = time.perf_counter() - start

        self.messages.append({"role": "assistant", "content": full_response})
        self.session.record(metrics)
