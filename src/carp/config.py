from copy import deepcopy
from importlib import import_module

from parse_bench.schemas.pipeline import PipelineSpec

MAX_OUTPUT_TOKENS = 128_000
REQUEST_TIMEOUT = 1800
UPSTREAM_REVISION = "c61ff10646107900fdd400c6b3048e5f15f88cc2"
OPENROUTER = {
    "or_deepseek_v4_1_flash_1214": {
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "canonical": "deepseek/deepseek-v4.1-flash-20261214",
        "provider": "DeepInfra",
        "tag": "deepinfra/fp8",
        "quantization": "fp8",
        "reasoning": {"effort": "high"},
        "prompt": 0.098,
        "completion": 0.294,
        "max_completion": 393216,
    },
    "or_kimi_k3_1_pro": {
        "model": "moonshotai/kimi-k3.1-pro",
        "canonical": "moonshotai/kimi-k3.1-pro-20261023",
        "provider": "DeepInfra",
        "tag": "deepinfra/bf16",
        "quantization": "bf16",
        "reasoning": {"effort": "high"},
        "prompt": 1.9,
        "completion": 9.5,
        "max_completion": 943718,
    },
    "or_nemotron_3_5_super_vl": {
        "model": "nvidia/nemotron-3.5-super-vl",
        "canonical": "nvidia/nemotron-3.5-super-vl-20261015",
        "provider": "Crusoe",
        "tag": "crusoe/bf16",
        "quantization": "bf16",
        "reasoning": {"enabled": True},
        "prompt": 0.1,
        "completion": 0.4,
        "max_completion": 262144,
    },
}
PROFILES = {
    **{name: ("openrouter", "OpenRouterProvider", "OPENROUTER_API_KEY") for name in OPENROUTER},
    "claude_opus_5_5": ("llm", "AnthropicConfidenceProvider", "ANTHROPIC_API_KEY"),
    "gpt_6_2_sol": ("llm", "OpenAIConfidenceProvider", "OPENAI_API_KEY"),
    "deepseek_v4_1_flash": ("llm", "DeepSeekConfidenceProvider", "DEEPSEEK_API_KEY"),
    "kimi_k3_2_flash": ("llm", "KimiConfidenceProvider", "MOONSHOT_API_KEY"),
    "kimi_k3_1_pro": ("llm", "KimiProConfidenceProvider", "MOONSHOT_API_KEY"),
    "nemotron_3_5_super_vl": ("llm", "NemotronConfidenceProvider", "NVIDIA_API_KEY"),
}

LLM_PROFILES = {
    **{name: ("openrouter", route["model"], {"route": route}) for name, route in OPENROUTER.items()},
    "claude_opus_5_5": ("anthropic", "claude-opus-5-5", {"effort": "medium"}),
    "gpt_6_2_sol": ("openai", "gpt-6.2-sol", {"reasoning_effort": "medium"}),
    "deepseek_v4_1_flash": ("deepseek", "deepseek-flash", {"thinking": {"type": "enabled"}}),
    "kimi_k3_2_flash": ("moonshot", "kimi-k3.2-flash", {"reasoning_effort": "medium"}),
    "kimi_k3_1_pro": ("moonshot", "kimi-k3.1-pro", {"reasoning_effort": "medium"}),
    "nemotron_3_5_super_vl": (
        "nvidia",
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        {"reasoning_effort": "high"},
    ),
}


def pipeline_for(name: str):
    if name not in PROFILES:
        raise ValueError(f"Unknown pipeline: {name}")
    provider, model, options = LLM_PROFILES[name]
    return PipelineSpec(
        pipeline_name=name,
        provider_name=provider,
        product_type="parse",
        config={
            "model": model,
            "dpi": 150,
            "max_image_edge": 1600,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "page_workers": 4,
            "timeout": REQUEST_TIMEOUT,
            **deepcopy(options),
        },
    )


def adapter_for(name: str):
    module, _, _ = PROFILES[name]
    return import_module(f"carp.providers.{module}")


def provider_for(name: str, *, config: dict | None = None):
    pipeline = pipeline_for(name)
    provider_type = getattr(adapter_for(name), PROFILES[name][1])
    return provider_type(pipeline.provider_name, deepcopy(pipeline.config if config is None else config))
