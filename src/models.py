"""Model registry for paired Base -> SFT -> RL/Reasoning checkpoints.

All models are ungated on HuggingFace Hub and span 5 distinct families
and 3 distinct tokenizers (Qwen2.5 BPE, OLMo-2 cl100k/dolma2, SmolLM2 GPT-2 BPE).
"""

from dataclasses import dataclass, asdict
from typing import List, Dict

@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    short_name: str
    family: str
    stage: str  # "base", "sft", "sft_rl", "rlvr", "reasoning_rl"
    stage_order: int  # 0=base, 1=sft/instruct, 2=rl/reasoning
    params_b: float
    tokenizer_group: str
    base_model_id: str

MODEL_REGISTRY: List[ModelSpec] = [
    # Family 1: Qwen2.5-7B (Base -> Instruct -> DeepSeek-R1-Distill)
    ModelSpec(
        model_id="Qwen/Qwen2.5-7B",
        short_name="Qwen2.5-7B-Base",
        family="Qwen2.5-7B",
        stage="base",
        stage_order=0,
        params_b=7.6,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-7B",
    ),
    ModelSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        short_name="Qwen2.5-7B-Instruct",
        family="Qwen2.5-7B",
        stage="sft_rl",
        stage_order=1,
        params_b=7.6,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-7B",
    ),
    ModelSpec(
        model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        short_name="R1-Distill-Qwen-7B",
        family="Qwen2.5-7B",
        stage="reasoning_rl",
        stage_order=2,
        params_b=7.6,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-7B",
    ),
    # Family 2: Qwen2.5-1.5B (Base -> Instruct -> DeepSeek-R1-Distill)
    ModelSpec(
        model_id="Qwen/Qwen2.5-1.5B",
        short_name="Qwen2.5-1.5B-Base",
        family="Qwen2.5-1.5B",
        stage="base",
        stage_order=0,
        params_b=1.5,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-1.5B",
    ),
    ModelSpec(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        short_name="Qwen2.5-1.5B-Instruct",
        family="Qwen2.5-1.5B",
        stage="sft_rl",
        stage_order=1,
        params_b=1.5,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-1.5B",
    ),
    ModelSpec(
        model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        short_name="R1-Distill-Qwen-1.5B",
        family="Qwen2.5-1.5B",
        stage="reasoning_rl",
        stage_order=2,
        params_b=1.5,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-1.5B",
    ),
    # Family 3: OLMo-2-1124-7B (Base -> SFT -> Instruct/RLVR)
    ModelSpec(
        model_id="allenai/OLMo-2-1124-7B",
        short_name="OLMo2-7B-Base",
        family="OLMo2-7B",
        stage="base",
        stage_order=0,
        params_b=7.3,
        tokenizer_group="olmo2",
        base_model_id="allenai/OLMo-2-1124-7B",
    ),
    ModelSpec(
        model_id="allenai/OLMo-2-1124-7B-SFT",
        short_name="OLMo2-7B-SFT",
        family="OLMo2-7B",
        stage="sft",
        stage_order=1,
        params_b=7.3,
        tokenizer_group="olmo2",
        base_model_id="allenai/OLMo-2-1124-7B",
    ),
    ModelSpec(
        model_id="allenai/OLMo-2-1124-7B-Instruct",
        short_name="OLMo2-7B-Instruct-RLVR",
        family="OLMo2-7B",
        stage="rlvr",
        stage_order=2,
        params_b=7.3,
        tokenizer_group="olmo2",
        base_model_id="allenai/OLMo-2-1124-7B",
    ),
    # Family 4: Qwen2.5-3B (Base -> Instruct)
    ModelSpec(
        model_id="Qwen/Qwen2.5-3B",
        short_name="Qwen2.5-3B-Base",
        family="Qwen2.5-3B",
        stage="base",
        stage_order=0,
        params_b=3.1,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-3B",
    ),
    ModelSpec(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        short_name="Qwen2.5-3B-Instruct",
        family="Qwen2.5-3B",
        stage="sft_rl",
        stage_order=1,
        params_b=3.1,
        tokenizer_group="qwen2.5",
        base_model_id="Qwen/Qwen2.5-3B",
    ),
    # Family 5: SmolLM2-1.7B (Base -> Instruct/DPO)
    ModelSpec(
        model_id="HuggingFaceTB/SmolLM2-1.7B",
        short_name="SmolLM2-1.7B-Base",
        family="SmolLM2-1.7B",
        stage="base",
        stage_order=0,
        params_b=1.7,
        tokenizer_group="smollm2",
        base_model_id="HuggingFaceTB/SmolLM2-1.7B",
    ),
    ModelSpec(
        model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        short_name="SmolLM2-1.7B-Instruct",
        family="SmolLM2-1.7B",
        stage="sft_rl",
        stage_order=1,
        params_b=1.7,
        tokenizer_group="smollm2",
        base_model_id="HuggingFaceTB/SmolLM2-1.7B",
    ),
]

TEMPERATURES = [0.4, 0.8, 1.2, 1.6]
SAMPLES_PER_PROMPT = 16
MAX_NEW_TOKENS = 12


def get_model_dicts() -> List[Dict]:
    return [asdict(m) for m in MODEL_REGISTRY]
