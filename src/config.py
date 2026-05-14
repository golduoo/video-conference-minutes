"""全局配置：环境变量加载与设备检测。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()



ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / "work"      # 中间产物（音频、分块、截图）
OUTPUT_DIR = ROOT / "output"  # 最终纪要

# 音频统一采样率（Whisper 要求 16k 单声道）
SAMPLE_RATE = 16000


def _detect_device() -> tuple[str, str]:
    """返回 (device, compute_type)。优先 CUDA，回退 CPU。"""
    compute = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", compute
    except Exception:
        pass
    # CPU 不支持 float16，降级到 int8
    return "cpu", "int8"


@dataclass
class Config:
    # 转录
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "large-v3"))
    whisper_language: str | None = field(
        default_factory=lambda: os.getenv("WHISPER_LANGUAGE") or None
    )
    # 滑窗分块
    chunk_length: float = field(default_factory=lambda: float(os.getenv("CHUNK_LENGTH", "480")))
    chunk_overlap: float = field(default_factory=lambda: float(os.getenv("CHUNK_OVERLAP", "15")))
    # LLM（DeepSeek，OpenAI 兼容）
    llm_api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))

    device: str = ""
    compute_type: str = ""

    def __post_init__(self) -> None:
        self.device, self.compute_type = _detect_device()
        WORK_DIR.mkdir(exist_ok=True)
        OUTPUT_DIR.mkdir(exist_ok=True)


CONFIG = Config()
