"""端到端编排：视频 → 音频 → 转录 → 场景对齐 → 摘要 → Markdown 纪要。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .audio import apply_vad, extract_audio, split_into_chunks
from .config import WORK_DIR
from .notes import build_markdown
from .scenes import build_chapters
from .summarize import summarize
from .transcribe import transcribe

# 进度回调：(阶段名, 0~1 进度)
ProgressFn = Callable[[str, float], None]


@dataclass
class Result:
    markdown_path: Path
    chapters: int
    saved_ratio: float


def _noop(stage: str, pct: float) -> None:
    pass


def run(video_path: str | Path, progress: ProgressFn = _noop) -> Result:
    video_path = Path(video_path)
    title = video_path.stem

    progress("提取音频", 0.05)
    wav = extract_audio(video_path)

    progress("VAD 静音过滤", 0.15)
    vad_wav, vad_stats = apply_vad(wav)
    segments_path = WORK_DIR / f"{wav.stem}.segments.npy"

    progress("滑窗分块", 0.25)
    chunks = split_into_chunks(vad_wav, segments=_load_segments(segments_path))

    progress("Whisper 转录", 0.35)
    transcript = transcribe(chunks, segments_path)

    progress("场景检测与对齐", 0.65)
    chapters = build_chapters(video_path, transcript)

    progress("LLM 摘要", 0.8)
    summary = summarize(transcript.full_text)

    progress("生成 Markdown", 0.95)
    md = build_markdown(title, chapters, summary, vad_stats, transcript.language)

    progress("完成", 1.0)
    return Result(md, len(chapters), vad_stats.saved_ratio)


def _load_segments(path: Path):
    import numpy as np

    return np.load(path) if path.exists() else None
