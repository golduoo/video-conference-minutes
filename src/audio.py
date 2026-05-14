"""音频侧：FFmpeg 提取音频 → VAD 静音过滤 → 滑窗分块。

长音频直接喂 Whisper 会因显存与上下文限制丢词，因此先切成带重叠区的固定时长
分块（滑窗），重叠区供下游做边界去重。VAD 在切块前丢掉静音段，减少送入 GPU
的音频总量。
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import CONFIG, SAMPLE_RATE, WORK_DIR


@dataclass
class AudioChunk:
    """一个滑窗分块。

    start/end 是映射回原始视频后的绝对时间（秒），用于展示/对齐。
    filtered_start 是该分块在 VAD 过滤后音频时间轴上的起点，转录得到的
    chunk 内时间戳要先加 filtered_start，再映射回原视频时间。
    """

    index: int
    path: Path
    start: float
    end: float
    filtered_start: float


@dataclass
class VADStats:
    total_duration: float       # 原始音频总时长
    speech_duration: float      # VAD 判定为语音的总时长
    saved_ratio: float          # 过滤静音节省的比例


def extract_audio(video_path: str | Path) -> Path:
    """用 FFmpeg 把视频抽成 16k 单声道 wav。"""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("未找到 ffmpeg，请先安装并加入 PATH")

    video_path = Path(video_path)
    out = WORK_DIR / f"{video_path.stem}.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "wav", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽音频失败：\n{proc.stderr[-2000:]}")
    return out


def _load_silero_vad():
    """加载 silero-vad；返回 (model, get_speech_timestamps)。"""
    from silero_vad import get_speech_timestamps, load_silero_vad

    return load_silero_vad(), get_speech_timestamps


def apply_vad(wav_path: Path) -> tuple[Path, VADStats]:
    """用 VAD 检测语音段，拼接非静音部分，丢掉静音。

    返回过滤后的 wav 路径和统计信息。同时把每个保留段的原始起止写到
    `<stem>.segments.npy`，下游分块需要据此把分块时间映射回原视频时间。
    """
    audio, sr = sf.read(wav_path, dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"采样率应为 {SAMPLE_RATE}，实际 {sr}")
    total_duration = len(audio) / sr

    model, get_speech_timestamps = _load_silero_vad()
    import torch

    ts = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        sampling_rate=SAMPLE_RATE,
        return_seconds=False,
    )

    if not ts:
        # 整段都被判为静音时，保守起见保留原音频
        ts = [{"start": 0, "end": len(audio)}]

    kept = np.concatenate([audio[seg["start"]:seg["end"]] for seg in ts])
    speech_duration = len(kept) / sr

    out = WORK_DIR / f"{wav_path.stem}.vad.wav"
    sf.write(out, kept, sr)

    # 保留段在原视频中的 [start, end]（秒），用于时间回映射
    segments = np.array([[s["start"] / sr, s["end"] / sr] for s in ts], dtype="float64")
    np.save(WORK_DIR / f"{wav_path.stem}.segments.npy", segments)

    saved = 1.0 - (speech_duration / total_duration) if total_duration else 0.0
    return out, VADStats(total_duration, speech_duration, saved)


def map_to_original_time(t: float, segments: np.ndarray) -> float:
    """把 VAD 过滤后音频的时间戳映射回原始视频时间。

    过滤后音频是各语音段首尾相接的结果，这里按累计时长定位 t 落在哪一段。
    """
    elapsed = 0.0
    for seg_start, seg_end in segments:
        seg_len = seg_end - seg_start
        if t <= elapsed + seg_len:
            return seg_start + (t - elapsed)
        elapsed += seg_len
    # 越界则贴到最后一段末尾
    return float(segments[-1][1])


def split_into_chunks(wav_path: Path, segments: np.ndarray | None = None) -> list[AudioChunk]:
    """把音频切成带重叠区的滑窗分块。

    若提供 segments（VAD 保留段），分块的 start/end 会映射回原视频时间；
    否则按分块在过滤后音频里的时间直接使用。
    """
    audio, sr = sf.read(wav_path, dtype="float32")
    duration = len(audio) / sr
    win = CONFIG.chunk_length
    overlap = CONFIG.chunk_overlap
    step = win - overlap
    if step <= 0:
        raise ValueError("chunk_length 必须大于 chunk_overlap")

    chunks: list[AudioChunk] = []
    idx = 0
    pos = 0.0
    while pos < duration:
        seg_start = pos
        seg_end = min(pos + win, duration)
        a = int(seg_start * sr)
        b = int(seg_end * sr)
        chunk_path = WORK_DIR / f"{wav_path.stem}.chunk{idx:03d}.wav"
        sf.write(chunk_path, audio[a:b], sr)

        if segments is not None:
            abs_start = map_to_original_time(seg_start, segments)
            abs_end = map_to_original_time(seg_end, segments)
        else:
            abs_start, abs_end = seg_start, seg_end

        chunks.append(AudioChunk(idx, chunk_path, abs_start, abs_end, seg_start))
        idx += 1
        if seg_end >= duration:
            break
        pos += step
    return chunks
