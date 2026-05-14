"""音频侧：faster-whisper 分块转录 + 滑窗重叠区去重。

每个分块独立转录，相邻分块有 `chunk_overlap` 秒的重叠区。重叠区的词会被两个
分块各转录一次，这里以重叠区中点为界做去重（前半留前块、后半留后块），既避免
边界丢词，又避免重复。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import AudioChunk, map_to_original_time
from .config import CONFIG


@dataclass
class Word:
    start: float   # 原始视频时间（秒）
    end: float
    text: str


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    segments: list[TranscriptSegment]
    language: str

    @property
    def full_text(self) -> str:
        return "".join(s.text for s in self.segments)


_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel

        _MODEL = WhisperModel(
            CONFIG.whisper_model,
            device=CONFIG.device,
            compute_type=CONFIG.compute_type,
        )
    return _MODEL


def _transcribe_chunk(chunk: AudioChunk) -> tuple[list[Word], str]:
    """转录单个分块。返回的 Word 时间戳在 VAD 过滤后的时间轴上。"""
    model = _get_model()
    segments, info = model.transcribe(
        str(chunk.path),
        language=CONFIG.whisper_language,
        word_timestamps=True,
        vad_filter=False,  # 静音已在 audio.apply_vad 阶段过滤
    )
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            words.append(
                Word(
                    start=chunk.filtered_start + w.start,
                    end=chunk.filtered_start + w.end,
                    text=w.word,
                )
            )
    return words, info.language


def _dedup_overlap(all_words: list[Word], new_words: list[Word], cut: float) -> list[Word]:
    """以重叠区中点 `cut` 为界合并：丢掉已有列表中 cut 之后的词，
    再接上新分块中 cut 之后的词。"""
    while all_words and (all_words[-1].start + all_words[-1].end) / 2 >= cut:
        all_words.pop()
    for w in new_words:
        if (w.start + w.end) / 2 >= cut:
            all_words.append(w)
    return all_words


def _group_into_segments(words: list[Word], max_gap: float = 1.0,
                         max_len: float = 12.0) -> list[TranscriptSegment]:
    """把词序列按句末标点 / 停顿 / 最大时长重新切成可读段落。"""
    segs: list[TranscriptSegment] = []
    buf: list[Word] = []

    def flush():
        if buf:
            segs.append(
                TranscriptSegment(buf[0].start, buf[-1].end,
                                  "".join(w.text for w in buf).strip())
            )
            buf.clear()

    for i, w in enumerate(words):
        buf.append(w)
        ends_sentence = w.text.strip().endswith((".", "。", "?", "？", "!", "！"))
        gap = words[i + 1].start - w.end if i + 1 < len(words) else 0.0
        too_long = buf[-1].end - buf[0].start >= max_len
        if ends_sentence or gap >= max_gap or too_long:
            flush()
    flush()
    return segs


def transcribe(chunks: list[AudioChunk], segments_path: Path | None) -> Transcript:
    """转录所有分块，去重合并，并把时间戳映射回原始视频时间。"""
    vad_segments = np.load(segments_path) if segments_path and segments_path.exists() else None

    merged: list[Word] = []
    language = ""
    for i, chunk in enumerate(chunks):
        words, lang = _transcribe_chunk(chunk)
        language = language or lang
        if i == 0:
            merged.extend(words)
        else:
            # 重叠区中点（过滤后时间轴）
            cut = chunk.filtered_start + CONFIG.chunk_overlap / 2
            _dedup_overlap(merged, words, cut)

    # 映射回原始视频时间
    if vad_segments is not None:
        for w in merged:
            w.start = map_to_original_time(w.start, vad_segments)
            w.end = map_to_original_time(w.end, vad_segments)

    return Transcript(_group_into_segments(merged), language)
