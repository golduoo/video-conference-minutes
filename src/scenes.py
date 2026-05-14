"""视觉侧：PySceneDetect 检测场景切换 → 抽封面截图 → 按时间戳对齐转录文本。

会议录像的场景切换通常对应「翻页 / 切共享屏幕 / 换发言人画面」，把这些切换点
当作章节边界，能让纪要按内容自然分章。
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from scenedetect import ContentDetector, SceneManager, open_video

from .config import WORK_DIR
from .transcribe import Transcript, TranscriptSegment


@dataclass
class Chapter:
    index: int
    start: float
    end: float
    cover: Path | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments).strip()


def detect_scenes(video_path: str | Path, threshold: float = 27.0,
                  min_scene_len: float = 8.0) -> list[tuple[float, float]]:
    """返回场景的 [(start, end), ...]（秒）。min_scene_len 避免切得过碎。"""
    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(
        ContentDetector(threshold=threshold,
                        min_scene_len=int(min_scene_len * video.frame_rate))
    )
    sm.detect_scenes(video)
    scenes = sm.get_scene_list()
    if not scenes:
        # 整片无明显切换：退化为单场景
        return [(0.0, video.duration.get_seconds())]
    return [(s.get_seconds(), e.get_seconds()) for s, e in scenes]


def extract_cover(video_path: str | Path, timestamp: float, index: int) -> Path | None:
    """用 FFmpeg 在指定时间戳抽一帧作为章节封面。"""
    out = WORK_DIR / f"cover_{index:03d}.jpg"
    cmd = [
        "ffmpeg", "-y", "-ss", f"{timestamp:.3f}", "-i", str(video_path),
        "-frames:v", "1", "-q:v", "3", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out.exists():
        return None
    return out


def build_chapters(video_path: str | Path, transcript: Transcript) -> list[Chapter]:
    """检测场景、抽封面，并把转录段按时间戳分配到各章节。"""
    scenes = detect_scenes(video_path)
    chapters: list[Chapter] = []
    for i, (start, end) in enumerate(scenes):
        # 取场景中点抽帧，比首帧更能代表内容（避开转场画面）
        cover = extract_cover(video_path, start + (end - start) / 2, i)
        chapters.append(Chapter(index=i, start=start, end=end, cover=cover))

    # 按转录段中点时间归入章节
    for seg in transcript.segments:
        mid = (seg.start + seg.end) / 2
        for ch in chapters:
            if ch.start <= mid < ch.end:
                ch.segments.append(seg)
                break
        else:
            chapters[-1].segments.append(seg)

    # 丢掉没有任何语音的纯过场场景
    return [ch for ch in chapters if ch.segments]
