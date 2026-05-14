"""交付侧：把转录、章节封面、结构化摘要组装成 Markdown 会议纪要。"""
from __future__ import annotations

import shutil
from pathlib import Path

from .audio import VADStats
from .config import OUTPUT_DIR
from .scenes import Chapter
from .summarize import Summary


def _fmt_time(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def build_markdown(title: str, chapters: list[Chapter], summary: Summary,
                   vad_stats: VADStats, language: str) -> Path:
    """生成 Markdown 纪要并把封面图拷到 output/，返回纪要文件路径。"""
    out_dir = OUTPUT_DIR / title
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [f"# 会议纪要：{title}", ""]

    # 概述
    if summary.overview:
        lines += ["## 概述", "", summary.overview, ""]

    # 关键结论
    if summary.takeaways:
        lines += ["## 关键结论 Takeaways", ""]
        lines += [f"- {t}" for t in summary.takeaways]
        lines.append("")

    # 行动项
    if summary.action_items:
        lines += ["## 行动项 Action Items", ""]
        lines += [f"- [ ] {a}" for a in summary.action_items]
        lines.append("")

    # 讲者要点
    if summary.speaker_points:
        lines += ["## 讲者要点", ""]
        for speaker, points in summary.speaker_points.items():
            lines.append(f"### {speaker}")
            lines += [f"- {p}" for p in points]
            lines.append("")

    # 分章节转录（带封面截图）
    lines += ["## 章节记录", ""]
    for ch in chapters:
        lines.append(f"### 章节 {ch.index + 1} · {_fmt_time(ch.start)} – {_fmt_time(ch.end)}")
        lines.append("")
        if ch.cover and ch.cover.exists():
            dst = assets / ch.cover.name
            shutil.copy(ch.cover, dst)
            lines += [f"![章节 {ch.index + 1} 封面](assets/{dst.name})", ""]
        lines += [ch.text, ""]

    # 处理信息
    lines += [
        "---",
        "",
        "## 处理信息",
        "",
        f"- 转录语言：{language}",
        f"- 音频总时长：{_fmt_time(vad_stats.total_duration)}",
        f"- VAD 过滤后语音时长：{_fmt_time(vad_stats.speech_duration)}",
        f"- 静音过滤节省：{vad_stats.saved_ratio * 100:.1f}%",
        "",
        "*由「长音视频会议纪要工具」自动生成。*",
    ]

    note_path = out_dir / "minutes.md"
    note_path.write_text("\n".join(lines), encoding="utf-8")
    return note_path
