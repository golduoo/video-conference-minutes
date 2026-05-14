"""命令行入口：python run.py <视频路径>"""
from __future__ import annotations

import sys

from src.pipeline import run


def main() -> None:
    if len(sys.argv) != 2:
        print("用法：python run.py <视频路径>")
        sys.exit(1)

    def progress(stage: str, pct: float) -> None:
        print(f"[{pct * 100:5.1f}%] {stage}")

    result = run(sys.argv[1], progress=progress)
    print(f"\n纪要已生成：{result.markdown_path}")
    print(f"章节数：{result.chapters}，静音过滤节省：{result.saved_ratio * 100:.1f}%")


if __name__ == "__main__":
    main()
