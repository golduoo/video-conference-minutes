"""Streamlit Demo：上传视频 → 自动生成会议纪要。"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import streamlit as st

from src.config import CONFIG
from src.pipeline import run

st.set_page_config(page_title="会议纪要工具", page_icon="📝", layout="wide")
st.title("📝 长音视频会议纪要工具")
st.caption("上传会议录像，自动生成带章节封面、结构化 takeaways 的 Markdown 纪要。")

with st.sidebar:
    st.subheader("运行配置")
    st.write(f"**设备**：{CONFIG.device}（{CONFIG.compute_type}）")
    st.write(f"**Whisper 模型**：{CONFIG.whisper_model}")
    st.write(f"**摘要模型**：{CONFIG.llm_model}")
    st.write(f"**滑窗**：{CONFIG.chunk_length:.0f}s / 重叠 {CONFIG.chunk_overlap:.0f}s")
    if not CONFIG.llm_api_key:
        st.warning("未配置 DEEPSEEK_API_KEY，摘要步骤会失败。")

uploaded = st.file_uploader("上传视频文件", type=["mp4", "mkv", "mov", "avi", "webm"])

if uploaded and st.button("生成纪要", type="primary"):
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        video_path = Path(tmp.name)

    bar = st.progress(0.0, text="准备中…")

    def on_progress(stage: str, pct: float) -> None:
        bar.progress(pct, text=f"{stage}…")

    try:
        result = run(video_path, progress=on_progress)
    except Exception as e:  # noqa: BLE001 — demo 顶层兜底，把错误显示给用户
        st.error(f"处理失败：{e}")
        st.stop()

    bar.empty()
    st.success(f"完成！共 {result.chapters} 个章节，静音过滤节省 "
               f"{result.saved_ratio * 100:.1f}% 时长。")

    md_text = result.markdown_path.read_text(encoding="utf-8")
    st.download_button("下载 Markdown 纪要", md_text,
                       file_name=result.markdown_path.name, mime="text/markdown")

    st.divider()
    # st.markdown 不渲染本地图片路径，遇到图片行改用 st.image 单独渲染，
    # 其余文本按段落累积后交给 st.markdown。
    base = result.markdown_path.parent
    buf: list[str] = []

    def flush() -> None:
        if buf:
            st.markdown("\n".join(buf))
            buf.clear()

    img_re = re.compile(r"^!\[.*?\]\((assets/.+?)\)\s*$")
    for line in md_text.splitlines():
        m = img_re.match(line)
        if m:
            flush()
            img_path = base / m.group(1)
            if img_path.exists():
                st.image(str(img_path))
        else:
            buf.append(line)
    flush()
