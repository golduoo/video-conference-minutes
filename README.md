# 长音视频会议纪要工具

上传一段会议 / 课程录像，自动生成带**章节封面截图**和**结构化 takeaways** 的
Markdown 纪要。针对长音频做了滑窗分块转录与边界去重，针对长文本做了 map-reduce
摘要。

## 能力概览

| 环节 | 实现 |
| --- | --- |
| 音频侧 | FFmpeg 抽音频 → Silero VAD 过滤静音段（降低 GPU 时长）→ 滑窗分块；Whisper-Large-v3 分块转录，**滑窗 + 重叠区域去重**解决长音频 chunk 边界丢词 |
| 视觉侧 | PySceneDetect 检测场景切换点，按时间戳对齐音频转录文本，输出带章节封面截图的 Markdown |
| 摘要侧 | LangChain map-reduce 对长文本分块摘要，自定义「讲者-内容」抽取 prompt，输出结构化 takeaways |
| 交付 | Streamlit Demo：上传视频 → 端到端自动生成纪要 |

## 技术栈

Python · faster-whisper (Whisper-Large-v3) · Silero VAD · PySceneDetect ·
LangChain · FFmpeg · Streamlit · DeepSeek API

## 目录结构

```
video_conference_minutes/
├── app.py              # Streamlit Demo
├── run.py              # 命令行入口
├── requirements.txt
├── .env.example
└── src/
    ├── config.py       # 配置 + 设备检测（CUDA/CPU 自动回退）
    ├── audio.py        # FFmpeg 抽音频 · VAD 静音过滤 · 滑窗分块
    ├── transcribe.py   # faster-whisper 分块转录 · 重叠区去重
    ├── scenes.py       # PySceneDetect 场景检测 · 封面截图 · 时间戳对齐
    ├── summarize.py    # LangChain map-reduce · 讲者-内容抽取 prompt
    ├── notes.py        # 组装 Markdown 纪要
    └── pipeline.py     # 端到端编排
```

## 实现要点

### 滑窗 + 重叠区域去重

长音频整段送 Whisper 会受上下文与显存限制，分块又会在 chunk 边界丢词。做法：

1. 把音频切成固定时长（默认 480s）、相邻块重叠（默认 15s）的滑窗分块；
2. 每块独立转录，拿到词级时间戳；
3. 合并时以**重叠区中点**为界去重——前半留前块、后半留后块，既不丢词也不重复。

见 `src/audio.py: split_into_chunks` 与 `src/transcribe.py: _dedup_overlap`。

### VAD 静音过滤

转录前用 Silero VAD 检出语音段、丢掉静音，仅把语音送入 GPU，可观降低转录耗时
（节省比例随素材而定，会议类录像通常有明显空白段）。过滤会改变时间轴，因此保留
各语音段的原始起止，转录后再把时间戳映射回原视频时间
（`src/audio.py: map_to_original_time`）。

### 场景对齐

PySceneDetect 的 `ContentDetector` 找到画面切换点作为章节边界，FFmpeg 在每个
场景中点抽帧做封面，再按时间戳把转录段归入对应章节。

### map-reduce 摘要

转录文本远超单次上下文，用 LangChain：map 阶段对每个文本块用「讲者-内容」prompt
抽要点，reduce 阶段合并去重成结构化 JSON（概述 / takeaways / 行动项 / 讲者要点）。

## 快速开始

### 1. 环境准备

需要本机已安装 **FFmpeg** 并加入 PATH。GPU 转录需 NVIDIA 显卡 + CUDA。

```bash
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY；显存紧张可把 WHISPER_COMPUTE_TYPE 改成 int8_float16
```

### 3. 运行

命令行：

```bash
python run.py path/to/meeting.mp4
# 纪要输出到 output/<视频名>/minutes.md
```

Streamlit Demo：

```bash
streamlit run app.py
```

## 配置项（.env）

| 变量 | 说明 | 默认 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek API Key | — |
| `DEEPSEEK_BASE_URL` | OpenAI 兼容接口地址 | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 摘要模型 | `deepseek-chat` |
| `WHISPER_MODEL` | Whisper 模型大小 | `large-v3` |
| `WHISPER_COMPUTE_TYPE` | 计算精度 | `float16` |
| `WHISPER_LANGUAGE` | 转录语言，留空自动检测 | 空 |
| `CHUNK_LENGTH` | 滑窗时长（秒） | `480` |
| `CHUNK_OVERLAP` | 滑窗重叠（秒） | `15` |


