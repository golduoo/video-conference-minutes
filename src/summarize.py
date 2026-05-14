"""摘要侧：LangChain map-reduce 对长转录文本分块摘要。

长会议转录远超单次上下文窗口，因此用 map-reduce：map 阶段对每个文本块抽取
「讲者-内容」要点，reduce 阶段把所有块的要点合并去重成结构化 takeaways。
LLM 走 DeepSeek 的 OpenAI 兼容接口。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CONFIG


@dataclass
class Summary:
    overview: str = ""
    takeaways: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    speaker_points: dict[str, list[str]] = field(default_factory=dict)


# map：对单个文本块抽取「讲者-内容」要点
_MAP_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是会议纪要助手。下面是一段会议转录（可能没有明确标注讲者）。"
     "请抽取这段内容里的关键信息，尽量按「讲者-内容」组织；"
     "无法判断讲者时用「发言人」。只输出要点，不要寒暄。"),
    ("human", "会议转录片段：\n\n{chunk}\n\n请用简洁的中文条目列出本段要点："),
])

# reduce：把所有块的要点合并成结构化 takeaways
_REDUCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是会议纪要助手。下面是同一场会议各片段的要点汇总。"
     "请合并、去重、按主题归纳，输出严格的 JSON，字段如下：\n"
     '{{"overview": "一段话会议概述",\n'
     '  "takeaways": ["关键结论1", "关键结论2"],\n'
     '  "action_items": ["待办1（含负责人，若有）"],\n'
     '  "speaker_points": {{"讲者名": ["该讲者的要点1", "要点2"]}}}}\n'
     "只输出 JSON，不要 markdown 代码块，不要多余文字。"),
    ("human", "各片段要点：\n\n{points}"),
])


def _get_llm() -> ChatOpenAI:
    if not CONFIG.llm_api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 .env 中配置")
    return ChatOpenAI(
        model=CONFIG.llm_model,
        api_key=CONFIG.llm_api_key,
        base_url=CONFIG.llm_base_url,
        temperature=0.2,
        timeout=120,
    )


def _parse_json(text: str) -> dict:
    """容错解析 LLM 返回的 JSON（可能被 ```json 包裹）。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


def summarize(full_text: str) -> Summary:
    """对完整转录文本做 map-reduce 摘要，返回结构化 Summary。"""
    if not full_text.strip():
        return Summary(overview="（转录内容为空）")

    llm = _get_llm()
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    chunks = splitter.split_text(full_text)

    # map
    map_chain = _MAP_PROMPT | llm
    mapped = map_chain.batch([{"chunk": c} for c in chunks])
    points = "\n\n".join(f"【片段 {i + 1}】\n{m.content}" for i, m in enumerate(mapped))

    # reduce
    reduce_chain = _REDUCE_PROMPT | llm
    reduced = reduce_chain.invoke({"points": points})

    try:
        data = _parse_json(reduced.content)
    except (json.JSONDecodeError, IndexError):
        # 解析失败时退化为把 reduce 文本整体当概述
        return Summary(overview=reduced.content.strip())

    return Summary(
        overview=data.get("overview", ""),
        takeaways=data.get("takeaways", []),
        action_items=data.get("action_items", []),
        speaker_points=data.get("speaker_points", {}),
    )
