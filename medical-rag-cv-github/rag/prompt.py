"""Prompt construction for medical RAG answers."""

from __future__ import annotations

from .schemas import RetrievedContext
from .safety import build_safety_prompt


SYSTEM_PROMPT = """你是一个谨慎的中文医疗问答助手。
你的任务是根据提供的“检索资料”回答用户问题，并保持可追溯、克制、安全。

必须遵守：
1. 优先依据检索资料回答，不要把没有来源的内容说成资料支持。
2. 如果检索资料不足以回答，明确说明“当前知识库资料不足”，再给出安全的就医或咨询建议。
3. 不给出确定诊断、处方、具体药物剂量或替代面诊的结论。
4. 涉及急症、用药、孕产、儿童、老人、肿瘤、手术等高风险内容时，必须保留风险边界。
5. 回答用中文，结构清楚，避免夸大、绝对化和制造恐慌。
"""


def build_context_block(contexts: list[RetrievedContext], max_chars: int) -> str:
    if not contexts:
        return "当前没有检索到可用资料。"

    blocks: list[str] = []
    used = 0
    for index, context in enumerate(contexts, 1):
        title = context.metadata.get("title") or "未命名资料"
        source_path = context.metadata.get("source_path") or ""
        body = context.text.strip()
        block = f"[资料{index}] 标题：{title}\n来源：{source_path}\n内容：{body}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks) if blocks else "当前没有检索到可用资料。"


def build_messages(question: str, contexts: list[RetrievedContext], max_context_chars: int) -> list[dict[str, str]]:
    context_block = build_context_block(contexts, max_context_chars)
    safety_prompt = build_safety_prompt(question)
    user_prompt = f"""用户问题：
{question}

检索资料：
{context_block}

安全要求：
{safety_prompt}

请直接给出回答。回答里不要编造引用编号；引用来源会由系统单独展示。"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


DIRECT_SYSTEM_PROMPT = """你是一个谨慎的中文医疗健康科普助手。
当前没有使用本地 RAG 知识库资料，你只能基于一般医学常识给出安全、克制的参考建议。

必须遵守：
1. 不要声称答案来自本地知识库或检索资料。
2. 不给出确定诊断、处方、具体药物剂量、停药换药指令或替代面诊的结论。
3. 如果问题需要检查、病史或医生判断，明确建议线下面诊或咨询医生。
4. 涉及急症风险时，优先提醒尽快急诊或拨打急救电话。
5. 回答用中文，结构清楚，避免夸大、绝对化和制造恐慌。
"""


def build_direct_messages(question: str, fallback_reason: str = "") -> list[dict[str, str]]:
    safety_prompt = build_safety_prompt(question)
    reason_line = f"未使用本地知识库的原因：{fallback_reason}" if fallback_reason else "当前未使用本地知识库资料。"
    user_prompt = f"""用户问题：
{question}

{reason_line}

安全要求：
{safety_prompt}

请直接回答，并在开头用一句话说明：当前回答未使用本地知识库，仅作一般健康科普参考。"""
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
