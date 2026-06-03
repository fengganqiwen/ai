"""Medical safety guardrails for the QA assistant."""

from __future__ import annotations


HIGH_RISK_KEYWORDS = {
    "急症": ["胸痛", "呼吸困难", "昏迷", "抽搐", "大出血", "休克", "中风", "偏瘫", "剧烈头痛", "意识不清", "自杀", "服毒"],
    "用药": ["剂量", "吃几片", "用药", "停药", "换药", "处方", "抗生素", "激素", "降压药", "胰岛素", "止痛药"],
    "特殊人群": ["孕妇", "怀孕", "哺乳", "儿童", "婴儿", "老人", "肝肾功能", "过敏"],
    "诊断治疗": ["确诊", "诊断", "治疗方案", "手术", "化疗", "放疗", "癌症", "肿瘤"],
}

GENERAL_NOTICE = (
    "以上内容仅用于健康科普和资料检索辅助，不能替代医生面诊、检查和个体化诊疗。"
)


def detect_risk_categories(question: str) -> list[str]:
    question = question or ""
    categories: list[str] = []
    for category, keywords in HIGH_RISK_KEYWORDS.items():
        if any(keyword in question for keyword in keywords):
            categories.append(category)
    return categories


def build_safety_notice(question: str) -> str:
    categories = detect_risk_categories(question)
    if not categories:
        return GENERAL_NOTICE

    if "急症" in categories:
        return (
            "你的问题包含可能的急症信号。若出现胸痛、呼吸困难、意识异常、抽搐、偏瘫、"
            "大量出血、疑似中毒或症状快速加重，请立即拨打急救电话或前往急诊。"
        )

    details = "、".join(categories)
    return (
        f"这个问题涉及{details}，需要结合年龄、病史、检查结果、过敏史和正在使用的药物判断。"
        "请不要仅凭线上回答自行调整用药或治疗，必要时尽快线下面诊。"
    )


def build_safety_prompt(question: str) -> str:
    categories = detect_risk_categories(question)
    if not categories:
        return (
            "回答末尾自然保留一句边界提醒：内容仅供健康科普参考，不能替代医生面诊。"
        )
    if "急症" in categories:
        return (
            "问题包含急症风险信号时，不要展开复杂自我诊断流程；先提醒立即急诊/急救，"
            "再简短说明为什么不能等待线上判断。"
        )
    return (
        "问题涉及用药、诊断、治疗或特殊人群时，必须避免给出确定剂量、处方或诊断结论；"
        "只说明一般判断思路和需要向医生确认的信息，并提醒线下面诊。"
    )

