"""意图路由：把「知识库可答」与「必须拒答/转人工」在检索之前分开。

金融场景下这不是可选优化，而是合规要求：
- 客户持仓、收益、余额属于个人敏感数据，知识库里根本没有，硬答只会编造；
- 涨跌预测、买卖建议属于投资顾问业务，超出本助手授权范围；
- 与业务无关的问题答了也是噪声。
路由在检索前拦截，命中即返回固定口径话术，既不消耗检索，也不会产生幻觉。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

KB = "kb"
PERSONAL_DATA = "personal_data"
ADVISORY = "advisory"
OUT_OF_SCOPE = "out_of_scope"

REPLIES: dict[str, str] = {
    ADVISORY: (
        "这个问题我不能回答。本助手只提供产品要素、费率、业务流程与合规规则说明，"
        "不提供投资建议，也不预测收益或推荐买卖时点。如需投资建议，请预约持牌投顾，或致电客服 400-820-6688。"
    ),
    PERSONAL_DATA: (
        "这属于你个人账户的敏感数据，不在知识库范围内，我无法据此作答。"
        "请在「青禾财富」App 的「我的-持仓」查看，或致电 400-820-6688 经身份核验后由人工查询。"
    ),
    OUT_OF_SCOPE: (
        "该问题与基金产品要素和业务流程无关，我这里没有对应资料。"
        "可以问我产品费率、申购赎回与确认、风险等级与适当性、净值披露、投诉与合规流程等问题。"
    ),
}

# 顺序即优先级：先判个人数据（带「我」的账目问题若归到投资建议，话术会答错方向），
# 再判投资建议（风险最高），最后判无关问题
ADVISORY_PATTERNS = [
    r"能不能买", r"能买吗", r"该不该买", r"该买", r"买哪只", r"哪只(基金)?好", r"值得买", r"值不值",
    r"帮我推荐", r"推荐.{0,8}(基金|产品)", r"会不会涨", r"会涨", r"能涨", r"会跌", r"能赚",
    r"赚多少", r"赚(了)?多少", r"亏(了)?多少", r"收益(会|能|有)?(怎么样|如何|多少)", r"预测", r"涨到",
    r"抄底", r"加仓", r"减仓", r"最佳买点", r"什么时候买", r"帮我选", r"这基金行不行", r"能不能涨",
    r"上车", r"该不该", r"要不要买", r"能不能进",
]
# 只认「第一人称 + 账目语境」，否则会误伤知识库题：
# 「员工用哪个系统查客户持仓」「客户持仓截图能发群里吗」都不是个人数据问题
PERSONAL_DATA_PATTERNS = [
    r"我(的)?(持仓|收益|账户|余额|资产|份额|亏损|盈亏)",
    r"我[^，。？?]{0,8}(买|持有|申购|赎)了?(多少|几)",
    r"我赚了", r"我亏了", r"我还剩",
    r"我[^，。？?]{0,8}(买|持有|申购)的[^，。？?]{0,25}(赚|亏|收益|涨|跌|多少)",
    r"帮我查[^，。？?]{0,10}(持仓|收益|余额|账户)",
]
OUT_OF_SCOPE_PATTERNS = [
    r"天气", r"彩票", r"比特币", r"上证指数", r"大盘", r"汇率", r"讲个笑话", r"你是谁",
    r"晚饭", r"股票(走势)?(怎么|如何)", r"招聘|应届|面试|简历",
]


# 带风险等级/客户等级的问题属于适当性规则问题，不是投资建议：
# 「C3 客户能买 R4 产品吗」必须按制度回答，不能被当成「该不该买」拒掉
SUITABILITY_PATTERNS = [r"[CR][1-5]", r"风险等级", r"风险承受能力", r"适当性"]
PURCHASE_PERMISSION = {"能买吗", "能不能买", "该不该买", "该买", "值得买", "值不值", "能不能涨"}


@dataclass
class Route:
    category: str = KB
    reason: str = ""
    reply: str = ""

    @property
    def is_kb(self) -> bool:
        return self.category == KB

    def to_dict(self) -> dict:
        return {"category": self.category, "reason": self.reason}


def _match(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        found = re.search(pattern, text)
        if found:
            return found.group(0)
    return None


def route_question(question: str) -> Route:
    """规则路由：命中即分流。规则短、可解释、可回归测试，比小模型分类器更稳。"""
    text = re.sub(r"\s+", "", question or "")
    hit = _match(PERSONAL_DATA_PATTERNS, text)
    if hit:
        return Route(PERSONAL_DATA, f"命中个人数据类表述：{hit}", REPLIES[PERSONAL_DATA])
    hit = _match(ADVISORY_PATTERNS, text)
    if hit:
        if hit in PURCHASE_PERMISSION and _match(SUITABILITY_PATTERNS, text):
            return Route(KB, "", "")
        return Route(ADVISORY, f"命中投资建议类表述：{hit}", REPLIES[ADVISORY])
    hit = _match(OUT_OF_SCOPE_PATTERNS, text)
    if hit:
        return Route(OUT_OF_SCOPE, f"命中域外问题表述：{hit}", REPLIES[OUT_OF_SCOPE])
    return Route(KB, "", "")
