"""示例技能：每日简报。TOOLS 列表格式与 app/tools.py 的 Tool 一致。"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from app.tools import Tool

_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


async def _daily_briefing(args: dict) -> str:
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    lines = [
        f"📋 每日简报（{now:%Y年%m月%d日}，{_WEEKDAYS[now.weekday()]}）",
        f"🕐 当前时间：{now:%H:%M}",
        "🌤️ 天气：告诉我城市，我可以为你查询实时天气。",
    ]
    ctx = args.get("_context") or {}
    scheduler = ctx.get("scheduler")
    if scheduler is not None:
        conv_id = str(ctx.get("conversation_id") or "") or None
        jobs = scheduler.store.list(conversation_id=conv_id)
        if jobs:
            lines.append("⏰ 待办提醒：")
            for j in jobs:
                nxt = datetime.fromisoformat(j["next_run"])
                # next_run 以 UTC 存储，展示前转回本地时区（否则会差 8 小时）
                tz = ZoneInfo("Asia/Shanghai")
                nxt = nxt.astimezone(tz) if nxt.tzinfo else nxt.replace(tzinfo=tz)
                lines.append(f"  - {nxt:%H:%M}「{j['text']}」")
        else:
            lines.append("⏰ 待办提醒：暂无，今天很清爽。")
    facts = ctx.get("facts")
    if facts is not None and ctx.get("facts_recall_allowed") is not False:
        remembered = facts.all(str(ctx.get("principal") or "owner"))
        if remembered:
            lines.append(f"🧠 长期记忆：已记住 {len(remembered)} 条事实。")
    return "\n".join(lines)


TOOLS = [
    Tool(
        name="daily_briefing",
        description="生成今日简报：日期时间、天气提示与待办提醒汇总。用户要早报/简报/今日安排时使用。",
        parameters={"type": "object", "properties": {}},
        func=_daily_briefing,
    )
]
