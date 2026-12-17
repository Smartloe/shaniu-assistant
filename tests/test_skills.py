import asyncio
from pathlib import Path

from app.scheduler import JobStore, Scheduler
from app.skills import load_skills
from app.tools import ToolRegistry

REPO_SKILLS = Path(__file__).resolve().parent.parent / "skills"


def run(coro):
    return asyncio.run(coro)


def write_skill(base: Path, name: str, tools_code: str, md: str = "# 测试技能\n\n说明。\n") -> None:
    d = base / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(md, encoding="utf-8")
    (d / "tools.py").write_text(tools_code, encoding="utf-8")


def test_load_skills_with_isolation(tmp_path):
    write_skill(
        tmp_path,
        "good",
        """
async def _echo(args):
    return "echo:" + str(args.get("text", ""))

TOOLS = [{
    "name": "echo_tool",
    "description": "回声",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
    "func": _echo,
}]
""",
    )
    write_skill(tmp_path, "broken", "raise RuntimeError('boom')\n")
    (tmp_path / "no_tools").mkdir()  # 无 tools.py，应跳过

    registry = ToolRegistry()
    result = load_skills(tmp_path, registry)
    assert [s.name for s in result.skills] == ["测试技能"]
    assert result.errors and result.errors[0]["skill"] == "broken"
    assert "echo_tool" in registry.tools
    assert run(registry.execute("echo_tool", '{"text": "hi"}')) == "echo:hi"


def test_missing_skills_dir_is_ok(tmp_path):
    registry = ToolRegistry()
    result = load_skills(tmp_path / "nope", registry)
    assert result.skills == [] and result.errors == []


def test_daily_briefing_skill(tmp_path):
    registry = ToolRegistry()
    result = load_skills(REPO_SKILLS, registry)
    assert any("每日简报" in s.name for s in result.skills)
    assert "daily_briefing" in registry.tools

    job_store = JobStore(str(tmp_path / "j.db"))
    scheduler = Scheduler(job_store)
    from datetime import timedelta

    from app.scheduler import now_local

    job_store.add("conv1", "晨会", now_local() + timedelta(hours=1))
    text = run(
        registry.execute(
            "daily_briefing", "{}", context={"conversation_id": "conv1", "scheduler": scheduler}
        )
    )
    assert "每日简报" in text and "晨会" in text
    job_store.close()
