"""技能插件系统：扫描 skills/ 目录，动态加载每个技能的工具。

技能目录结构：
    skills/<skill_name>/
        SKILL.md    # 技能说明（首个标题为名称）
        tools.py    # 暴露 TOOLS 列表，元素为 app.tools.Tool 或等价 dict

单个技能加载失败只记录错误，不影响主服务与其他技能。
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from app.tools import Tool, ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class SkillInfo:
    name: str
    description: str = ""
    tools: list[str] = field(default_factory=list)


@dataclass
class SkillLoadResult:
    skills: list[SkillInfo] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)


def _parse_skill_md(path: Path, fallback_name: str) -> tuple[str, str]:
    name, description = fallback_name, ""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return name, description
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and name == fallback_name:
            name = stripped[2:].strip() or fallback_name
        elif stripped and not stripped.startswith("#") and not description:
            description = stripped
            break
    return name, description


def _normalize_tool(raw: object) -> Tool:
    if isinstance(raw, Tool):
        return raw
    if isinstance(raw, dict):
        return Tool(
            name=str(raw["name"]),
            description=str(raw.get("description", "")),
            parameters=raw.get("parameters") or {"type": "object", "properties": {}},
            func=raw["func"],
        )
    raise TypeError(f"不支持的工具定义类型: {type(raw).__name__}")


def _load_skill_tools(skill_dir: Path) -> list[Tool]:
    module_name = f"shaniu_skill_{skill_dir.name}"
    spec = importlib.util.spec_from_file_location(module_name, skill_dir / "tools.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载技能模块: {skill_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    raw_tools = getattr(module, "TOOLS", None)
    if raw_tools is None:
        raise AttributeError("tools.py 未暴露 TOOLS 列表")
    return [_normalize_tool(t) for t in raw_tools]


def load_skills(skills_dir: str | Path, registry: ToolRegistry) -> SkillLoadResult:
    """把 skills_dir 下所有技能的工具注册进 registry；失败技能隔离并记录。"""
    result = SkillLoadResult()
    base = Path(skills_dir)
    if not base.is_dir():
        logger.info("技能目录不存在，跳过加载: %s", base)
        return result
    for skill_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        if not (skill_dir / "tools.py").exists():
            continue
        try:
            tools = _load_skill_tools(skill_dir)
            for tool in tools:
                registry.register(tool)
            name, description = _parse_skill_md(skill_dir / "SKILL.md", skill_dir.name)
            result.skills.append(
                SkillInfo(name=name, description=description, tools=[t.name for t in tools])
            )
            logger.info("技能已加载: %s（工具: %s）", name, [t.name for t in tools])
        except Exception as exc:
            logger.warning("技能加载失败（已隔离）: %s: %s", skill_dir.name, exc)
            result.errors.append({"skill": skill_dir.name, "error": f"{type(exc).__name__}: {exc}"})
    return result
