# -*- coding: utf-8 -*-
"""
@Author: Chenxr
@Date:   2025/10/23 17:16
@Last Modified by:   Chenxr
@Last Modified time: 2025/10/23 17:16
@Description: 
"""
import logging
from typing import Dict, Any, Optional
from app.config import config
from app.models import PromptTemplate, TemplateListResponse

logger = logging.getLogger(__name__)


class TemplateManager:
	"""提示词模板管理器"""

	def __init__(self):
		self.templates = self._load_templates()
		logger.info(f"✅ 提示词模板管理器初始化完成 - 加载模板: {len(self.templates)}个")

	def _load_templates(self) -> Dict[str, PromptTemplate]:
		"""从配置加载模板"""
		templates = {}
		for template_id, template_config in config.PROMPT_TEMPLATES.items():
			templates[template_id] = PromptTemplate(
				name=template_config["name"],
				system_prompt=template_config["system_prompt"],
				temperature=template_config["temperature"],
				description=template_config["description"]
			)
		return templates

	def get_template(self, template_id: str) -> Optional[PromptTemplate]:
		"""获取指定模板"""
		template = self.templates.get(template_id)
		if not template:
			logger.warning(f"未找到模板: {template_id}，使用默认模板")
			template = self.templates.get("default")
		return template

	def get_all_templates(self) -> TemplateListResponse:
		"""获取所有模板"""
		return TemplateListResponse(
			templates=self.templates,
			total=len(self.templates)
		)

	def validate_template(self, template_id: str) -> bool:
		"""验证模板是否存在"""
		return template_id in self.templates

	def get_available_templates(self) -> list:
		"""获取可用模板列表（简化版）"""
		return [
			{
				"id": template_id,
				"name": template.name,
				"description": template.description,
				"temperature": template.temperature
			}
			for template_id, template in self.templates.items()
		]
