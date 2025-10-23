# -*- coding: utf-8 -*-
"""
@Author: Chenxr
@Date:   2025/10/23 16:56
@Last Modified by:   Chenxr
@Last Modified time: 2025/10/23 16:56
@Description: 
"""
import requests
import time
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from app.config import config
from app.models import ChatRequest
from app.api_manager import APIManager
from app.template_manager import TemplateManager

logger = logging.getLogger(__name__)

# 全局对话记忆存储
conversation_memory: Dict[str, list] = {}


class ChatManager:
	"""聊天管理器"""

	def __init__(self, api_manager: APIManager, template_manager: TemplateManager):
		self.api_manager = api_manager
		self.template_manager = template_manager

	def send_chat_request(self, request: ChatRequest) -> Dict[str, Any]:
		"""发送聊天请求"""
		api_key = self.api_manager.get_best_key()
		if not api_key:
			raise Exception("没有可用的API密钥，请检查配置")

		url = f"{config.BASE_URL}/chat/completions"
		headers = {
			'Authorization': f'Bearer {api_key}',
			'Content-Type': 'application/json'
		}

		# 获取模板配置
		template = self.template_manager.get_template(request.template or "default")
		if not template:
			raise Exception(f"模板 '{request.template}' 不存在")

		# 构建消息
		messages = self._build_messages(request, template)

		# 使用模板的温度设置，除非用户明确指定
		temperature = request.temperature if request.temperature is not None else template.temperature

		data = {
			"model": request.model or config.MODEL,
			"messages": messages,
			"max_tokens": request.max_tokens or config.MAX_TOKENS,
			"temperature": temperature
		}

		# 添加流式输出支持
		if request.stream:
			data["stream"] = True

		try:
			start_time = time.time()
			response = requests.post(url, headers=headers, json=data, timeout=config.REQUEST_TIMEOUT)
			end_time = time.time()
			response_time = round(end_time - start_time, 2)

			if response.status_code == 200:
				return self._handle_success_response(response, response_time, request, api_key, template)
			else:
				return self._handle_error_response(response, api_key)

		except requests.exceptions.Timeout:
			logger.error(f"请求超时 - 密钥: {self.api_manager._mask_key(api_key)}")
			self.api_manager.mark_key_invalid(api_key)
			raise Exception("请求超时，请稍后重试")
		except Exception as e:
			logger.error(f"请求错误: {str(e)} - 密钥: {self.api_manager._mask_key(api_key)}")
			self.api_manager.mark_key_invalid(api_key)
			raise Exception(f"请求失败: {str(e)}")

	def _build_messages(self, request: ChatRequest, template: Any) -> list:
		"""构建消息列表"""
		messages = [{"role": "system", "content": template.system_prompt}]

		# 添加对话历史
		if request.conversation_id and request.conversation_id in conversation_memory:
			messages.extend(conversation_memory[request.conversation_id])

		messages.append({"role": "user", "content": request.message})
		return messages

	def _handle_success_response(self, response: requests.Response, response_time: float,
	                             request: ChatRequest, api_key: str, template: Any) -> Dict[str, Any]:
		"""处理成功响应"""
		result = response.json()
		choice = result['choices'][0]
		message = choice['message']['content']
		usage = result.get('usage', {})

		# 更新对话历史
		if request.conversation_id:
			if request.conversation_id not in conversation_memory:
				conversation_memory[request.conversation_id] = []

			# 添加用户消息和助手回复到历史
			conversation_memory[request.conversation_id].extend([
				{"role": "user", "content": request.message},
				{"role": "assistant", "content": message}
			])

			# 限制历史记录长度
			if len(conversation_memory[request.conversation_id]) > config.MAX_CONVERSATION_HISTORY:
				conversation_memory[request.conversation_id] = conversation_memory[request.conversation_id][
					-config.MAX_CONVERSATION_HISTORY:]

		template_name = template.name if hasattr(template, 'name') else request.template or "default"

		logger.info(
			f"聊天请求成功 - 模板: {template_name} - 会话: {request.conversation_id or '新会话'} - 令牌使用: {usage.get('total_tokens', 0)}")

		return {
			"response": message,
			"model": result.get('model', request.model or config.MODEL),
			"tokens_used": usage.get('total_tokens', 0),
			"response_time": response_time,
			"conversation_id": request.conversation_id,
			"timestamp": datetime.now().isoformat(),
			"template_used": template_name
		}

	def _handle_error_response(self, response: requests.Response, api_key: str) -> Dict[str, Any]:
		"""处理错误响应"""
		error_msg = f"API返回错误: {response.status_code}"
		try:
			error_detail = response.json()
			if 'error' in error_detail:
				error_msg += f" - {error_detail['error'].get('message', str(error_detail))}"
			else:
				error_msg += f" - {error_detail}"
		except:
			error_msg += f" - {response.text[:200]}"

		logger.error(f"{error_msg} - 密钥: {self.api_manager._mask_key(api_key)}")

		# 标记密钥为无效
		self.api_manager.mark_key_invalid(api_key)
		raise Exception(error_msg)

	def get_conversation(self, conversation_id: str) -> Optional[list]:
		"""获取特定对话历史"""
		return conversation_memory.get(conversation_id)

	def delete_conversation(self, conversation_id: str) -> bool:
		"""删除对话历史"""
		if conversation_id in conversation_memory:
			del conversation_memory[conversation_id]
			logger.info(f"删除对话历史: {conversation_id}")
			return True
		return False

	def get_all_conversations(self) -> Dict[str, Any]:
		"""获取所有对话统计"""
		return {
			"total_conversations": len(conversation_memory),
			"conversation_ids": list(conversation_memory.keys())
		}
