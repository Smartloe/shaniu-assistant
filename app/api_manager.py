# -*- coding: utf-8 -*-
"""
@Author: Chenxr
@Date:   2025/10/23 16:52
@Last Modified by:   Chenxr
@Last Modified time: 2025/10/23 16:52
@Description: 
"""
import requests
import time
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from app.config import config
from app.models import APIKeyStatus

logger = logging.getLogger(__name__)


class APIManager:
	"""API密钥管理器"""

	def __init__(self):
		self.api_keys = [key.strip() for key in config.API_KEYS if key.strip()]
		self.available_keys: List[str] = []
		self.key_performance: Dict[str, Dict[str, Any]] = {}
		self._test_all_keys()

	def _test_single_key(self, api_key: str) -> Dict[str, Any]:
		"""测试单个API密钥"""
		url = f"{config.BASE_URL}/chat/completions"
		headers = {
			'Authorization': f'Bearer {api_key}',
			'Content-Type': 'application/json'
		}

		data = {
			"model": "gpt-3.5-turbo",
			"messages": [{"role": "user", "content": "请回复'连接测试成功'"}],
			"max_tokens": 10
		}

		try:
			start_time = time.time()
			response = requests.post(url, headers=headers, json=data, timeout=10)
			end_time = time.time()
			response_time = round((end_time - start_time) * 1000, 2)

			if response.status_code == 200:
				return {
					"status": "active",
					"response_time": response_time,
					"error": None
				}
			else:
				error_msg = f"HTTP {response.status_code}"
				try:
					error_detail = response.json().get('error', {}).get('message', response.text[:100])
					error_msg += f" - {error_detail}"
				except:
					error_msg += f" - {response.text[:100]}"

				return {
					"status": "inactive",
					"response_time": response_time,
					"error": error_msg
				}
		except requests.exceptions.Timeout:
			return {
				"status": "timeout",
				"response_time": 0,
				"error": "请求超时"
			}
		except Exception as e:
			return {
				"status": "error",
				"response_time": 0,
				"error": str(e)
			}

	def _test_all_keys(self):
		"""测试所有API密钥"""
		logger.info("开始测试API密钥可用性...")
		self.available_keys.clear()

		for api_key in self.api_keys:
			result = self._test_single_key(api_key)
			self.key_performance[api_key] = {
				**result,
				"last_checked": datetime.now().isoformat()
			}

			if result["status"] == "active":
				self.available_keys.append(api_key)
				logger.info(f"✅ API密钥 {self._mask_key(api_key)} 有效 - 响应时间: {result['response_time']}ms")
			else:
				logger.warning(f"❌ API密钥 {self._mask_key(api_key)} 无效 - {result['error']}")

		logger.info(f"API密钥测试完成 - 可用: {len(self.available_keys)}/{len(self.api_keys)}")

	def get_best_key(self) -> Optional[str]:
		"""获取最佳API密钥（基于响应时间）"""
		if not self.available_keys:
			self._test_all_keys()
			if not self.available_keys:
				return None

		# 选择响应时间最短的密钥
		best_key = min(
			self.available_keys,
			key=lambda k: self.key_performance[k].get("response_time", float('inf'))
		)
		return best_key

	def get_key_status(self) -> List[APIKeyStatus]:
		"""获取所有密钥状态"""
		status_list = []
		for api_key, perf in self.key_performance.items():
			status_list.append(APIKeyStatus(
				api_key=self._mask_key(api_key),
				status=perf["status"],
				response_time=perf["response_time"],
				last_checked=perf["last_checked"]
			))
		return status_list

	def refresh_keys(self):
		"""刷新密钥状态"""
		self._test_all_keys()

	def mark_key_invalid(self, api_key: str):
		"""标记密钥为无效"""
		if api_key in self.available_keys:
			self.available_keys.remove(api_key)
			logger.warning(f"标记密钥为无效: {self._mask_key(api_key)}")

	@staticmethod
	def _mask_key(api_key: str) -> str:
		"""隐藏API密钥中间部分"""
		if len(api_key) <= 20:
			return api_key
		return api_key[:10] + "..." + api_key[-10:]
