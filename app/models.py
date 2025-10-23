# -*- coding: utf-8 -*-
"""
@Author: Chenxr
@Date:   2025/10/23 16:51
@Last Modified by:   Chenxr
@Last Modified time: 2025/10/23 16:51
@Description: 
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

class ChatRequest(BaseModel):
    """聊天请求模型"""
    message: str = Field(..., description="用户消息")
    model: Optional[str] = Field(None, description="模型名称")
    max_tokens: Optional[int] = Field(None, description="最大令牌数")
    temperature: Optional[float] = Field(None, description="温度参数")
    conversation_id: Optional[str] = Field(None, description="会话ID")
    stream: Optional[bool] = Field(False, description="是否流式输出")
    template: Optional[str] = Field("default", description="提示词模板名称")

class ChatResponse(BaseModel):
    """聊天响应模型"""
    response: str = Field(..., description="助手回复")
    model: str = Field(..., description="使用的模型")
    tokens_used: int = Field(..., description="使用的令牌数")
    response_time: float = Field(..., description="响应时间(秒)")
    conversation_id: Optional[str] = Field(None, description="会话ID")
    timestamp: str = Field(..., description="时间戳")
    template_used: str = Field(..., description="使用的模板")

class APIKeyStatus(BaseModel):
    """API密钥状态模型"""
    api_key: str = Field(..., description="API密钥(部分隐藏)")
    status: str = Field(..., description="状态")
    response_time: float = Field(..., description="响应时间(毫秒)")
    last_checked: str = Field(..., description="最后检查时间")

class HealthCheck(BaseModel):
    """健康检查响应模型"""
    status: str = Field(..., description="服务状态")
    available_keys: int = Field(..., description="可用密钥数量")
    total_conversations: int = Field(..., description="活跃会话数量")
    timestamp: str = Field(..., description="检查时间戳")
    version: str = Field(..., description="服务版本")
    available_templates: int = Field(..., description="可用模板数量")

class ErrorResponse(BaseModel):
    """错误响应模型"""
    error: str = Field(..., description="错误信息")
    detail: Optional[str] = Field(None, description="错误详情")
    code: int = Field(..., description="错误代码")

class PromptTemplate(BaseModel):
    """提示词模板模型"""
    name: str = Field(..., description="模板名称")
    system_prompt: str = Field(..., description="系统提示词")
    temperature: float = Field(..., description="温度参数")
    description: str = Field(..., description="模板描述")

class TemplateListResponse(BaseModel):
    """模板列表响应"""
    templates: Dict[str, PromptTemplate] = Field(..., description="模板列表")
    total: int = Field(..., description="模板总数")