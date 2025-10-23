# -*- coding: utf-8 -*-
"""
@Author: Chenxr
@Date:   2025/10/23 16:50
@Last Modified by:   Chenxr
@Last Modified time: 2025/10/23 16:50
@Description: 
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
import uvicorn
from contextlib import asynccontextmanager

from app.config import config
from app.models import (
    ChatRequest, ChatResponse, APIKeyStatus,
    HealthCheck, ErrorResponse, TemplateListResponse
)
from app.api_manager import APIManager
from app.chat_manager import ChatManager
from app.template_manager import TemplateManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 全局变量
api_manager: APIManager = None
chat_manager: ChatManager = None
template_manager: TemplateManager = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时初始化
    global api_manager, chat_manager, template_manager
    config.validate_config()
    api_manager = APIManager()
    template_manager = TemplateManager()
    chat_manager = ChatManager(api_manager, template_manager)
    logger.info("🚀 智能助手服务启动成功")
    yield
    # 关闭时清理
    logger.info("🛑 智能助手服务关闭")

# 创建FastAPI应用
app = FastAPI(
    title="Smart Assistant API",
    description="基于FastAPI和LangChain的智能助手，支持多种提示词模板",
    version="0.2.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_model=dict)
async def root():
    """根端点"""
    return {
        "message": "Shaniu Assistant API 服务运行中",
        "status": "active",
        "version": "0.2.0",
        "features": ["多模板支持", "对话记忆", "API密钥轮换"]
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """聊天端点"""
    try:
        result = chat_manager.send_chat_request(request)
        return ChatResponse(**result)
    except Exception as e:
        logger.error(f"聊天请求失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/keys/status", response_model=list[APIKeyStatus])
async def get_keys_status():
    """获取API密钥状态"""
    return api_manager.get_key_status()

@app.post("/keys/refresh")
async def refresh_keys():
    """刷新API密钥状态"""
    api_manager.refresh_keys()
    return {
        "message": "API密钥状态已刷新",
        "available_keys": len(api_manager.available_keys)
    }

@app.get("/conversations")
async def get_conversations():
    """获取所有对话会话"""
    return chat_manager.get_all_conversations()

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """删除特定对话历史"""
    if chat_manager.delete_conversation(conversation_id):
        return {"message": f"对话 {conversation_id} 已删除"}
    else:
        raise HTTPException(status_code=404, detail="对话不存在")

@app.get("/templates", response_model=TemplateListResponse)
async def get_all_templates():
    """获取所有提示词模板"""
    return template_manager.get_all_templates()

@app.get("/templates/available")
async def get_available_templates():
    """获取可用模板列表（简化版）"""
    return {
        "templates": template_manager.get_available_templates(),
        "total": len(template_manager.templates)
    }

@app.get("/templates/{template_id}")
async def get_template(template_id: str):
    """获取特定模板详情"""
    template = template_manager.get_template(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="模板不存在")
    return template

@app.get("/health", response_model=HealthCheck)
async def health_check():
    """健康检查端点"""
    return HealthCheck(
        status="healthy",
        available_keys=len(api_manager.available_keys),
        total_conversations=len(chat_manager.get_all_conversations()["conversation_ids"]),
        timestamp=__import__("datetime").datetime.now().isoformat(),
        version="0.2.0",
        available_templates=len(template_manager.templates)
    )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理"""
    logger.error(f"全局异常: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": "内部服务器错误", "detail": str(exc), "code": 500}
    )

def main():
    """主函数"""
    uvicorn.run(
        "app.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG,
        log_level="info"
    )

if __name__ == "__main__":
    main()