"""FastAPI 入口：聊天、工具调用、语音、长期记忆、定时提醒、技能、多渠道 Webhook 与 Web UI。"""

from __future__ import annotations

import base64
import hmac
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.channels import InboundMessage
from app.channels import dingtalk as dingtalk_ch
from app.channels import feishu as feishu_ch
from app.channels import qq as qq_ch
from app.channels import wechat as wechat_ch
from app.channels import wecom as wecom_ch
from app.channels.dingtalk import DingTalkClient
from app.channels.feishu import FeishuClient
from app.channels.policy import (
    MODES,
    GroupEvent,
    GroupPolicy,
    PolicyEngine,
    PolicyStore,
    parse_owner_ids,
)
from app.channels.qq import OneBotClient, QQBotClient
from app.channels.wechat import WeChatClient
from app.channels.wechat_ilink import CredentialStore, ILinkClient, ILinkService
from app.channels.wecom import WeComClient
from app.events import EventBus, FastPathRules, SpillStore, Trigger
from app.llm import ChatResult, LLMClient, LLMError
from app.longterm import OWNER_PRINCIPAL, FactStore, make_longterm_tools
from app.memory import ConversationStore
from app.persona import Persona, SessionState
from app.router import Router, format_reply, speculative_worth_delivering
from app.scheduler import JobStore, Scheduler, compute_next_run, make_scheduler_tools
from app.settings import Settings, load_settings
from app.skills import load_skills
from app.tools import (
    ToolRegistry,
    TurnGate,
    default_registry,
    make_read_spill_tool,
    make_tool_result_handler,
)
from app.voice import AUDIO_CONTENT_TYPES, VoiceClient, VoiceError
from app.watchdog import Watchdog
from app.worker import WorkerManager

STATIC_DIR = Path(__file__).parent / "static"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户消息")
    conversation_id: str | None = Field(None, description="会话 ID，留空则新建")
    model: str | None = Field(None, description="指定模型（可选）")
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    use_tools: bool = Field(True, description="是否允许模型调用工具（时间/计算器/天气/搜索）")


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    model: str | None = None
    provider: str | None = None
    tokens_used: int = 0
    tools_used: list[str] = []
    energy: int = 100
    mode: str = "human"
    timestamp: str


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, description="要合成语音的文本")
    voice: str | None = Field(None, description="音色（可选，默认取配置 TTS_VOICE）")
    response_format: str = Field("mp3", description="音频格式：mp3/opus/aac/flac/wav/pcm")


class ReminderRequest(BaseModel):
    text: str = Field(..., min_length=1, description="提醒内容")
    conversation_id: str = Field("default", description="提醒投递到的会话")
    delay_minutes: float | None = Field(None, description="多少分钟后提醒")
    at_time: str | None = Field(None, description="提醒时刻 HH:MM")
    run_at: str | None = Field(None, description="提醒时间 ISO 格式")
    repeat: str = Field("none", description="none 或 daily")


class PolicyRequest(BaseModel):
    mode: str = Field(..., description="mention/keyword/always/proactive/silent")
    keywords: list[str] | None = Field(None, description="触发词列表")
    cooldown_seconds: float | None = Field(None, ge=0)
    max_replies_per_hour: int | None = Field(None, ge=0)
    proactive_threshold: float | None = Field(None, ge=0.0, le=1.0)


class WebhookRequest(BaseModel):
    message: str | None = Field(None, description="消息文本（与 text 二选一）")
    text: str | None = Field(None, description="消息文本（与 message 二选一）")
    user_id: str | None = Field(None, description="渠道侧用户 ID")
    conversation_id: str | None = Field(None, description="会话 ID，留空则按渠道+用户生成")
    is_group: bool = Field(False, description="是否群聊（走群聊策略管线，不注入/不查询长期事实）")
    group_id: str | None = Field(None, description="群聊 ID（is_group 时必填，策略按群生效）")
    mentions: list[str] = Field(
        default_factory=list, description="被 @ 的对象标识（Telegram 机器人被 @ 时传 telegram-bot）"
    )
    is_reply_to_bot: bool = Field(False, description="是否回复机器人消息")
    defer_reply_record: bool = Field(
        False,
        description="群回复计数推迟到调用方发送成功后回执"
        "（POST /webhook/{channel}/delivered），发送失败不消耗每小时上限",
    )


class DeliveredRequest(BaseModel):
    group_id: str = Field(..., description="已成功送达群回复的群聊 ID")


class BootRequest(BaseModel):
    password: str


def create_app(
    settings: Settings,
    llm: LLMClient,
    store: ConversationStore,
    persona: Persona | None = None,
    tools: ToolRegistry | None = None,
    voice: VoiceClient | None = None,
    facts: FactStore | None = None,
    scheduler: Scheduler | None = None,
    skills_dir: str | None = None,
    channel_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    persona = persona or Persona(settings.boot_password)
    facts = facts or FactStore(settings.db_path)

    # Super-agent v3：事件总线 + Spill 存储 + Worker 管理 + Router + Watchdog
    spill_store = SpillStore(settings.db_path)
    # 回合落库串行化：异步结果等发起回合落库后再追加，保历史顺序
    turn_gate = TurnGate()
    event_bus = EventBus(rules=FastPathRules(accept_sources={"web", "scheduler"}))
    worker_manager = WorkerManager(settings.db_path)
    router = Router(
        bus=event_bus,
        workers=worker_manager,
        spills=spill_store,
        simple_max_chars=settings.router_simple_max_chars,
        spill_budget_chars=settings.spill_inline_budget_chars,
    )

    def _infra_problems() -> list[str]:
        problems: list[str] = []
        for provider in llm.provider_status():
            if not provider.get("available", True):
                problems.append(f"模型服务商 {provider.get('name')} 当前不可用")
        try:
            facts.all()
        except Exception as exc:
            problems.append(f"数据库不可达：{exc}")
        return problems

    watchdog = Watchdog(
        settings.db_path,
        worker_manager,
        stale_seconds=settings.watchdog_stale_seconds,
        max_failures=settings.watchdog_max_failures,
        interval_seconds=settings.watchdog_interval_seconds,
        infra_check=_infra_problems,
    )

    def _on_reminder_fire(job: dict) -> None:
        conv_id = job["conversation_id"] or "default"
        store.ensure_conversation(conv_id)
        store.append(conv_id, "assistant", f"⏰ 提醒：{job['text']}")
        # 提醒到期也是环境事件：转成 Trigger 入总线供 Router/Watchdog 观测
        trigger = Trigger(
            source="scheduler",
            kind="reminder",
            text=str(job["text"]),
            thread_id=conv_id,
            meta={"explicit_request": True},
        )
        try:
            import asyncio

            asyncio.get_running_loop().create_task(event_bus.publish(trigger))
        except RuntimeError:
            pass

    if scheduler is None:
        scheduler = Scheduler(
            JobStore(settings.db_path),
            on_fire=_on_reminder_fire,
            poll_seconds=settings.scheduler_poll_seconds,
        )
    elif scheduler.on_fire is None:
        scheduler.on_fire = _on_reminder_fire

    if tools is None and settings.tools_enabled:
        tools = default_registry()
    skill_result = None
    if tools is not None:
        for tool in make_longterm_tools(facts):
            tools.register(tool)
        for tool in make_scheduler_tools(scheduler):
            tools.register(tool)
        tools.register(make_read_spill_tool(spill_store))
        skill_result = load_skills(skills_dir or settings.skills_dir, tools)
    # Spill 替换的前提是模型真能调用 read_spill：工具关闭或注册表缺失时
    # Router 保留全文传递，避免长消息被截成无法展开的摘要（Codex PR #3 P2）。
    router.spill_reader_available = bool(
        settings.tools_enabled and tools is not None and "read_spill" in tools.tools
    )

    if voice is None:
        voice = VoiceClient(
            providers=settings.providers,
            asr_model=settings.asr_model,
            tts_model=settings.tts_model,
            tts_voice=settings.tts_voice,
            timeout=settings.request_timeout,
        )

    # 多渠道客户端（未配置凭证时对应端点返回 503，不影响其他功能）
    feishu_client = FeishuClient(
        settings.feishu_app_id,
        settings.feishu_app_secret,
        settings.feishu_verification_token,
        settings.feishu_encrypt_key,
        transport=channel_transport,
    )
    qq_client = QQBotClient(
        settings.qq_bot_app_id, settings.qq_bot_secret, transport=channel_transport
    )
    onebot_client = OneBotClient(
        settings.onebot_api_base, settings.onebot_access_token, transport=channel_transport
    )
    wechat_client = WeChatClient(
        settings.wechat_token,
        settings.wechat_app_id,
        settings.wechat_app_secret,
        transport=channel_transport,
    )
    wecom_client = WeComClient(
        settings.wecom_corp_id,
        settings.wecom_secret,
        settings.wecom_token,
        settings.wecom_encoding_aes_key,
        settings.wecom_robot_webhook,
        transport=channel_transport,
    )
    dingtalk_client = DingTalkClient(
        settings.dingtalk_robot_secret, settings.dingtalk_webhook, transport=channel_transport
    )
    sessions: dict[str, SessionState] = {}
    ilink_holder: dict[str, ILinkService] = {}

    def session_of(conv_id: str) -> SessionState:
        return sessions.setdefault(conv_id, SessionState())

    async def require_api_key(x_api_key: str | None = Header(None)) -> None:
        if settings.service_api_key and x_api_key != settings.service_api_key:
            raise HTTPException(status_code=401, detail="无效的访问密钥")

    def _status_sensitive_allowed(x_api_key: str | None) -> bool:
        """状态接口敏感明细的放行条件：配置了 SERVICE_API_KEY 且请求带对了。

        配置了 key 时带错/不带直接 401（与其它管理端点一致）；未配置 key 时
        只返回计数摘要，不返回 Worker 记录/Trigger 文本/findings 明细，避免
        未认证调用方读走他人私密任务输出（Codex PR #3 P2）。
        """
        if settings.service_api_key:
            if x_api_key != settings.service_api_key:
                raise HTTPException(status_code=401, detail="无效的访问密钥")
            return True
        return False

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("傻妞服务启动 v%s，服务商: %s", __version__, [p.name for p in llm.providers])
        scheduler.start()
        if settings.superagent_enabled:
            watchdog.start()
        ilink_service = ilink_holder.get("service")
        if ilink_service is not None and ilink_service.logged_in:
            await ilink_service.client.notify(start=True)
            ilink_service.start_monitor()
        yield
        if ilink_service is not None:
            await ilink_service.stop_monitor()
        await watchdog.stop()
        await scheduler.stop()
        await llm.aclose()
        store.close()
        facts.close()
        scheduler.store.close()

    app = FastAPI(
        title="Shaniu Assistant",
        description="华人牌2060款手机傻妞 — 多模型智能助手",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def _prepare(req: ChatRequest) -> tuple[str, SessionState, str | None, str]:
        conv_id = req.conversation_id or store.create_conversation(title=req.message[:30])
        store.ensure_conversation(conv_id)
        state = session_of(conv_id)
        was_awaiting_password = state.awaiting_password
        canned = persona.handle_command(state, req.message)
        # 开机密码尝试不落库原文，避免密码随会话历史发给模型服务商
        stored_text = (
            "（开机密码已隐藏）"
            if was_awaiting_password or persona.is_boot_password(req.message)
            else req.message
        )
        return conv_id, state, canned, stored_text

    def _build_messages(
        conv_id: str,
        state: SessionState,
        user_text: str,
        principal: str = OWNER_PRINCIPAL,
        inject_facts: bool = True,
        global_context: str = "",
    ) -> list[dict]:
        # 长期事实只注入归属主体自己的；群聊不注入（回复对全群可见，防隐私外泄）
        fact_block = facts.prompt_block(principal) if inject_facts else ""
        system = persona.system_prompt(state) + fact_block
        if global_context:
            # Router 跨任务摘要（已按 principal 过滤并限长）注入系统提示，
            # 让后续会话与 Worker 能看到全局近况（Codex PR #3 P2）。
            system += "\n\n" + global_context
        messages = [{"role": "system", "content": system}]
        for item in store.history(conv_id, settings.max_history_chars):
            # 历史里若有旧版存下的开机密码原文，发送前打码（防旧库泄露）
            if item["role"] == "user" and persona.is_boot_password(item["content"]):
                item = {**item, "content": "（开机密码已隐藏）"}
            messages.append(item)
        messages.append({"role": "user", "content": user_text})
        return messages

    async def _run_chat(
        conv_id: str,
        state: SessionState,
        user_text: str,
        **kwargs,
    ) -> tuple[str, ChatResult | None]:
        # 回合闸门：本回合落库完成前，异步工具结果只排队不追加，
        # 保证历史顺序为 问题→回复→异步结果（Codex PR #3 P2）。
        # 上一回合排空未完时先等排空，避免新回合 prompt 看不到
        # 尚未送达的排队结果（Codex PR #3 P2）。
        await turn_gate.wait_idle(conv_id)
        turn_gate.begin(conv_id)
        try:
            return await _run_chat_turn(conv_id, state, user_text, **kwargs)
        finally:
            await turn_gate.end(conv_id)

    async def _run_chat_turn(
        conv_id: str,
        state: SessionState,
        user_text: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        use_tools: bool = True,
        principal: str = OWNER_PRINCIPAL,
        inject_facts: bool = True,
        facts_recall_allowed: bool = True,
        global_context: str = "",
        is_group: bool = False,
        reply_transform: Callable[[str], str] | None = None,
    ) -> tuple[str, ChatResult | None]:
        """共用聊天管线：说明书指令拦截 → 大模型（可带工具）→ 能量结算 → 落库。

        返回 (回复文本, 模型结果)；说明书固定回复时模型结果为 None。
        reply_transform 在落库前对回复做信道规范化（如 IM 群聊截断），
        保证历史里存的与实际发出的一致（Codex PR #3 P2）。
        """
        was_awaiting_password = state.awaiting_password
        canned = persona.handle_command(state, user_text)
        if canned is not None:
            # 开机密码尝试不落库原文，避免密码随会话历史发给模型服务商
            stored_text = "（开机密码已隐藏）" if was_awaiting_password else user_text
            reply = reply_transform(canned) if reply_transform else canned
            store.append(conv_id, "user", stored_text)
            store.append(conv_id, "assistant", reply)
            return reply, None
        # 非等待认证时误发开机密码原文：同样打码后再进模型与历史
        model_text = "（开机密码已隐藏）" if persona.is_boot_password(user_text) else user_text
        result = await llm.chat(
            _build_messages(
                conv_id, state, model_text, principal, inject_facts, global_context
            ),
            temperature=temperature if temperature is not None else settings.temperature,
            max_tokens=settings.max_tokens,
            model=model,
            tools=tools if (use_tools and settings.tools_enabled) else None,
            tool_context={
                "conversation_id": conv_id,
                "scheduler": scheduler,
                "facts": facts,
                "principal": principal,
                "facts_recall_allowed": facts_recall_allowed,
                "event_bus": event_bus,
                # 异步任务来源标记：群聊结果只落库不主动推送（Codex PR #3 P2）
                "is_group": is_group,
            },
        )
        alert = persona.consume_energy(state)
        reply = result.content + (f"\n\n{alert}" if alert else "")
        if reply_transform:
            reply = reply_transform(reply)
        store.append(conv_id, "user", model_text)
        store.append(conv_id, "assistant", reply)
        return reply, result

    async def _chat_on_conv(
        conv_id: str,
        text: str,
        principal: str = OWNER_PRINCIPAL,
        inject_facts: bool = True,
        facts_recall_allowed: bool = True,
        result_sink: dict | None = None,
        global_context: str = "",
        is_group: bool = False,
        reply_transform: Callable[[str], str] | None = None,
    ) -> str:
        store.ensure_conversation(conv_id)
        state = session_of(conv_id)
        try:
            reply, _result = await _run_chat(
                conv_id,
                state,
                text,
                principal=principal,
                inject_facts=inject_facts,
                facts_recall_allowed=facts_recall_allowed,
                global_context=global_context,
                is_group=is_group,
                reply_transform=reply_transform,
            )
            if result_sink is not None:
                result_sink["result"] = _result
            return reply
        except LLMError as exc:
            if result_sink is not None:
                result_sink["error"] = exc
            logger.error("渠道会话 %s 模型调用失败: %s", conv_id, exc)
            return "傻妞暂时联系不上主机，请稍后再试。"

    owner_ids_map = parse_owner_ids(settings.owner_ids)

    def _principal_for(channel: str, sender_id: str) -> str:
        """渠道发送者 → 长期事实归属主体：主人归 owner，其他人按渠道+ID 隔离。"""
        if sender_id and sender_id in owner_ids_map.get(channel, set()):
            return OWNER_PRINCIPAL
        return f"{channel}:{sender_id}"

    async def _routed_chat(
        conv_id: str,
        text: str,
        *,
        source: str,
        principal: str = OWNER_PRINCIPAL,
        inject_facts: bool = True,
        facts_recall_allowed: bool = True,
        result_sink: dict | None = None,
        is_group: bool = False,
        reply_transform: Callable[[str], str] | None = None,
    ) -> str:
        """Super-agent 入站：事件入总线 → Router 分派（直回/Worker/Thread 直通）。

        上层（渠道策略/私聊）已决定要回应，故 Trigger 标记 explicit_request，
        Fast Path 直接准入；分派失败时回退到原聊天管线，保证行为兼容。
        """
        if not settings.superagent_enabled:
            return await _chat_on_conv(
                conv_id,
                text,
                principal=principal,
                inject_facts=inject_facts,
                facts_recall_allowed=facts_recall_allowed,
                result_sink=result_sink,
                is_group=is_group,
                reply_transform=reply_transform,
            )
        # 开机密码尝试不进入 Trigger 摘要/全局 digest，避免密码随摘要扩散；
        # 等待认证期间的任何输入（包括输错的尝试）都按敏感内容打码，
        # 否则错输内容会经 digest 注入后续模型请求（Codex PR #3 P2）。
        # 认证校验必须拿到原文，故经 dispatch_text 单独传给回调处理，
        # Trigger 本身只承载打码文本。
        sensitive_input = session_of(conv_id).awaiting_password or persona.is_boot_password(text)
        trigger_text = "（开机密码已隐藏）" if sensitive_input else text
        trigger = Trigger(
            source=source,
            kind="message",
            text=trigger_text,
            thread_id=conv_id,
            meta={"explicit_request": True},
        )
        # 全局近况只注入非群聊上下文（群回复对全群可见，与长期事实同一口径：
        # 群聊不注入跨会话摘要，防私聊内容外泄）；digest 本身已按 principal 过滤。
        gctx = router.global_context(principal) if inject_facts else ""

        async def _direct(cid: str, t: str) -> str:
            return await _chat_on_conv(
                cid,
                t,
                principal=principal,
                inject_facts=inject_facts,
                facts_recall_allowed=facts_recall_allowed,
                result_sink=result_sink,
                global_context=gctx,
                is_group=is_group,
                reply_transform=reply_transform,
            )

        async def _worker(_worker_session, t: str) -> str:
            return await _chat_on_conv(
                _worker_session.conversation_id,
                t,
                principal=principal,
                inject_facts=inject_facts,
                facts_recall_allowed=facts_recall_allowed,
                result_sink=result_sink,
                global_context=gctx,
                is_group=is_group,
                reply_transform=reply_transform,
            )

        try:
            reply = await router.dispatch(
                trigger,
                conversation_id=conv_id,
                principal=principal,
                direct_fn=_direct,
                worker_fn=_worker,
                dispatch_text=text if sensitive_input else None,
            )
        except Exception as exc:
            logger.warning("Router 分派失败，回退直连管线: %s", exc)
            reply = None
        if reply is None:
            return await _direct(conv_id, text)
        return reply

    async def _draft_reply(conv_id: str, text: str, principal: str) -> str:
        """投机执行草稿：只生成不落库，达价值门槛才由调用方交付。"""
        state = session_of(conv_id)
        try:
            result = await llm.chat(
                _build_messages(conv_id, state, text, principal, inject_facts=False),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
            )
            return result.content
        except LLMError as exc:
            logger.warning("投机草稿生成失败: %s", exc)
            return ""

    async def _channel_chat(channel: str, user_id: str, text: str) -> str:
        """渠道私聊入口：会话 ID 为 f"{channel}:{user_id}"，经 Router 分派。"""
        return await _routed_chat(
            f"{channel}:{user_id}",
            text,
            source=channel,
            principal=_principal_for(channel, user_id),
        )

    # 群聊策略引擎（五种触发模式 + 频率控制 + 主人指令）
    async def _llm_judge(event: GroupEvent) -> bool:
        result = await llm.chat(
            [
                {
                    "role": "system",
                    "content": "判断这条群消息是否值得智能助手主动插话回复。只回答 yes 或 no。",
                },
                {"role": "user", "content": event.text},
            ],
            max_tokens=5,
        )
        return result.content.strip().lower().startswith("yes")

    policy_engine = PolicyEngine(
        PolicyStore(settings.db_path),
        default_mode=settings.group_default_mode,
        owner_ids=owner_ids_map,
        bot_ids={
            "feishu": settings.feishu_bot_open_id,
            "qq": "qq-bot",
            "dingtalk": "dingtalk-bot",
            "wechat": "",
            "wecom": "",
            "telegram": "telegram-bot",
        },
        llm_judge=_llm_judge if settings.proactive_llm_judge else None,
    )

    def _record_group_reply(inbound) -> None:
        """群回复成功送达后才计数（冷却/每小时上限），发送失败不消耗额度。"""
        if inbound.is_group:
            policy_engine.mark_replied(inbound.group_event())

    async def _channel_message(inbound, *, defer_reply_record: bool = False) -> str | None:
        """渠道消息统一入口：群聊先过策略（指令拦截→触发判断），私聊直接聊天。

        返回回复文本；返回 None 表示不回应（群消息已写入会话历史供上下文参考）。
        defer_reply_record=True 时不在生成回复时计数，调用方须在渠道发送
        成功后调用 _record_group_reply（或回执端点），失败则不计数。
        """
        if not inbound.is_group:
            return await _channel_chat(inbound.channel, inbound.user_id, inbound.text)
        conv_id = inbound.conversation_id
        store.ensure_conversation(conv_id)
        sender_label = inbound.sender_name or inbound.sender_id or inbound.user_id
        event = inbound.group_event()

        confirmation = policy_engine.handle_command(event)
        if confirmation is not None:
            store.append(conv_id, "user", f"[{sender_label}] {inbound.text}")
            store.append(conv_id, "assistant", confirmation)
            if not defer_reply_record:
                policy_engine.mark_replied(event)
            return confirmation

        respond, reason = await policy_engine.decide(event)
        if not respond:
            store.append(conv_id, "user", f"[{sender_label}] {inbound.text}")
            logger.debug("群聊不回应 %s: %s", conv_id, reason)
            return None
        principal = _principal_for(inbound.channel, inbound.sender_id or inbound.user_id)
        # 投机执行（v3）：主动插话先后台生成草稿，达价值门槛才交付，否则静默丢弃
        if settings.speculative_enabled and reason.startswith("proactive_score"):
            try:
                score = float(reason.split("=", 1)[1])
            except (IndexError, ValueError):
                score = 0.0
            draft = await _draft_reply(conv_id, inbound.text, principal)
            if not speculative_worth_delivering(
                draft, score=score, min_score=settings.speculative_min_score
            ):
                store.append(conv_id, "user", f"[{sender_label}] {inbound.text}")
                logger.debug("投机草稿未达门槛，静默丢弃 %s score=%.2f", conv_id, score)
                return None
            # 草稿被接受交付后与普通群回复同口径扣能量（含低能量警报）；
            # 未交付的草稿在上面已静默丢弃，不扣（Codex PR #3 P2）。
            alert = persona.consume_energy(session_of(conv_id))
            # 警报计入群聊字数上限：先给警报留预算再截断草稿，最终发出
            # 文本不超 IM_GROUP_REPLY_MAX_CHARS 且警报完整保留
            # （Codex PR #3 P2）。
            cap = settings.im_group_reply_max_chars
            if alert and cap > 0:
                budget = cap - len(alert) - 2
                if budget > 0:
                    reply = (
                        format_reply(
                            draft,
                            channel=inbound.channel,
                            is_group=True,
                            im_group_max_chars=budget,
                        )[:budget]
                        + f"\n\n{alert}"
                    )
                else:
                    reply = format_reply(
                        alert,
                        channel=inbound.channel,
                        is_group=True,
                        im_group_max_chars=cap,
                    )[:cap]
            else:
                reply = format_reply(
                    draft + (f"\n\n{alert}" if alert else ""),
                    channel=inbound.channel,
                    is_group=True,
                    im_group_max_chars=cap,
                )
            store.append(conv_id, "user", inbound.text)
            store.append(conv_id, "assistant", reply)
            if not defer_reply_record:
                policy_engine.mark_replied(event)
            return reply
        # 群聊：事实按发言者隔离存取，但不注入、不查询（回复对全群可见，防私聊事实外泄）
        # 截断在落库前完成，历史与群里实际看到的一致（Codex PR #3 P2）
        reply = await _routed_chat(
            conv_id,
            inbound.text,
            source=inbound.channel,
            principal=principal,
            inject_facts=False,
            facts_recall_allowed=False,
            is_group=True,
            reply_transform=lambda r: format_reply(
                r,
                channel=inbound.channel,
                is_group=True,
                im_group_max_chars=settings.im_group_reply_max_chars,
            ),
        )
        reply = format_reply(
            reply,
            channel=inbound.channel,
            is_group=True,
            im_group_max_chars=settings.im_group_reply_max_chars,
        )
        if not defer_reply_record:
            policy_engine.mark_replied(event)
        return reply

    # 微信官方 iLink 服务（扫码登录后长轮询监控；已有凭证时启动自动恢复）
    ilink_client = ILinkClient(
        CredentialStore(settings.wechat_ilink_credentials_path),
        base_url=settings.wechat_ilink_base_url,
        channel_version=settings.wechat_ilink_channel_version,
        transport=channel_transport,
    )

    async def _ilink_chat(inbound):
        return await _channel_message(inbound, defer_reply_record=True)

    ilink_service = ILinkService(
        ilink_client, chat_fn=_ilink_chat, on_reply_delivered=_record_group_reply
    )
    ilink_holder["service"] = ilink_service

    async def _deliver_async_result(conv_id: str, text: str) -> None:
        """异步结果主动送达：仅私聊会话尝试经原渠道发送，群聊只落库防刷屏。"""
        channel, _, user_id = conv_id.partition(":")
        if not user_id or user_id.startswith("group:"):
            return
        if channel == "feishu" and feishu_client.configured:
            await feishu_client.send_text(user_id, text, receive_id_type="open_id")
        elif channel == "qq" and onebot_client.configured and user_id.isdigit():
            await onebot_client.send_reply({"kind": "onebot_private", "id": user_id}, text)

    # 异步工具结果路由：tool_result 事件 → 落库请求会话 + 通知 Worker + 渠道送达，
    # 不再只是事件总线上的遥测（Codex PR #3 P2）。
    event_bus.subscribe(
        make_tool_result_handler(
            store, workers=worker_manager, deliver=_deliver_async_result, gate=turn_gate
        )
    )

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "healthy",
            "version": __version__,
            "providers": llm.provider_status(),
            "tools": sorted(tools.tools) if tools else [],
            "skills": [s.name for s in skill_result.skills] if skill_result else [],
            "channels": {
                "feishu": feishu_client.configured,
                "qq": qq_client.configured,
                "qq_onebot": onebot_client.configured,
                "wechat": wechat_client.configured,
                "wechat_ilink": ilink_service.logged_in,
                "wecom": wecom_client.configured,
                "wecom_robot": wecom_client.robot_configured,
                "dingtalk": dingtalk_client.outgoing_configured,
                "dingtalk_robot": dingtalk_client.robot_configured,
            },
            "memory_facts": len(facts.all()),
            "active_reminders": len(scheduler.store.list()),
            "voice": {"asr_model": settings.asr_model, "tts_model": settings.tts_model},
            "superagent": {
                "enabled": settings.superagent_enabled,
                "router_stats": dict(router.stats),
                "watchdog_last_check": watchdog.last_check_at,
                "watchdog_findings": len(watchdog.store.recent(5)),
            },
            "conversations": len(store.list_conversations()),
            "timestamp": datetime.now().isoformat(),
        }

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
    async def chat(req: ChatRequest) -> ChatResponse:
        conv_id = req.conversation_id or store.create_conversation(title=req.message[:30])
        store.ensure_conversation(conv_id)
        state = session_of(conv_id)
        # Web 入站同样入事件总线（观测/全局摘要），执行仍走原管线以保留模型元数据
        await event_bus.publish(
            Trigger(
                source="web",
                kind="message",
                # 等待认证期间的任何输入（含输错尝试）都不进事件总线原文
                text=(
                    "（开机密码已隐藏）"
                    if state.awaiting_password or persona.is_boot_password(req.message)
                    else req.message
                ),
                thread_id=conv_id,
                meta={"explicit_request": True},
            )
        )
        try:
            reply, result = await _run_chat(
                conv_id,
                state,
                req.message,
                model=req.model,
                temperature=req.temperature,
                use_tools=req.use_tools,
            )
        except LLMError as exc:
            logger.error("模型调用失败: %s", exc)
            raise HTTPException(status_code=502, detail="模型服务暂时不可用，请稍后重试") from exc
        return ChatResponse(
            response=reply,
            conversation_id=conv_id,
            model=result.model if result else None,
            provider=result.provider if result else None,
            tokens_used=result.tokens_used if result else 0,
            tools_used=result.tools_used if result else [],
            energy=state.energy,
            mode=state.mode,
            timestamp=datetime.now().isoformat(),
        )

    @app.post("/chat/stream", dependencies=[Depends(require_api_key)])
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        conv_id, state, canned, stored_text = _prepare(req)

        async def events() -> AsyncIterator[str]:
            # 回合闸门与 _run_chat 同口径：流式回合落库前异步结果只排队，
            # 避免 /chat/stream 带工具时结果抢在问题/回复之前进历史
            # （Codex PR #3 P2）；排空未完先等排空再开始本回合。
            await turn_gate.wait_idle(conv_id)
            turn_gate.begin(conv_id)
            try:
                def sse(payload: dict) -> str:
                    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                yield sse({"type": "meta", "conversation_id": conv_id})
                if canned is not None:
                    store.append(conv_id, "user", stored_text)
                    store.append(conv_id, "assistant", canned)
                    yield sse({"type": "delta", "content": canned})
                    yield sse({"type": "done", "energy": state.energy, "mode": state.mode})
                    return
                tools_used: list[str] = []
                if req.use_tools and settings.tools_enabled and tools is not None:
                    # 带工具的请求走工具循环（与 /chat 一致），拿到完整回复后
                    # 再分片以 SSE delta 发出，避免流式路径绕过工具执行。
                    try:
                        result = await llm.chat(
                            _build_messages(conv_id, state, req.message),
                            temperature=req.temperature
                            if req.temperature is not None
                            else settings.temperature,
                            max_tokens=settings.max_tokens,
                            model=req.model,
                            tools=tools,
                            tool_context={
                                "conversation_id": conv_id,
                                "scheduler": scheduler,
                                "facts": facts,
                                "principal": OWNER_PRINCIPAL,
                                "event_bus": event_bus,
                            },
                        )
                    except LLMError as exc:
                        logger.error("流式模型调用失败: %s", exc)
                        yield sse({"type": "error", "detail": "模型服务暂时不可用，请稍后重试"})
                        return
                    reply = result.content
                    tools_used = result.tools_used
                    for start in range(0, len(reply), 24):
                        yield sse({"type": "delta", "content": reply[start : start + 24]})
                else:
                    collected: list[str] = []
                    try:
                        async for delta in llm.stream_chat(
                            _build_messages(conv_id, state, req.message),
                            temperature=req.temperature
                            if req.temperature is not None
                            else settings.temperature,
                            max_tokens=settings.max_tokens,
                            model=req.model,
                        ):
                            collected.append(delta)
                            yield sse({"type": "delta", "content": delta})
                    except LLMError as exc:
                        logger.error("流式模型调用失败: %s", exc)
                        yield sse({"type": "error", "detail": "模型服务暂时不可用，请稍后重试"})
                        return
                    reply = "".join(collected)
                alert = persona.consume_energy(state)
                if alert:
                    reply += f"\n\n{alert}"
                    yield sse({"type": "delta", "content": f"\n\n{alert}"})
                store.append(conv_id, "user", req.message)
                store.append(conv_id, "assistant", reply)
                yield sse(
                    {
                        "type": "done",
                        "energy": state.energy,
                        "mode": state.mode,
                        "tools_used": tools_used,
                    }
                )
            finally:
                await turn_gate.end(conv_id)

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/voice/transcribe", dependencies=[Depends(require_api_key)])
    async def voice_transcribe(file: Annotated[UploadFile, File()]) -> dict:
        audio = await file.read()
        if not audio:
            raise HTTPException(status_code=422, detail="音频文件为空")
        try:
            text = await voice.transcribe(
                audio,
                filename=file.filename or "audio.mp3",
                content_type=file.content_type or "audio/mpeg",
            )
        except VoiceError as exc:
            logger.error("语音转写失败: %s", exc)
            raise HTTPException(status_code=502, detail="语音转写服务暂时不可用") from exc
        return {"text": text}

    @app.post("/voice/speak", dependencies=[Depends(require_api_key)])
    async def voice_speak(req: SpeakRequest) -> Response:
        fmt = req.response_format.lower()
        if fmt not in AUDIO_CONTENT_TYPES:
            raise HTTPException(status_code=422, detail=f"不支持的音频格式: {fmt}")
        try:
            audio = await voice.synthesize(req.text, voice=req.voice, response_format=fmt)
        except VoiceError as exc:
            logger.error("语音合成失败: %s", exc)
            raise HTTPException(status_code=502, detail="语音合成服务暂时不可用") from exc
        return Response(content=audio, media_type=AUDIO_CONTENT_TYPES[fmt])

    @app.post("/voice/chat", dependencies=[Depends(require_api_key)])
    async def voice_chat(
        file: Annotated[UploadFile, File()],
        conversation_id: Annotated[str | None, Form()] = None,
    ) -> dict:
        """音频 → 转写 → 傻妞人格处理（含工具调用）→ 文本回复 + 合成音频（base64）。"""
        audio = await file.read()
        if not audio:
            raise HTTPException(status_code=422, detail="音频文件为空")
        try:
            transcript = await voice.transcribe(
                audio,
                filename=file.filename or "audio.mp3",
                content_type=file.content_type or "audio/mpeg",
            )
        except VoiceError as exc:
            logger.error("语音转写失败: %s", exc)
            raise HTTPException(status_code=502, detail="语音转写服务暂时不可用") from exc

        conv_id = conversation_id or store.create_conversation(title=transcript[:30])
        store.ensure_conversation(conv_id)
        state = session_of(conv_id)
        try:
            reply, result = await _run_chat(conv_id, state, transcript)
        except LLMError as exc:
            logger.error("模型调用失败: %s", exc)
            raise HTTPException(status_code=502, detail="模型服务暂时不可用，请稍后重试") from exc

        audio_b64 = ""
        audio_error = None
        try:
            audio_b64 = base64.b64encode(await voice.synthesize(reply)).decode("ascii")
        except VoiceError as exc:
            logger.warning("语音合成失败，仅返回文本: %s", exc)
            audio_error = "语音合成服务暂时不可用，已返回文本回复"

        return {
            "transcript": transcript,
            "response": reply,
            "conversation_id": conv_id,
            "model": result.model if result else None,
            "tools_used": result.tools_used if result else [],
            "energy": state.energy,
            "mode": state.mode,
            "audio_base64": audio_b64,
            "audio_format": "mp3",
            "audio_error": audio_error,
            "timestamp": datetime.now().isoformat(),
        }

    @app.post("/session/{conversation_id}/boot", dependencies=[Depends(require_api_key)])
    async def boot(conversation_id: str, body: BootRequest) -> dict:
        store.ensure_conversation(conversation_id)
        state = session_of(conversation_id)
        persona.handle_command(state, "开机")
        reply = persona.handle_command(state, body.password)
        return {"booted": state.booted, "reply": reply, "illegal_ops": state.illegal_ops}

    @app.get("/conversations", dependencies=[Depends(require_api_key)])
    async def conversations() -> dict:
        items = store.list_conversations()
        return {"total": len(items), "conversations": items}

    @app.delete("/conversations/{conversation_id}", dependencies=[Depends(require_api_key)])
    async def delete_conversation(conversation_id: str) -> dict:
        sessions.pop(conversation_id, None)
        if store.delete_conversation(conversation_id):
            # 同步清理该会话的 Spill 存档与 Router 全局摘要条目，避免已删
            # 会话的长消息全文/摘要残留并继续注入后续上下文（Codex PR #3 P2）
            spill_store.delete_for_conversation(conversation_id)
            router.forget_conversation(conversation_id)
            return {"message": f"对话 {conversation_id} 已删除"}
        raise HTTPException(status_code=404, detail="对话不存在")

    @app.get("/memory/facts", dependencies=[Depends(require_api_key)])
    async def list_facts() -> dict:
        items = facts.all()
        return {"total": len(items), "facts": items}

    @app.delete("/memory/facts/{key}", dependencies=[Depends(require_api_key)])
    async def delete_fact(key: str) -> dict:
        if facts.delete(key):
            return {"message": f"已忘记：{key}"}
        raise HTTPException(status_code=404, detail="事实不存在")

    @app.get("/reminders", dependencies=[Depends(require_api_key)])
    async def list_reminders(conversation_id: str | None = None) -> dict:
        items = scheduler.store.list(conversation_id=conversation_id)
        return {"total": len(items), "reminders": items}

    @app.post("/reminders", dependencies=[Depends(require_api_key)])
    async def create_reminder(req: ReminderRequest) -> dict:
        try:
            next_run = compute_next_run(
                delay_minutes=req.delay_minutes, at_time=req.at_time, run_at=req.run_at
            )
            job_id = scheduler.store.add(req.conversation_id, req.text, next_run, req.repeat)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"提醒参数不合法：{exc}") from exc
        return {"id": job_id, "next_run": next_run.isoformat(), "repeat": req.repeat}

    @app.delete("/reminders/{job_id}", dependencies=[Depends(require_api_key)])
    async def delete_reminder(job_id: int) -> dict:
        if scheduler.store.cancel(job_id):
            return {"message": f"提醒 #{job_id} 已取消"}
        raise HTTPException(status_code=404, detail="提醒不存在或已失效")

    @app.get("/reminders/due", dependencies=[Depends(require_api_key)])
    async def due_reminders(limit: int = 50) -> dict:
        items = scheduler.store.events(limit=limit)
        return {"total": len(items), "events": items}

    @app.get("/skills", dependencies=[Depends(require_api_key)])
    async def list_skills() -> dict:
        if skill_result is None:
            return {"skills": [], "errors": []}
        return {
            "skills": [
                {"name": s.name, "description": s.description, "tools": s.tools}
                for s in skill_result.skills
            ],
            "errors": skill_result.errors,
        }

    @app.post("/webhook/{channel}", dependencies=[Depends(require_api_key)])
    async def webhook(channel: str, req: WebhookRequest) -> dict:
        """通用渠道 Webhook：统一走傻妞人格 + 聊天管线，返回文本回复。"""
        text = (req.message or req.text or "").strip()
        if not text:
            raise HTTPException(status_code=422, detail="消息为空")
        if req.is_group:
            # 群聊走统一策略管线：主人指令 → 触发模式/冷却/上限判断 → 回复或静默
            group_id = req.group_id or (req.conversation_id or "").removeprefix(f"{channel}:")
            if not group_id:
                raise HTTPException(status_code=422, detail="群聊消息缺少 group_id")
            inbound = InboundMessage(
                channel=channel,
                user_id=req.user_id or "anonymous",
                text=text,
                group_id=group_id,
                mentions=list(req.mentions),
                is_reply_to_bot=req.is_reply_to_bot,
                sender_id=req.user_id or "",
            )
            reply = await _channel_message(inbound, defer_reply_record=req.defer_reply_record)
            state = session_of(inbound.conversation_id)
            return {
                "channel": channel,
                "conversation_id": inbound.conversation_id,
                "response": reply or "",
                "skipped": reply is None,
                "reply_record_pending": bool(req.defer_reply_record and reply is not None),
                "tools_used": [],
                "energy": state.energy,
                "mode": state.mode,
                "timestamp": datetime.now().isoformat(),
            }
        conv_id = req.conversation_id or f"{channel}:{req.user_id or 'anonymous'}"
        store.ensure_conversation(conv_id)
        state = session_of(conv_id)
        principal = _principal_for(channel, req.user_id or "anonymous")
        if settings.superagent_enabled:
            # 私聊（含 Telegram）统一经 Router 分派（Codex PR #3 P2）；
            # result_sink 带回模型结果以保留 tools_used / 502 语义。
            sink: dict = {}
            reply = await _routed_chat(
                conv_id,
                text,
                source=channel,
                principal=principal,
                inject_facts=True,
                facts_recall_allowed=True,
                result_sink=sink,
            )
            if "error" in sink:
                raise HTTPException(
                    status_code=502, detail="模型服务暂时不可用，请稍后重试"
                ) from sink["error"]
            result = sink.get("result")
        else:
            try:
                reply, result = await _run_chat(
                    conv_id,
                    state,
                    text,
                    principal=principal,
                    inject_facts=True,
                    facts_recall_allowed=True,
                )
            except LLMError as exc:
                logger.error("模型调用失败: %s", exc)
                raise HTTPException(
                    status_code=502, detail="模型服务暂时不可用，请稍后重试"
                ) from exc
        return {
            "channel": channel,
            "conversation_id": conv_id,
            "response": reply,
            "tools_used": result.tools_used if result else [],
            "energy": state.energy,
            "mode": state.mode,
            "timestamp": datetime.now().isoformat(),
        }

    @app.post("/webhook/{channel}/delivered", dependencies=[Depends(require_api_key)])
    async def webhook_delivered(channel: str, req: DeliveredRequest) -> dict:
        """通用 Webhook 群回复送达回执：发送成功后才计入冷却/每小时上限。"""
        inbound = InboundMessage(channel=channel, user_id="", text="", group_id=req.group_id)
        _record_group_reply(inbound)
        return {"channel": channel, "group_id": req.group_id, "recorded": True}

    # ---------------------------------------------------------------- 飞书

    @app.post("/channels/feishu/events")
    async def feishu_events(request: Request) -> dict:
        if not feishu_client.configured:
            raise HTTPException(status_code=503, detail="飞书渠道未配置")
        body = await request.json()
        try:
            body = feishu_ch.decrypt_body(body, feishu_client.encrypt_key)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=f"飞书事件解密失败：{exc}") from exc
        if feishu_ch.is_url_verification(body):
            if not feishu_ch.verify_token(body, feishu_client.verification_token):
                raise HTTPException(status_code=403, detail="飞书 Verification Token 不匹配")
            return {"challenge": body.get("challenge", "")}
        if not feishu_ch.verify_token(body, feishu_client.verification_token):
            raise HTTPException(status_code=403, detail="飞书 Verification Token 不匹配")
        inbound = feishu_ch.parse_event(
            body,
            bot_open_id=settings.feishu_bot_open_id,
            bot_message_ids=set(feishu_client.sent_message_ids),
        )
        if inbound is not None:
            reply = await _channel_message(inbound, defer_reply_record=True)
            if reply is not None:
                try:
                    await feishu_client.send_text(
                        inbound.target["receive_id"],
                        reply,
                        receive_id_type=inbound.target["receive_id_type"],
                    )
                    _record_group_reply(inbound)
                except (httpx.HTTPError, RuntimeError) as exc:
                    logger.warning("飞书回复发送失败: %s", exc)
        return {"code": 0}

    # ---------------------------------------------------------------- QQ

    @app.post("/channels/qq/webhook")
    async def qq_webhook(request: Request) -> dict:
        if not qq_client.configured:
            raise HTTPException(status_code=503, detail="QQ 官方机器人渠道未配置")
        raw = await request.body()
        body = json.loads(raw or b"{}")
        op = body.get("op")
        if op == 13:  # 回调验证：Ed25519 签名
            data = body.get("d") or {}
            signature = qq_ch.sign_validation(
                qq_client.secret, str(data.get("event_ts", "")), str(data.get("plain_token", ""))
            )
            return {"plain_token": data.get("plain_token", ""), "signature": signature}
        signature = request.headers.get("x-signature-ed25519", "")
        timestamp = request.headers.get("x-signature-timestamp", "")
        # 除 op=13 回调验证外，所有事件都必须带有效 Ed25519 签名与时间戳，
        # 缺失或校验失败一律拒绝，防止伪造事件冒充主人改群策略。
        if (
            not signature
            or not timestamp
            or not qq_ch.verify_event_signature(qq_client.secret, timestamp, raw, signature)
        ):
            raise HTTPException(status_code=403, detail="QQ 事件签名校验失败")
        inbound = qq_ch.parse_qq_event(body)
        if inbound is not None:
            reply = await _channel_message(inbound, defer_reply_record=True)
            if reply is not None:
                try:
                    await qq_client.send_reply(inbound.target, reply)
                    _record_group_reply(inbound)
                except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                    logger.warning("QQ 回复发送失败: %s", exc)
        return {"op": 12}

    @app.post("/channels/qq/onebot")
    async def qq_onebot(request: Request) -> dict:
        if not onebot_client.configured:
            raise HTTPException(status_code=503, detail="OneBot 渠道未配置")
        # 入站鉴权：配置了 OneBot token 或服务密钥时，事件必须携带匹配凭据
        # （Authorization: Bearer <token> / X-API-Key / ?access_token=），
        # 防止伪造消息与发送者 ID 触发回复或冒充主人改群策略。
        expected_tokens = [t for t in (onebot_client.access_token, settings.service_api_key) if t]
        if expected_tokens:
            provided = ""
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
            provided = (
                provided
                or request.headers.get("x-api-key", "")
                or request.query_params.get("access_token", "")
            )
            if not any(hmac.compare_digest(provided, t) for t in expected_tokens):
                raise HTTPException(status_code=403, detail="OneBot 事件鉴权失败")
        body = await request.json()
        inbound = qq_ch.parse_onebot_event(body)
        if inbound is not None:
            reply = await _channel_message(inbound, defer_reply_record=True)
            if reply is not None:
                try:
                    await onebot_client.send_reply(inbound.target, reply)
                    _record_group_reply(inbound)
                except httpx.HTTPError as exc:
                    logger.warning("OneBot 回复发送失败: %s", exc)
        return {"status": "ok"}

    # ---------------------------------------------------------------- 微信公众号

    @app.get("/channels/wechat/callback")
    async def wechat_verify(
        signature: str = "", timestamp: str = "", nonce: str = "", echostr: str = ""
    ) -> PlainTextResponse:
        if not wechat_client.configured:
            raise HTTPException(status_code=503, detail="微信渠道未配置")
        if not wechat_ch.check_signature(wechat_client.token, timestamp, nonce, signature):
            raise HTTPException(status_code=403, detail="微信签名校验失败")
        return PlainTextResponse(echostr)

    @app.post("/channels/wechat/callback")
    async def wechat_callback(request: Request) -> Response:
        if not wechat_client.configured:
            raise HTTPException(status_code=503, detail="微信渠道未配置")
        params = request.query_params
        if not wechat_ch.check_signature(
            wechat_client.token,
            params.get("timestamp", ""),
            params.get("nonce", ""),
            params.get("signature", ""),
        ):
            raise HTTPException(status_code=403, detail="微信签名校验失败")
        xml_text = (await request.body()).decode("utf-8", errors="ignore")
        inbound = wechat_ch.parse_xml_message(xml_text)
        if inbound is None:
            return PlainTextResponse("success")
        reply = await _channel_message(inbound) or "success"
        xml = wechat_ch.build_reply_xml(inbound.user_id, inbound.target["to_user"], reply)
        return Response(content=xml, media_type="application/xml")

    # ---------------------------------------------------------------- 企业微信

    # 微信官方 iLink（ClawBot）扫码登录
    @app.get("/channels/wechat/login/qrcode", dependencies=[Depends(require_api_key)])
    async def wechat_ilink_qrcode() -> dict:
        if ilink_service.logged_in:
            return {"status": "confirmed", "message": "已登录", **ilink_service.status()}
        try:
            state = await ilink_service.start_login()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"获取登录二维码失败：{exc}") from exc
        return {
            "status": state.status,
            "qrcode": state.qrcode,
            "qrcode_img_content": state.qrcode_img_content,
            "message": state.message,
            "hint": "用手机微信扫描 qrcode_img_content 对应的二维码，"
            "然后轮询 /channels/wechat/login/status",
        }

    @app.get("/channels/wechat/login/status", dependencies=[Depends(require_api_key)])
    async def wechat_ilink_login_status(verify_code: str | None = None) -> dict:
        state = await ilink_service.check_login(verify_code)
        return {
            "status": state.status,
            "need_verifycode": state.need_verifycode,
            "qrcode_img_content": state.qrcode_img_content,
            "message": state.message,
            "logged_in": ilink_service.logged_in,
            "monitoring": ilink_service.monitoring,
        }

    @app.post("/channels/wechat/logout", dependencies=[Depends(require_api_key)])
    async def wechat_ilink_logout() -> dict:
        await ilink_service.logout()
        return {"status": "logged_out"}

    @app.get("/channels/wechat/status", dependencies=[Depends(require_api_key)])
    async def wechat_ilink_status() -> dict:
        return ilink_service.status()

    @app.get("/channels/wecom/callback")
    async def wecom_verify(
        msg_signature: str = "", timestamp: str = "", nonce: str = "", echostr: str = ""
    ) -> PlainTextResponse:
        if not wecom_client.configured:
            raise HTTPException(status_code=503, detail="企业微信渠道未配置")
        try:
            plain = wecom_client.verify_and_decrypt(msg_signature, timestamp, nonce, echostr)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return PlainTextResponse(plain)

    @app.post("/channels/wecom/callback")
    async def wecom_callback(request: Request) -> Response:
        if not wecom_client.configured:
            raise HTTPException(status_code=503, detail="企业微信渠道未配置")
        params = request.query_params
        xml_text = (await request.body()).decode("utf-8", errors="ignore")
        encrypt = wecom_ch.extract_encrypt(xml_text)
        try:
            plain_xml = wecom_client.verify_and_decrypt(
                params.get("msg_signature", ""),
                params.get("timestamp", ""),
                params.get("nonce", ""),
                encrypt,
            )
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        inbound = wecom_ch.parse_xml_message(plain_xml)
        if inbound is None:
            return PlainTextResponse("success")
        reply = await _channel_message(inbound) or "success"
        reply_xml = wecom_ch.build_reply_xml(inbound.user_id, inbound.target["to_user"], reply)
        envelope = wecom_ch.build_encrypted_reply(
            reply_xml, wecom_client.token, wecom_client.encoding_aes_key, wecom_client.corp_id
        )
        return Response(content=envelope, media_type="application/xml")

    @app.post("/channels/wecom/robot", dependencies=[Depends(require_api_key)])
    async def wecom_robot_send(req: SpeakRequest) -> dict:
        if not wecom_client.robot_configured:
            raise HTTPException(status_code=503, detail="企业微信群机器人未配置")
        try:
            await wecom_client.send_robot_text(req.text)
        except (httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=f"企业微信群机器人发送失败：{exc}") from exc
        return {"status": "sent"}

    # ---------------------------------------------------------------- 钉钉

    @app.post("/channels/dingtalk/outgoing")
    async def dingtalk_outgoing(request: Request) -> dict:
        if not dingtalk_client.outgoing_configured:
            raise HTTPException(status_code=503, detail="钉钉渠道未配置")
        timestamp = request.headers.get("timestamp", "")
        sign = request.headers.get("sign", "")
        if not dingtalk_ch.verify_signature(dingtalk_client.robot_secret, timestamp, sign):
            raise HTTPException(status_code=403, detail="钉钉签名校验失败")
        body = await request.json()
        inbound = dingtalk_ch.parse_outgoing(body)
        if inbound is not None:
            reply = await _channel_message(inbound, defer_reply_record=True)
            if reply is not None:
                try:
                    await dingtalk_client.reply_via_session_webhook(
                        inbound.target["session_webhook"], reply
                    )
                    _record_group_reply(inbound)
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning("钉钉回复发送失败: %s", exc)
        return {"status": "ok"}

    @app.post("/channels/dingtalk/robot", dependencies=[Depends(require_api_key)])
    async def dingtalk_robot_send(req: SpeakRequest) -> dict:
        if not dingtalk_client.robot_configured:
            raise HTTPException(status_code=503, detail="钉钉群机器人未配置")
        try:
            await dingtalk_client.send_robot_text(req.text)
        except (httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=f"钉钉群机器人发送失败：{exc}") from exc
        return {"status": "sent"}

    # ---------------------------------------------------------------- 群聊策略管理

    def _policy_dict(policy: GroupPolicy) -> dict:
        return {
            "channel": policy.channel,
            "group_id": policy.group_id,
            "mode": policy.mode,
            "keywords": policy.keywords,
            "cooldown_seconds": policy.cooldown_seconds,
            "max_replies_per_hour": policy.max_replies_per_hour,
            "proactive_threshold": policy.proactive_threshold,
            "updated_at": policy.updated_at,
            "is_default": policy.is_default,
        }

    @app.get("/channels/groups", dependencies=[Depends(require_api_key)])
    async def list_group_policies() -> dict:
        items = policy_engine.store.list()
        return {
            "default_mode": policy_engine.default_mode,
            "total": len(items),
            "policies": [_policy_dict(p) for p in items],
        }

    @app.get(
        "/channels/{channel}/groups/{group_id}/policy", dependencies=[Depends(require_api_key)]
    )
    async def get_group_policy(channel: str, group_id: str) -> dict:
        return _policy_dict(policy_engine.policy_for(channel, group_id))

    @app.put(
        "/channels/{channel}/groups/{group_id}/policy", dependencies=[Depends(require_api_key)]
    )
    async def put_group_policy(channel: str, group_id: str, req: PolicyRequest) -> dict:
        if req.mode not in MODES:
            raise HTTPException(status_code=422, detail=f"mode 必须是 {'/'.join(MODES)}")
        policy = policy_engine.policy_for(channel, group_id)
        policy.mode = req.mode
        if req.keywords is not None:
            policy.keywords = req.keywords
        if req.cooldown_seconds is not None:
            policy.cooldown_seconds = req.cooldown_seconds
        if req.max_replies_per_hour is not None:
            policy.max_replies_per_hour = req.max_replies_per_hour
        if req.proactive_threshold is not None:
            policy.proactive_threshold = req.proactive_threshold
        return _policy_dict(policy_engine.store.upsert(policy))

    @app.delete(
        "/channels/{channel}/groups/{group_id}/policy", dependencies=[Depends(require_api_key)]
    )
    async def delete_group_policy(channel: str, group_id: str) -> dict:
        if policy_engine.store.delete(channel, group_id):
            return {"message": "已恢复默认策略", "default_mode": policy_engine.default_mode}
        raise HTTPException(status_code=404, detail="该群未配置自定义策略")

    # ---------------------------------------------------------------- Super-agent v3 状态

    @app.get("/superagent/status")
    async def superagent_status(x_api_key: str | None = Header(None)) -> dict:
        sensitive = _status_sensitive_allowed(x_api_key)
        return {
            "enabled": settings.superagent_enabled,
            **router.status(include_sensitive=sensitive),
        }

    @app.get("/watchdog/status")
    async def watchdog_status(x_api_key: str | None = Header(None)) -> dict:
        return watchdog.status(include_sensitive=_status_sensitive_allowed(x_api_key))

    @app.post("/watchdog/check")
    async def watchdog_check(x_api_key: str | None = Header(None)) -> dict:
        sensitive = _status_sensitive_allowed(x_api_key)
        findings = watchdog.check_once()
        if not sensitive:
            return {"findings": [], "total": len(findings)}
        return {"findings": [f.to_dict() for f in findings], "total": len(findings)}

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    app.state.facts = facts
    app.state.scheduler = scheduler
    app.state.tools = tools
    app.state.skills = skill_result
    app.state.channels = {
        "feishu": feishu_client,
        "qq": qq_client,
        "onebot": onebot_client,
        "wechat": wechat_client,
        "wecom": wecom_client,
        "dingtalk": dingtalk_client,
    }
    app.state.ilink = ilink_service
    app.state.policy_engine = policy_engine
    app.state.router = router
    app.state.event_bus = event_bus
    app.state.worker_manager = worker_manager
    app.state.watchdog = watchdog
    app.state.spill_store = spill_store

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, exc: Exception) -> StreamingResponse:
        logger.exception("未处理异常: %s", exc)
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=500, content={"error": "内部服务器错误"})

    return app


def main() -> None:
    import uvicorn

    settings = load_settings()
    llm = LLMClient(providers=settings.providers, timeout=settings.request_timeout)
    store = ConversationStore(settings.db_path)
    app = create_app(settings, llm, store)  # tools / voice 由 create_app 按配置构建
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
