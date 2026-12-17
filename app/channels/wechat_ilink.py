"""微信官方 iLink（ClawBot）渠道：原生 Python 实现，不依赖 OpenClaw。

协议依据腾讯官方文档：
https://github.com/Tencent/openclaw-weixin/blob/main/docs/protocol_zh_CN.md

要点：
- 二维码扫码登录（get_bot_qrcode + get_qrcode_status 长轮询状态机）；
- getupdates 长轮询收消息，sendmessage 回复必须原样回带 context_token；
- ret/errcode=-14 表示会话暂停一小时；凭证落盘 0600，绝不进仓库；
- 媒体发送（getuploadurl + CDN AES 上传）为后续项，当前收媒体以占位文本进管线。
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.channels import InboundMessage

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://ilinkai.weixin.qq.com"
CDN_BASE_URL = "https://novac2c.cdn.weixin.qq.com/c2c"
# 宿主版本前三段须为 openclaw-weixin 的版本，自身版本放后缀（见官方协议「插件版本号」）
DEFAULT_CHANNEL_VERSION = "3.0.1/shaniu-assistant-2.0.0"
SESSION_PAUSE_SECONDS = 3600.0
MAX_QR_REFRESH = 3

ITEM_TEXT, ITEM_IMAGE, ITEM_VOICE, ITEM_FILE, ITEM_VIDEO = 1, 2, 3, 4, 5


class ILinkError(Exception):
    pass


def generate_uin() -> str:
    """X-WECHAT-UIN：随机 uint32 的十进制字符串再 base64 编码。"""
    return base64.b64encode(str(secrets.randbits(32)).encode("ascii")).decode("ascii")


def client_version_header(channel_version: str) -> str:
    """iLink-App-ClientVersion：版本按 0x00MMNNPP 编码后转十进制字符串。"""
    core = channel_version.lstrip("vV").split("/")[0].split("-")[0]
    parts = core.split(".")
    try:
        major, minor, patch = (int(parts[0]), int(parts[1]), int(parts[2]))
    except (IndexError, ValueError):
        return "0"
    return str((major << 16) | (minor << 8) | patch)


# ---------------------------------------------------------------- 凭证持久化


@dataclass
class ILinkCredentials:
    bot_token: str = ""
    ilink_bot_id: str = ""
    ilink_user_id: str = ""
    base_url: str = DEFAULT_BASE_URL
    x_wechat_uin: str = ""
    context_tokens: dict[str, str] = field(default_factory=dict)
    get_updates_buf: str = ""

    @property
    def logged_in(self) -> bool:
        return bool(self.bot_token)


class CredentialStore:
    """凭证 JSON 落盘：0600 权限；包含 bot_token，绝不提交仓库。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.credentials = self._load()

    def _load(self) -> ILinkCredentials:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return ILinkCredentials(
                **{k: v for k, v in data.items() if k in ILinkCredentials.__dataclass_fields__}
            )
        except (OSError, ValueError, TypeError):
            return ILinkCredentials()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(vars(self.credentials), ensure_ascii=False, indent=2)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(self.path, 0o600)

    def clear(self) -> None:
        self.credentials = ILinkCredentials()
        try:
            self.path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------- 客户端


class ILinkClient:
    def __init__(
        self,
        store: CredentialStore,
        base_url: str = DEFAULT_BASE_URL,
        channel_version: str = DEFAULT_CHANNEL_VERSION,
        bot_agent: str = "ShaniuAssistant",
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 40.0,
    ) -> None:
        self.store = store
        self.base_url = (store.credentials.base_url or base_url).rstrip("/")
        self.channel_version = channel_version
        self.bot_agent = bot_agent
        self.transport = transport
        self.timeout = timeout
        self._typing_tickets: dict[str, str] = {}

    # ---- 请求头（按官方文档区分三种场景）

    def _app_headers(self) -> dict:
        return {
            "iLink-App-Id": "bot",
            "iLink-App-ClientVersion": client_version_header(self.channel_version),
        }

    def _uin(self) -> str:
        creds = self.store.credentials
        if not creds.x_wechat_uin:
            creds.x_wechat_uin = generate_uin()
            self.store.save()
        return creds.x_wechat_uin

    def _json_headers(self, *, auth: bool) -> dict:
        headers = {
            "Content-Type": "application/json",
            "AuthorizationType": "ilink_bot_token",
            "X-WECHAT-UIN": self._uin(),
            **self._app_headers(),
        }
        if auth:
            headers["Authorization"] = f"Bearer {self.store.credentials.bot_token}"
        return headers

    def _base_info(self) -> dict:
        return {"channel_version": self.channel_version, "bot_agent": self.bot_agent}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self.transport)

    # ---- 登录

    async def login_qrcode(self) -> dict:
        """获取绑定二维码：返回 {qrcode, qrcode_img_content}。"""
        creds = self.store.credentials
        local_tokens = [creds.bot_token] if creds.bot_token else []
        async with self._client() as client:
            resp = await client.post(
                f"{self.base_url}/ilink/bot/get_bot_qrcode",
                params={"bot_type": 3},
                headers=self._json_headers(auth=False),
                json={"local_token_list": local_tokens},
            )
            resp.raise_for_status()
            return resp.json()

    async def poll_qrcode_status(self, qrcode: str, verify_code: str | None = None) -> dict:
        """轮询绑定状态；请求失败按官方客户端行为当作 wait。"""
        params: dict[str, str] = {"qrcode": qrcode}
        if verify_code:
            params["verify_code"] = verify_code
        try:
            async with self._client() as client:
                resp = await client.get(
                    f"{self.base_url}/ilink/bot/get_qrcode_status",
                    params=params,
                    headers=self._app_headers(),
                )
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, ValueError):
            return {"status": "wait"}
        if data.get("status") == "scaned_but_redirect" and data.get("redirect_host"):
            self.base_url = f"https://{data['redirect_host']}".rstrip("/")
            logger.info("iLink 二维码轮询切换到 redirect_host: %s", self.base_url)
        return data

    # ---- Bot API

    async def get_updates(self) -> dict:
        """长轮询收消息；超时按官方行为返回空结果。"""
        buf = self.store.credentials.get_updates_buf
        try:
            async with self._client() as client:
                resp = await client.post(
                    f"{self.base_url}/ilink/bot/getupdates",
                    headers=self._json_headers(auth=True),
                    json={"get_updates_buf": buf, "base_info": self._base_info()},
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.TimeoutException:
            return {"ret": 0, "msgs": [], "get_updates_buf": buf}

    async def send_text(self, to_user_id: str, text: str, context_token: str = "") -> dict:
        msg: dict = {
            "from_user_id": "",
            "to_user_id": to_user_id,
            "client_id": f"shaniu-{uuid.uuid4().hex}",
            "message_type": 2,  # BOT
            "message_state": 2,  # FINISH
            "item_list": [{"type": ITEM_TEXT, "text_item": {"text": text}}],
        }
        if context_token:
            msg["context_token"] = context_token
        else:
            logger.warning("iLink 发送缺少 context_token，服务端可能不投递 (to=%s)", to_user_id)
        async with self._client() as client:
            resp = await client.post(
                f"{self.base_url}/ilink/bot/sendmessage",
                headers=self._json_headers(auth=True),
                json={"msg": msg, "base_info": self._base_info()},
            )
            resp.raise_for_status()
            data = resp.json()
        if data.get("ret", 0) != 0:
            raise ILinkError(f"sendmessage 失败: ret={data.get('ret')} {data.get('errmsg', '')}")
        return data

    async def get_typing_ticket(self, user_id: str, context_token: str = "") -> str:
        if user_id in self._typing_tickets:
            return self._typing_tickets[user_id]
        body: dict = {"ilink_user_id": user_id, "base_info": self._base_info()}
        if context_token:
            body["context_token"] = context_token
        async with self._client() as client:
            resp = await client.post(
                f"{self.base_url}/ilink/bot/getconfig",
                headers=self._json_headers(auth=True),
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()
        ticket = data.get("typing_ticket", "") if data.get("ret", 0) == 0 else ""
        if ticket:
            self._typing_tickets[user_id] = ticket
        return ticket

    async def send_typing(self, user_id: str, context_token: str = "", status: int = 1) -> None:
        """status=1 正在输入，2 取消。失败静默（与官方客户端一致）。"""
        try:
            ticket = await self.get_typing_ticket(user_id, context_token)
            if not ticket:
                return
            async with self._client() as client:
                await client.post(
                    f"{self.base_url}/ilink/bot/sendtyping",
                    headers=self._json_headers(auth=True),
                    json={
                        "ilink_user_id": user_id,
                        "typing_ticket": ticket,
                        "status": status,
                        "base_info": self._base_info(),
                    },
                )
        except (httpx.HTTPError, ILinkError) as exc:
            logger.debug("iLink sendtyping 失败（忽略）: %s", exc)

    async def notify(self, start: bool) -> None:
        path = "notifystart" if start else "notifystop"
        try:
            async with self._client() as client:
                await client.post(
                    f"{self.base_url}/ilink/bot/msg/{path}",
                    headers=self._json_headers(auth=True),
                    json={"base_info": self._base_info()},
                )
        except httpx.HTTPError as exc:
            logger.warning("iLink %s 失败（忽略）: %s", path, exc)


# ---------------------------------------------------------------- 消息解析（纯函数）


def _item_text(item: dict) -> str:
    itype = item.get("type")
    if itype == ITEM_TEXT:
        return str((item.get("text_item") or {}).get("text", ""))
    if itype == ITEM_VOICE:
        transcript = str((item.get("voice_item") or {}).get("text", ""))
        return transcript or "[语音消息]"
    if itype == ITEM_IMAGE:
        return "[图片消息]"
    if itype == ITEM_FILE:
        name = (item.get("file_item") or {}).get("file_name", "")
        return f"[文件消息：{name}]" if name else "[文件消息]"
    if itype == ITEM_VIDEO:
        return "[视频消息]"
    return ""


def parse_message(msg: dict) -> InboundMessage | None:
    """解析单条 WeixinMessage；只处理用户消息（message_type=1）。"""
    if msg.get("message_type") != 1:
        return None
    from_user = str(msg.get("from_user_id", ""))
    if not from_user:
        return None
    parts = [t for t in (_item_text(i) for i in msg.get("item_list") or []) if t]
    text = "\n".join(parts).strip()
    if not text:
        return None
    return InboundMessage(
        channel="wechat",
        user_id=from_user,
        text=text,
        target={
            "context_token": str(msg.get("context_token", "")),
            "message_id": msg.get("message_id"),
            "session_id": msg.get("session_id", ""),
        },
        raw=msg,
        # iLink 无结构化 @ 信息；群聊以 group_id 区分，触发靠关键词/打分
        group_id=str(msg.get("group_id", "") or ""),
        sender_id=from_user,
    )


def parse_updates(resp: dict) -> list[InboundMessage]:
    return [m for m in (parse_message(x) for x in resp.get("msgs") or []) if m is not None]


def is_session_paused(resp: dict) -> bool:
    return resp.get("ret") == -14 or resp.get("errcode") == -14


# ---------------------------------------------------------------- 服务（登录状态机 + 监控循环）

ChatFn = Callable[[InboundMessage], Awaitable[str | None]]
DeliveredFn = Callable[[InboundMessage], None]


@dataclass
class LoginState:
    status: str = "idle"  # idle/wait/scaned/need_verifycode/confirmed/expired/failed/binded
    qrcode: str = ""
    qrcode_img_content: str = ""
    refresh_count: int = 0
    need_verifycode: bool = False
    message: str = ""


class ILinkService:
    def __init__(
        self,
        client: ILinkClient,
        chat_fn: ChatFn,
        *,
        pause_seconds: float = SESSION_PAUSE_SECONDS,
        backoff_base: float = 1.0,
        on_reply_delivered: DeliveredFn | None = None,
    ) -> None:
        self.client = client
        self.chat_fn = chat_fn
        self.pause_seconds = pause_seconds
        self.backoff_base = backoff_base
        self.on_reply_delivered = on_reply_delivered
        # 已处理消息的回复缓存（key -> [回复, 是否已送达]）：发送失败保留游标
        # 重试整批时，只重发缓存回复、不重跑聊天管线，避免 set_reminder 等
        # 副作用工具重复执行、对话记录重复写入。游标推进后清除该批条目。
        self._reply_cache: dict[str, list] = {}
        self.login_state = LoginState(
            status="confirmed" if client.store.credentials.logged_in else "idle"
        )
        self.paused_until: float = 0.0
        self._cursor_failures: int = 0
        self._failed_buf: str = ""
        self._monitor_task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()

    @property
    def logged_in(self) -> bool:
        return self.client.store.credentials.logged_in

    @property
    def monitoring(self) -> bool:
        return self._monitor_task is not None and not self._monitor_task.done()

    def status(self) -> dict:
        creds = self.client.store.credentials
        return {
            "logged_in": self.logged_in,
            "monitoring": self.monitoring,
            "ilink_user_id": creds.ilink_user_id,
            "ilink_bot_id": creds.ilink_bot_id,
            "base_url": self.client.base_url,
            "login_status": self.login_state.status,
            "paused": time.monotonic() < self.paused_until,
        }

    # ---- 登录状态机

    async def start_login(self) -> LoginState:
        if self.logged_in:
            self.login_state = LoginState(status="confirmed", message="已登录")
            return self.login_state
        data = await self.client.login_qrcode()
        self.login_state = LoginState(
            status="wait",
            qrcode=str(data.get("qrcode", "")),
            qrcode_img_content=str(data.get("qrcode_img_content", "")),
            refresh_count=0,
            message="请用微信扫描二维码登录",
        )
        return self.login_state

    async def _refresh_qrcode(self) -> LoginState:
        state = self.login_state
        state.refresh_count += 1
        if state.refresh_count > MAX_QR_REFRESH:
            state.status = "failed"
            state.message = "二维码刷新次数过多，请稍后重新开始登录"
            return state
        data = await self.client.login_qrcode()
        state.qrcode = str(data.get("qrcode", ""))
        state.qrcode_img_content = str(data.get("qrcode_img_content", ""))
        state.status = "wait"
        state.need_verifycode = False
        state.message = "二维码已刷新，请重新扫码"
        return state

    async def check_login(self, verify_code: str | None = None) -> LoginState:
        """轮询一次登录状态并推进状态机；confirmed 时落盘凭证并启动监控。"""
        state = self.login_state
        if self.logged_in:
            state.status = "confirmed"
            return state
        if not state.qrcode:
            return await self.start_login()
        data = await self.client.poll_qrcode_status(state.qrcode, verify_code)
        status = str(data.get("status", "wait"))
        if "need_verifycode" in status:
            state.status = "need_verifycode"
            state.need_verifycode = True
            state.message = "请输入手机微信上显示的数字验证码"
            return state
        if status == "scaned":
            state.status = "scaned"
            state.need_verifycode = False
            state.message = "已扫码，请在手机上确认"
            return state
        if status == "confirmed":
            creds = self.client.store.credentials
            creds.bot_token = str(data.get("bot_token", ""))
            creds.ilink_bot_id = str(data.get("ilink_bot_id", ""))
            creds.ilink_user_id = str(data.get("ilink_user_id", ""))
            if data.get("baseurl"):
                creds.base_url = str(data["baseurl"]).rstrip("/")
                self.client.base_url = creds.base_url
            else:
                creds.base_url = self.client.base_url
            self.client.store.save()
            state.status = "confirmed"
            state.need_verifycode = False
            state.message = "登录成功"
            await self.client.notify(start=True)
            self.start_monitor()
            return state
        if status in ("expired", "verify_code_blocked"):
            return await self._refresh_qrcode()
        if status == "binded_redirect":
            state.status = "binded"
            state.message = "该 Bot 已绑定，未签发新凭证"
            return state
        state.status = "wait"
        return state

    async def logout(self) -> None:
        await self.stop_monitor()
        if self.logged_in:
            await self.client.notify(start=False)
        self.client.store.clear()
        self.login_state = LoginState(status="idle", message="已退出登录")

    # ---- 监控循环

    async def poll_once(self) -> tuple[str, int]:
        """执行一轮 getupdates：返回 (ok/paused/error, 处理消息数)。"""
        try:
            resp = await self.client.get_updates()
        except httpx.HTTPError as exc:
            logger.warning("iLink getupdates 失败: %s", exc)
            return "error", 0
        if is_session_paused(resp):
            self.paused_until = time.monotonic() + self.pause_seconds
            logger.warning("iLink 会话暂停（-14），暂停 %.0f 秒", self.pause_seconds)
            return "paused", 0
        if resp.get("ret", 0) != 0:
            logger.warning("iLink getupdates ret=%s %s", resp.get("ret"), resp.get("errmsg", ""))
            return "error", 0
        creds = self.client.store.credentials
        new_buf = str(resp.get("get_updates_buf") or "")
        handled = 0
        all_ok = True
        batch_keys: list[str] = []
        for index, inbound in enumerate(parse_updates(resp)):
            ctx_token = inbound.target.get("context_token", "")
            if ctx_token:
                creds.context_tokens[inbound.user_id] = ctx_token
            batch_keys.append(self._message_key(inbound, index))
            if await self._handle_message(inbound, index):
                handled += 1
            else:
                all_ok = False
        # 游标只在整批处理/发送成功后推进；失败则保留旧游标，下一轮重试，
        # 避免回复丢失。同一批连续失败 3 次则推进丢弃，防止毒消息卡死轮询。
        # 游标推进（成功或丢弃）后清除该批回复缓存；保留重试时缓存使重跑幂等。
        if all_ok:
            self._cursor_failures = 0
            self._failed_buf = ""
            if new_buf:
                creds.get_updates_buf = new_buf
            for key in batch_keys:
                self._reply_cache.pop(key, None)
        else:
            if new_buf == self._failed_buf:
                self._cursor_failures += 1
            else:
                self._failed_buf = new_buf
                self._cursor_failures = 1
            if self._cursor_failures >= 3:
                logger.warning("iLink 同一批消息处理失败 3 次，推进游标丢弃")
                self._cursor_failures = 0
                self._failed_buf = ""
                if new_buf:
                    creds.get_updates_buf = new_buf
                for key in batch_keys:
                    self._reply_cache.pop(key, None)
            else:
                logger.warning("iLink 本批处理未完全成功，保留游标下轮重试")
        self.client.store.save()
        return "ok", handled

    @staticmethod
    def _message_key(inbound: InboundMessage, batch_index: int | None = None) -> str:
        """幂等键：优先消息 ID；无 ID 时用发送者+上下文+文本+批内序号区分。"""
        message_id = inbound.target.get("message_id")
        if message_id:
            return f"id:{message_id}"
        parts = [
            inbound.user_id,
            inbound.group_id,
            str(inbound.target.get("session_id", "")),
            str(inbound.target.get("context_token", "")),
            inbound.text,
            "" if batch_index is None else str(batch_index),
        ]
        return "fallback:" + "\x1f".join(parts)

    async def _handle_message(
        self, inbound: InboundMessage, batch_index: int | None = None
    ) -> bool:
        """处理一条消息；返回 False 表示回复发送失败（游标不应推进，需重试）。

        幂等：同一消息重试时复用已生成的回复只重发，不重跑聊天管线
        （管线可能已执行 set_reminder 等副作用、已写入对话记录）；
        已送达的直接跳过，避免整批重试时重复发送先成功的回复。
        """
        creds = self.client.store.credentials
        ctx_token = creds.context_tokens.get(
            inbound.user_id, inbound.target.get("context_token", "")
        )
        key = self._message_key(inbound, batch_index)
        cached = self._reply_cache.get(key)
        if cached is not None:
            reply, delivered = cached
            if delivered:
                return True
        else:
            try:
                reply = await self.chat_fn(inbound)
            except Exception as exc:
                logger.warning("iLink 聊天管线异常: %s", exc)
                reply = "傻妞暂时联系不上主机，请稍后再试。"
            # 先缓存再发送：发送失败重试时不重跑管线
            self._reply_cache[key] = [reply, reply is None]
            while len(self._reply_cache) > 500:
                self._reply_cache.pop(next(iter(self._reply_cache)))
        if reply is None:
            return True  # 群聊策略决定不回应（已记录上下文）
        await self.client.send_typing(inbound.user_id, ctx_token, status=1)
        ok = True
        try:
            await self.client.send_text(inbound.user_id, reply, ctx_token)
        except (httpx.HTTPError, ILinkError) as exc:
            logger.warning("iLink 回复发送失败: %s", exc)
            ok = False
        await self.client.send_typing(inbound.user_id, ctx_token, status=2)
        if ok:
            if key in self._reply_cache:
                self._reply_cache[key][1] = True
            if self.on_reply_delivered is not None:
                self.on_reply_delivered(inbound)
        return ok

    async def _monitor_loop(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            result, handled = await self.poll_once()
            if result == "paused":
                failures = 0
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=self.pause_seconds)
                except TimeoutError:
                    pass
            elif result == "error":
                failures += 1
                delay = min(self.backoff_base * (2 ** (failures - 1)), 30.0)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
            else:
                failures = 0
                if handled == 0:
                    # 长轮询正常会阻塞约 35s；若服务端立即返回空结果，节流避免忙等
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=0.5)
                    except TimeoutError:
                        pass

    def start_monitor(self) -> None:
        if not self.logged_in or self.monitoring:
            return
        self._stop_event = asyncio.Event()
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info("iLink 微信监控已启动")

    async def stop_monitor(self) -> None:
        self._stop_event.set()
        if self._monitor_task is not None:
            try:
                await asyncio.wait_for(self._monitor_task, timeout=5)
            except (TimeoutError, asyncio.CancelledError):
                self._monitor_task.cancel()
            self._monitor_task = None
