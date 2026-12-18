# Shaniu Assistant（傻妞助手）

「华人牌2060款手机傻妞」—— 现代个人 AI Bot，基于 FastAPI，严格遵循《魔幻手机》说明书规范（开机认证、能量管理、非法操作限制、真人/手机双模式），并具备工具调用、语音、长期记忆、定时提醒、技能插件与多渠道接入（飞书 / QQ / 微信 / 钉钉 / Telegram）。

## 功能矩阵

| 能力 | 状态 | 说明 |
|---|---|---|
| 傻妞人格状态机 | ✅ | 开机密码认证、能量消耗与光能充电、非法操作 10 次锁定、双模式 |
| 多模型容错 | ✅ | 任意 OpenAI 兼容接口，重试退避、熔断冷却、自动切换 |
| 工具调用 | ✅ | 时间 / 计算器（安全求值）/ 天气 / 搜索 / 记忆 / 提醒 / 技能工具，最多 5 轮 |
| 语音对话 | ✅ | OpenAI 兼容 ASR/TTS，音频进出 |
| 长期记忆 | ✅ | SQLite 事实库，按主体隔离（主人/各渠道发送者互不串扰，群聊不注入），自动注入系统提示 |
| 定时提醒 | ✅ | 一次性与每日重复，到期写入会话 |
| 技能插件 | ✅ | `skills/` 目录动态加载，失败隔离 |
| 群聊触发模式 | ✅ | 艾特 / 关键词 / 全回 / 主动插话 / 静默，冷却与限频，主人指令 |
| 多渠道 | ✅ | 飞书、QQ（官方+OneBot）、微信（iLink 官方 Bot / 公众号 / 企业微信）、钉钉、Telegram、通用 Webhook |
| Web UI | ✅ | 开机认证、SSE 流式、语音录制、能量/模式显示 |
| 媒体消息（微信 iLink） | 🚧 | 文本收发已支持；媒体发送（CDN AES 上传）为后续项，收到媒体以占位文本进管线 |
| 语音实时流式 | 🚧 | 当前为 REST 语音接口 |

## 架构

```mermaid
flowchart TB
    subgraph Channels["渠道层"]
        WEB["Web UI / REST API"]
        FS["飞书"]
        QQ["QQ 官方 / OneBot"]
        WX["微信 iLink / 公众号"]
        WC["企业微信"]
        DD["钉钉"]
        TG["Telegram"]
    end
    subgraph Core["核心管线"]
        POLICY["群聊策略引擎<br/>触发模式 · 限频 · 主人指令"]
        PERSONA["傻妞人格状态机<br/>开机认证 · 能量 · 模式"]
        LLM["LLM 客户端<br/>多服务商容错 · 工具循环"]
        TOOLS["工具注册表<br/>内置工具 + 技能插件"]
    end
    subgraph Store["存储层 SQLite"]
        MEM["会话记忆"]
        FACTS["长期事实"]
        JOBS["定时提醒"]
        GP["群策略"]
    end
    Channels --> POLICY --> PERSONA --> LLM
    LLM --> TOOLS
    PERSONA --> MEM
    LLM --> FACTS
    TOOLS --> JOBS
    POLICY --> GP
```

## Super-agent 架构（v3）

v3 按 DeepSeek《Super-agent 设计探索》的思路把单会话管线升级为双层架构，
目标是让傻妞从「一个聊天窗口」变成「持续在线、能并行推进多件事的协作者」：

- **双层 Router/Worker**（`app/router.py`、`app/worker.py`）：Router 常驻承接所有
  入站事件，维护跨任务的全局记忆摘要，只做交互与分派、不直接执行工具；简单闲聊
  直接回复，复杂任务派给上下文隔离的 Worker 执行，Worker 只向 Router 汇报结论。
- **事件驱动 Trigger**（`app/events.py`）：渠道消息、提醒到期、外部 webhook 统一成
  Trigger 入事件总线；两级过滤——Fast Path 用确定性规则（来源/白名单/明确请求）
  快速准入，Slow Path 用 LLM 语义判断候选事件是否值得行动。
- **Thread 订阅直通**：同一会话建 Thread，Worker 订阅后后续事件程序直通 Worker、
  不经 Router 决策（省 token 与延迟）；订阅多对多、持久化到 SQLite，Worker 可退订交回。
- **上下文 Inline & Spill**：Trigger/Thread/Worker 都有唯一 ID；Router 上下文只注入
  ID + 摘要，长内容 Spill 到 SQLite，模型可用 `read_spill` 工具按引用逐跳展开（链式召回）。
- **异步全双工工具**：耗时工具支持 start/stop 异步模式（`web_search_start` 立即返回
  Started，完成后结果以事件回投，`web_search_stop` 可中途停止，`web_search_result` 取结果），
  同步版 `web_search` 保留兼容。
- **投机执行**：群聊主动模式命中候选事件时先后台生成回复草稿，达到价值门槛
  （触发分数 + 草稿实质内容）才交付，否则静默丢弃，避免打扰。
- **多信道输出规范**：IM 群聊回复截断到上限（默认 300 字，约 100 词），
  私聊与 Web/API 保持完整结构化回复。
- **Watchdog**（`app/watchdog.py`）：与调度器解耦的独立巡检，监控 Worker 是否长时间
  无进展、是否重复失败，以及模型服务商/数据库健康；发现写入 SQLite，
  可经 `GET /watchdog/status`、`POST /watchdog/check` 查询，`/superagent/status`
  查看 Router/Worker/事件总线全貌。

相关配置（环境变量，见 `.env.example`）：`SUPERAGENT_ENABLED`、
`ROUTER_SIMPLE_MAX_CHARS`、`SPILL_INLINE_BUDGET_CHARS`、`IM_GROUP_REPLY_MAX_CHARS`、
`SPECULATIVE_ENABLED`、`SPECULATIVE_MIN_SCORE`、`WATCHDOG_INTERVAL_SECONDS`、
`WATCHDOG_STALE_SECONDS`、`WATCHDOG_MAX_FAILURES`。

## 快速开始

### 本地运行

```bash
uv sync
cp .env.example .env   # 填入 API Key 与开机密码
uv run shaniu-assistant
```

打开 http://localhost:8000 使用 Web UI，或访问 `/docs` 查看接口文档。

### Docker

```bash
cp .env.example .env   # 填入配置
docker compose up -d
# 可选 Telegram 渠道：docker compose --profile telegram up -d
```

数据（SQLite、微信 iLink 凭证）保存在 Docker 卷 `shaniu-data` 中。

### 对话示例

```bash
# 开机 → 输密码 → 聊天（自动工具调用）
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' -d '{"message":"开机"}'
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message":"重庆今天天气怎么样？顺便算一下 128*37","conversation_id":"..."}'
# → {"response":"重庆当前晴，25°C……128×37=4736。","tools_used":["get_weather","calculator"]}
```

## 渠道接入

所有渠道统一走傻妞人格 + 聊天管线（含工具调用与群聊策略）。未配置凭证的渠道端点返回 503，不影响其他功能。回调 URL 需公网可达（可使用内网穿透或部署到云服务器）。

### 微信（官方 iLink / ClawBot，推荐）

微信官方 Bot 协议，原生 Python 实现，不依赖 OpenClaw。协议文档：https://github.com/Tencent/openclaw-weixin/blob/main/docs/protocol_zh_CN.md

扫码登录步骤：

```bash
# 1. 获取登录二维码（用手机微信扫描 qrcode_img_content）
curl localhost:8000/channels/wechat/login/qrcode
# 2. 轮询登录状态（手机显示数字验证码时带 verify_code）
curl "localhost:8000/channels/wechat/login/status?verify_code=123456"
# 3. 查看状态 / 退出登录
curl localhost:8000/channels/wechat/status
curl -X POST localhost:8000/channels/wechat/logout
```

- 凭证保存在 `data/wechat_ilink.json`（权限 0600，含 bot_token，**切勿提交仓库或外泄**）；服务重启后自动恢复监控。
- 收消息走 getupdates 长轮询；回复自动回带 context_token；会话被服务端暂停（-14）时自动等待一小时。
- 相关配置：`WECHAT_ILINK_BASE_URL`、`WECHAT_ILINK_CREDENTIALS_PATH`、`WECHAT_ILINK_CHANNEL_VERSION`。
- 媒体消息：当前支持文本收发；图片/语音/文件收到时以占位文本进入管线（语音带转写文本时直接使用），媒体发送（getuploadurl + CDN AES-128-ECB 上传）列为后续项。

### 微信公众号（备选）

个人微信无官方机器人接口（合规路径为公众号/企业微信，本项目不做个人微信号自动化）。在微信公众平台 → 设置与开发 → 基本配置，填写服务器地址 `https://你的域名/channels/wechat/callback` 与 Token（与 `WECHAT_TOKEN` 一致）。配置 `WECHAT_APP_ID/WECHAT_APP_SECRET` 后可使用客服消息接口。注意被动回复需 5 秒内返回，模型较慢时建议改走客服消息。

### 企业微信（备选）

自建应用回调填 `https://你的域名/channels/wecom/callback`，Token 与 EncodingAESKey 与 `WECOM_TOKEN/WECOM_ENCODING_AES_KEY` 一致，另需 `WECOM_CORP_ID`。群机器人：把 Webhook 地址填入 `WECOM_ROBOT_WEBHOOK`，用 `POST /channels/wecom/robot` 推送。

### 飞书

在飞书开放平台（https://open.feishu.cn/app）创建企业自建应用 → 开启机器人 → 事件订阅填 `https://你的域名/channels/feishu/events`，订阅 `im.message.receive_v1`。环境变量：`FEISHU_APP_ID/FEISHU_APP_SECRET/FEISHU_VERIFICATION_TOKEN/FEISHU_ENCRYPT_KEY`（加密事件需配 Encrypt Key），群聊 @ 识别需 `FEISHU_BOT_OPEN_ID`（机器人 open_id）。

### QQ

- **官方机器人**：在 QQ 开放平台（https://q.qq.com）创建机器人应用，回调填 `https://你的域名/channels/qq/webhook`。环境变量：`QQ_BOT_APP_ID/QQ_BOT_SECRET`（Ed25519 签名由 BotSecret 派生）。
- **OneBot v11**：个人 QQ 经 NapCat 等 OneBot 实现桥接，OneBot 上报地址填 `https://你的域名/channels/qq/onebot`，环境变量：`ONEBOT_API_BASE`（如 `http://127.0.0.1:3000`）、`ONEBOT_ACCESS_TOKEN`。设置了 `ONEBOT_ACCESS_TOKEN`（或 `SERVICE_API_KEY`）后，入站事件必须携带匹配凭据（`Authorization: Bearer <token>` / `X-API-Key` / `?access_token=`），请在 OneBot 实现里配置相同的 access_token，防止伪造事件。QQ 官方回调除 op=13 验证外一律强制 Ed25519 验签。

### 钉钉

在钉钉开放平台创建企业内部机器人，Outgoing 回调填 `https://你的域名/channels/dingtalk/outgoing`，签名密钥填 `DINGTALK_ROBOT_SECRET`。群机器人推送：Webhook 填 `DINGTALK_WEBHOOK`（加签模式自动签名），用 `POST /channels/dingtalk/robot` 推送。

### Telegram 与通用 Webhook

Telegram：配置 `TELEGRAM_BOT_TOKEN` 后运行 `python -m app.telegram_bot`（长轮询转发到本服务）。通用渠道：`POST /webhook/{channel}`，请求体 `{"message": "...", "user_id": "..."}`。

## 群聊模式

每个群可独立配置触发模式（未配置用 `GROUP_DEFAULT_MODE`，默认 `mention`）：

| 模式 | 行为 | 推荐场景 |
|---|---|---|
| 艾特 `mention` | 仅被 @ 或回复 bot 时回应 | 工作群 |
| 关键词 `keyword` | 包含触发词（默认「傻妞」）或 @ 时回应 | 半开放群 |
| 全回 `always` | 每条都回应（受冷却与每小时上限约束） | 小范围测试群 |
| 主动 `proactive` | 启发式打分（@/傻妞=1.0、疑问求助 +0.4、回复 bot +0.5、链接/明确问题 +0.3、纯表情短句 -0.3）≥ 阈值时插话 | 朋友群 |
| 静默 `silent` | 只记录上下文不回应 | 信息群、观察群 |

频率控制：`cooldown_seconds`（默认 60，对 proactive/always 生效）与 `max_replies_per_hour`（默认 20，对所有模式生效）。`PROACTIVE_LLM_JUDGE=true` 时主动模式先用模型二次判断，失败回退启发式。

群内指令（仅主人，`OWNER_IDS` 按 `渠道:ID|ID,渠道:ID` 配置，未配置时禁用）：

```
傻妞 设置群模式 主动     # 艾特 / 关键词 / 全回 / 主动 / 静默
傻妞 添加触发词 早安
傻妞 群模式             # 查询当前模式
```

管理端点：`GET /channels/groups`、`GET/PUT/DELETE /channels/{channel}/groups/{group_id}/policy`。静默与未触发的群消息都会写入会话历史（标注发言人），后续 @ 时可参考上下文。

## 技能开发指南

在 `skills/` 下新建目录，包含 `SKILL.md`（说明）与 `tools.py`（暴露 `TOOLS` 列表，元素为 `app.tools.Tool` 或等价 dict）：

```python
# skills/my_skill/tools.py
from app.tools import Tool

async def _hello(args: dict) -> str:
    ctx = args.get("_context") or {}  # 可访问 conversation_id / scheduler / facts
    return "你好！"

TOOLS = [Tool(
    name="hello",
    description="打招呼工具",
    parameters={"type": "object", "properties": {}},
    func=_hello,
)]
```

重启服务后自动加载；单个技能加载失败只记录错误（`GET /skills` 可查），不影响主服务。内置示例见 `skills/daily_briefing`（每日简报）。

## 配置一览

所有配置走环境变量（见 `.env.example`），密钥切勿写进代码：

| 变量 | 说明 |
|---|---|
| `OPENAI_API_BASE` / `OPENAI_API_KEY` / `MODEL` | 单服务商配置 |
| `PROVIDERS_JSON` | 多服务商容错列表（JSON 数组） |
| `BOOT_PASSWORD` | 傻妞开机密码；留空为开发模式 |
| `SERVICE_API_KEY` | 接口访问密钥；设置后需带 `X-API-Key` 头 |
| `TOOLS_ENABLED` | 工具调用开关（默认 true） |
| `ASR_MODEL` / `TTS_MODEL` / `TTS_VOICE` | 语音模型与音色 |
| `SKILLS_DIR` / `SCHEDULER_POLL_SECONDS` | 技能目录 / 提醒轮询间隔 |
| `GROUP_DEFAULT_MODE` / `PROACTIVE_LLM_JUDGE` / `OWNER_IDS` | 群聊默认模式 / LLM 二次判断 / 主人 ID |
| `FEISHU_*` / `QQ_*` / `ONEBOT_*` / `WECHAT_*` / `WECOM_*` / `DINGTALK_*` / `TELEGRAM_BOT_TOKEN` | 各渠道凭证（见上） |

## 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | Web UI |
| POST | `/chat` / `/chat/stream` | 聊天（工具调用）/ SSE 流式 |
| POST | `/voice/transcribe` / `/voice/speak` / `/voice/chat` | 语音转写 / 合成 / 语音对话 |
| GET/DELETE | `/memory/facts` | 长期记忆 |
| GET/POST/DELETE | `/reminders`、`/reminders/due` | 定时提醒 |
| GET | `/skills` | 已加载技能 |
| GET/PUT/DELETE | `/channels/groups`、`/channels/{ch}/groups/{id}/policy` | 群策略管理 |
| POST | `/channels/feishu/events` | 飞书事件回调 |
| POST | `/channels/qq/webhook`、`/channels/qq/onebot` | QQ 官方 / OneBot 回调 |
| GET/POST | `/channels/wechat/callback` | 公众号回调 |
| GET/POST | `/channels/wechat/login/qrcode`、`login/status`、`logout`、`status` | iLink 扫码登录 |
| GET/POST | `/channels/wecom/callback`、`POST /channels/wecom/robot` | 企业微信回调 / 群机器人 |
| POST | `/channels/dingtalk/outgoing`、`/channels/dingtalk/robot` | 钉钉回调 / 群机器人 |
| POST | `/webhook/{channel}` | 通用渠道 Webhook |
| GET | `/health` | 健康检查（服务商/工具/技能/渠道状态） |

## 开发

```bash
uv sync --extra dev
uv run pytest        # 88 个测试
uv run ruff check app tests skills
```

## 路线图

- [x] 工具调用（时间、计算器、天气、搜索）
- [x] 语音对话（ASR + TTS）
- [x] 长期记忆、定时提醒、技能插件
- [x] 多渠道（飞书/QQ/微信 iLink/公众号/企业微信/钉钉/Telegram）与群聊触发模式
- [x] Web UI、Docker、CI
- [ ] 微信 iLink 媒体发送（CDN AES 上传）
- [ ] 语音 WebSocket 实时流式对话
- [ ] LangGraph Agent（多步任务编排）
- [ ] 长期记忆向量检索

## 安全提醒

切勿把真实 API 密钥写进代码或提交到仓库；密钥泄露后请立即在服务商后台轮换。微信 iLink 凭证文件（`data/wechat_ilink.json`）含 bot_token，等同于微信登录凭证，请妥善保管。建议开启 GitHub Secret Scanning 与 pre-commit 密钥扫描。
