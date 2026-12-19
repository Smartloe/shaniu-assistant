"""Super-agent v3 测试：Router/Worker、事件总线、Thread 订阅、Spill、
异步工具、投机执行、多信道输出、Watchdog。"""

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app.events import ACCEPT, CANDIDATE, IGNORE, EventBus, FastPathRules, SpillStore, Trigger
from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.router import Router, format_reply, is_complex, speculative_worth_delivering
from app.settings import Settings
from app.tools import (
    AsyncToolRunner,
    Tool,
    ToolRegistry,
    TurnGate,
    default_registry,
    make_read_spill_tool,
    make_tool_result_handler,
)
from app.watchdog import Finding, Watchdog, WatchdogStore
from app.worker import WorkerManager


def run(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------- 事件总线与两级过滤


def test_fast_path_accept_explicit_and_ignore_blacklist():
    bus = EventBus(rules=FastPathRules(ignore_senders={"bad"}))
    assert run(bus.publish(Trigger(source="qq", kind="message", text="傻妞在吗"))) == ACCEPT
    assert (
        run(bus.publish(Trigger(source="qq", kind="message", text="hi", sender_id="bad"))) == IGNORE
    )


def test_slow_path_judge_decides_candidate():
    async def judge(trigger):
        return "问题" in trigger.text

    bus = EventBus(judge=judge)
    assert run(bus.publish(Trigger(source="qq", kind="message", text="有个问题"))) == ACCEPT
    assert run(bus.publish(Trigger(source="qq", kind="message", text="闲聊一句"))) == IGNORE
    assert bus.stats["judged"] == 2


def test_event_bus_recent_and_stats():
    bus = EventBus()
    run(bus.publish(Trigger(source="web", kind="message", text="你好")))
    assert bus.stats["published"] == 1
    assert bus.recent(1)[0].text == "你好"
    assert CANDIDATE  # 常量存在


# ---------------------------------------------------------------- Spill 与链式召回


def test_spill_inline_and_read(tmp_path):
    store = SpillStore(str(tmp_path / "s.db"))
    inline, spill_id = store.inline_or_spill("短文本", 500)
    assert inline == "短文本" and spill_id is None
    long_text = "长" * 1000
    inline, spill_id = store.inline_or_spill(long_text, 100, related_ids=["trg-1"])
    assert spill_id is not None and spill_id in inline and "trg-1" in inline
    record = store.read(spill_id)
    assert record["content"] == long_text and record["related_ids"] == ["trg-1"]
    assert store.read("spill-nope") is None


def test_read_spill_tool(tmp_path):
    store = SpillStore(str(tmp_path / "s.db"))
    spill_id = store.spill("全文内容", related_ids=["trg-9"])
    registry = ToolRegistry()
    registry.register(make_read_spill_tool(store))
    out = run(registry.execute("read_spill", {"spill_id": spill_id}))
    assert "全文内容" in out and "trg-9" in out


# ---------------------------------------------------------------- Router / Worker / 订阅直通


def make_router(tmp_path):
    bus = EventBus(rules=FastPathRules(accept_sources={"web"}))
    workers = WorkerManager(str(tmp_path / "w.db"))
    spills = SpillStore(str(tmp_path / "w.db"))
    return Router(bus=bus, workers=workers, spills=spills), workers


def test_router_direct_reply_for_simple(tmp_path):
    router, _workers = make_router(tmp_path)

    async def direct(cid, text):
        return f"direct:{text}"

    async def worker_fn(w, text):
        return f"worker:{text}"

    reply = run(
        router.dispatch(
            Trigger(source="web", kind="message", text="你好", thread_id="c1"),
            conversation_id="c1",
            direct_fn=direct,
            worker_fn=worker_fn,
        )
    )
    assert reply == "direct:你好"
    assert router.stats["direct_replies"] == 1


def test_router_dispatches_complex_to_worker_and_thread_direct_pass(tmp_path):
    router, workers = make_router(tmp_path)
    calls = []

    async def direct(cid, text):
        return "direct"

    async def worker_fn(w, text):
        calls.append((w.id, text))
        return f"worker:{text}"

    long_text = "请帮我分析一下这个报错为什么会出现，并且给出完整的修复方案和验证步骤说明"
    reply = run(
        router.dispatch(
            Trigger(source="web", kind="message", text=long_text, thread_id="c9"),
            conversation_id="c9",
            direct_fn=direct,
            worker_fn=worker_fn,
        )
    )
    assert reply.startswith("worker:")
    assert router.stats["worker_dispatches"] == 1
    worker_id = calls[0][0]
    # 同 Thread 后续事件直通同一 Worker，不再新建
    reply2 = run(
        router.dispatch(
            Trigger(source="web", kind="message", text="继续", thread_id="c9"),
            conversation_id="c9",
            direct_fn=direct,
            worker_fn=worker_fn,
        )
    )
    assert reply2 == "worker:继续"
    assert router.stats["thread_direct_pass"] == 1
    assert calls[1][0] == worker_id
    # 交回后不再直通
    assert workers.handback(worker_id, "c9") is True
    assert workers.worker_for_thread("c9") is None


def test_subscription_store_many_to_many(tmp_path):
    workers = WorkerManager(str(tmp_path / "w.db"))
    w1 = workers.create("t1", "c1")
    w2 = workers.create("t1", "c2")
    workers.subscriptions.subscribe(w1.id, "t2")
    assert set(workers.subscriptions.subscribers_of("t1")) == {w1.id, w2.id}
    assert set(workers.subscriptions.threads_of(w1.id)) == {"t1", "t2"}


def test_worker_run_tracks_progress_and_failure(tmp_path):
    workers = WorkerManager(str(tmp_path / "w.db"))
    w = workers.create("t1", "c1")

    async def ok(worker, text):
        return "done"

    assert run(workers.run(w, "x", ok)) == "done"
    assert w.tasks_done == 1 and w.status == "done"

    async def boom(worker, text):
        raise RuntimeError("炸了")

    with pytest.raises(RuntimeError):
        run(workers.run(w, "x", boom))
    assert w.failures == 1 and w.status == "failed"


def test_is_complex_heuristic():
    assert is_complex("你好") is False
    assert is_complex("帮我查一下天气") is True
    assert is_complex("长" * 100) is True


# ---------------------------------------------------------------- 异步全双工工具


def test_async_tool_start_result_and_stop():
    registry = ToolRegistry()

    async def slow(args):
        await asyncio.sleep(0.05)
        return "slow-done"

    registry.register(
        Tool(
            name="slow",
            description="慢工具",
            parameters={"type": "object", "properties": {}},
            func=slow,
        )
    )
    runner = AsyncToolRunner()

    async def scenario():
        started = await runner.start(registry, "slow", {})
        task_id = started.split("task_id=")[1].split("（")[0]
        assert task_id.startswith("task-") and len(task_id) > 20  # uuid，不可猜测
        assert "仍在执行" in runner.result(task_id)
        await asyncio.sleep(0.12)
        assert runner.result(task_id) == "slow-done"
        started2 = await runner.start(registry, "slow", {})
        task_id2 = started2.split("task_id=")[1].split("（")[0]
        assert "已停止" in runner.stop(task_id2)
        await asyncio.sleep(0.02)
        assert runner.tasks[task_id2].status == "stopped"
        return started2

    run(scenario())


def test_default_registry_has_async_search_tools():
    registry = default_registry()
    assert {"web_search", "web_search_start", "web_search_stop", "web_search_result"} <= set(
        registry.tools
    )


# ---------------------------------------------------------------- 投机执行与多信道输出


def test_speculative_gate():
    assert speculative_worth_delivering("这是有用的回复内容", score=0.7) is True
    assert speculative_worth_delivering("这是有用的回复内容", score=0.3) is False
    assert speculative_worth_delivering("", score=1.0) is False
    assert speculative_worth_delivering("我不知道这个问题的答案", score=1.0) is False


def test_format_reply_im_group_truncates():
    long_reply = "第一句内容。" * 100
    out = format_reply(long_reply, channel="qq", is_group=True, im_group_max_chars=300)
    assert len(out) <= 301
    # 私聊与 Web 不截断
    assert format_reply(long_reply, channel="qq", is_group=False) == long_reply
    assert format_reply(long_reply, channel="web", is_group=True) == long_reply
    assert format_reply("短回复", channel="feishu", is_group=True) == "短回复"


# ---------------------------------------------------------------- Watchdog


def test_watchdog_detects_stale_and_failures(tmp_path):
    workers = WorkerManager(str(tmp_path / "w.db"))
    w = workers.create("t1", "c1")
    w.status = "running"
    w.last_progress_at = time.time() - 3600
    w.failures = 5
    w.last_error = "反复失败"
    watchdog = Watchdog(str(tmp_path / "w.db"), workers, stale_seconds=600, max_failures=3)
    findings = watchdog.check_once()
    kinds = {f.kind for f in findings}
    assert "stale_worker" in kinds and "repeated_failure" in kinds
    assert len(watchdog.store.recent()) >= 2


def test_watchdog_infra_check(tmp_path):
    workers = WorkerManager(str(tmp_path / "w.db"))
    watchdog = Watchdog(str(tmp_path / "w.db"), workers, infra_check=lambda: ["服务商 stub 不可用"])
    findings = watchdog.check_once()
    assert any(f.kind == "infra" for f in findings)


# ---------------------------------------------------------------- API 集成


class StubLLM:
    providers = []

    async def chat(self, messages, **kwargs):
        return ChatResult(content="希瑞哥哥，我在。", model="stub", provider="stub", tokens_used=7)

    async def stream_chat(self, messages, **_kwargs):
        yield "希瑞哥哥，我在。"

    def provider_status(self):
        return [{"name": "stub", "model": "stub", "available": True, "failures": 0}]

    async def aclose(self):
        return None


def make_client(tmp_path) -> TestClient:
    settings = Settings(
        openai_api_key="test-key",
        boot_password="",
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    return TestClient(create_app(settings, StubLLM(), store))


def test_superagent_endpoints(tmp_path):
    client = make_client(tmp_path)
    r = client.get("/superagent/status")
    assert r.status_code == 200
    assert r.json()["enabled"] is True
    assert "stats" in r.json()
    r2 = client.post("/watchdog/check")
    assert r2.status_code == 200 and "findings" in r2.json()
    r3 = client.get("/watchdog/status")
    assert r3.status_code == 200 and r3.json()["last_check_at"] is not None
    health = client.get("/health").json()
    assert health["superagent"]["enabled"] is True


def test_channel_chat_goes_through_router(tmp_path):
    client = make_client(tmp_path)
    r = client.post(
        "/webhook/qq",
        json={
            "message": "请帮我分析一下这个问题为什么会出现，并给出完整的处理方案说明",
            "user_id": "u1",
        },
    )
    assert r.status_code == 200
    status = client.get("/superagent/status").json()
    # webhook 私聊经 Router 分派；群聊同样增长 routed 统计
    r2 = client.post(
        "/webhook/qq",
        json={
            "message": "傻妞，请帮我分析一下这个问题为什么会出现，并给出完整的处理方案说明",
            "user_id": "u1",
            "is_group": True,
            "group_id": "g1",
            "mentions": ["qq-bot"],
        },
    )
    assert r2.status_code == 200
    status2 = client.get("/superagent/status").json()
    assert status2["stats"]["routed"] >= status["stats"]["routed"]


def test_group_proactive_speculative_delivers_when_worthy(tmp_path):
    client = make_client(tmp_path)
    client.put(
        "/channels/qq/groups/g2/policy",
        json={"mode": "proactive", "proactive_threshold": 0.5, "cooldown_seconds": 0},
    )
    r = client.post(
        "/webhook/qq",
        json={
            "message": "这是什么情况？谁知道怎么办？",
            "user_id": "u9",
            "is_group": True,
            "group_id": "g2",
        },
    )
    assert r.status_code == 200
    assert r.json()["skipped"] is False
    assert "希瑞哥哥" in r.json()["response"]
    # 投机草稿交付后与普通回复同口径扣能量（100 - 2）
    assert r.json()["energy"] == 98


# ---------------------------------------------------------------- Codex PR #3 P2 回归


def test_router_spilled_long_message_passes_inline_not_original(tmp_path):
    router, _workers = make_router(tmp_path)
    router.spill_budget_chars = 100
    seen = []

    async def direct(cid, text):
        seen.append(text)
        return "direct"

    async def worker_fn(w, text):
        seen.append(text)
        return "worker"

    long_text = "长" * 500
    trigger = Trigger(source="web", kind="message", text=long_text, thread_id="c-long")
    reply = run(
        router.dispatch(trigger, conversation_id="c-long", direct_fn=direct, worker_fn=worker_fn)
    )
    assert reply == "worker"
    assert seen and long_text not in seen[0]
    assert "read_spill(" in seen[0] and trigger.meta["spill_id"] in seen[0]
    # 原文可经 spill 展开
    assert router.spills.read(trigger.meta["spill_id"])["content"] == long_text


def test_async_search_tasks_scoped_to_conversation():
    registry = ToolRegistry()

    async def slow(args):
        await asyncio.sleep(0.05)
        return "secret-result"

    registry.register(
        Tool(
            name="slow",
            description="慢工具",
            parameters={"type": "object", "properties": {}},
            func=slow,
        )
    )
    runner = AsyncToolRunner()
    owner = {"conversation_id": "conv-a", "principal": "owner"}
    other = {"conversation_id": "conv-b", "principal": "qq:2"}

    async def scenario():
        started = await runner.start(registry, "slow", {}, owner)
        task_id = started.split("task_id=")[1].split("（")[0]
        # 他人会话查/停都视为不存在，且不能停掉任务
        assert "不存在" in runner.result(task_id, other)
        assert "不存在" in runner.stop(task_id, other)
        assert "不存在" in runner.result(task_id)  # 无 context 同样拒绝
        await asyncio.sleep(0.12)
        assert runner.result(task_id, owner) == "secret-result"

    run(scenario())


def test_telegram_private_webhook_goes_through_router(tmp_path):
    client = make_client(tmp_path)
    before = client.get("/superagent/status").json()["stats"]["routed"]
    r = client.post(
        "/webhook/telegram",
        json={
            "message": "请帮我分析一下这个问题为什么会出现，并给出完整的处理方案说明",
            "user_id": "tg1",
        },
    )
    assert r.status_code == 200
    assert r.json()["conversation_id"] == "telegram:tg1"
    after = client.get("/superagent/status").json()["stats"]
    assert after["routed"] == before + 1
    assert after["worker_dispatches"] >= 1


# ---------------------------------------------------------------- Codex PR #3 复审 P2 回归


class RecordingLLM(StubLLM):
    def __init__(self, content="希瑞哥哥，我在。"):
        self.content = content
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return ChatResult(content=self.content, model="stub", provider="stub", tokens_used=7)

    @property
    def last_system(self):
        return self.calls[-1][0]["content"]

    @property
    def last_user(self):
        return self.calls[-1][-1]["content"]


def make_client_with(tmp_path, llm, **settings_kwargs) -> TestClient:
    settings = Settings(
        openai_api_key="test-key",
        boot_password="",
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
        **settings_kwargs,
    )
    store = ConversationStore(settings.db_path)
    return TestClient(create_app(settings, llm, store))


def test_router_preserves_long_message_when_no_spill_reader(tmp_path):
    router, _workers = make_router(tmp_path)
    router.spill_budget_chars = 100
    router.spill_reader_available = False
    seen = []

    async def direct(cid, text):
        seen.append(text)
        return "direct"

    async def worker_fn(w, text):
        seen.append(text)
        return "worker"

    long_text = "长" * 500 + "尾巴标记"
    trigger = Trigger(source="web", kind="message", text=long_text, thread_id="c-noreader")
    reply = run(
        router.dispatch(
            trigger, conversation_id="c-noreader", direct_fn=direct, worker_fn=worker_fn
        )
    )
    assert reply == "worker"
    # 无 read_spill 可用时保留全文，不截断
    assert seen[0] == long_text
    assert trigger.meta.get("spill_skipped_no_reader") is True


def test_tools_disabled_long_message_reaches_model_in_full(tmp_path):
    llm = RecordingLLM()
    client = make_client_with(tmp_path, llm, tools_enabled=False)
    long_text = "请帮我分析：" + "细节" * 400 + "尾巴标记XYZ"
    r = client.post("/webhook/qq", json={"message": long_text, "user_id": "u1"})
    assert r.status_code == 200
    assert llm.last_user == long_text


def test_global_context_scoped_by_principal(tmp_path):
    router, _workers = make_router(tmp_path)
    router._remember("owner 的任务摘要", "owner")
    router._remember("qq:2 的任务摘要", "qq:2")
    assert "owner 的任务摘要" in router.global_context("owner")
    assert "qq:2" not in router.global_context("owner")
    assert "qq:2 的任务摘要" in router.global_context("qq:2")
    # 限长：超上限时丢弃最旧行
    for i in range(30):
        router._remember(f"第{i}行" + "x" * 100, "owner")
    ctx = router.global_context("owner", max_chars=500)
    assert len(ctx) <= 500


def test_global_context_injected_into_routed_chat(tmp_path):
    llm = RecordingLLM()
    client = make_client_with(tmp_path, llm)
    r1 = client.post(
        "/webhook/qq",
        json={
            "message": "请帮我分析紫色大象计划为什么会出现，并给出完整的处理方案说明",
            "user_id": "u1",
        },
    )
    assert r1.status_code == 200
    # 同一主体后续会话：系统提示带上全局近况（含上一任务摘要）
    r2 = client.post("/webhook/qq", json={"message": "继续说说", "user_id": "u1"})
    assert r2.status_code == 200
    assert "全局近况" in llm.last_system
    assert "紫色大象计划" in llm.last_system
    # 不同主体：看不到 u1 的摘要（principal 隔离）
    r3 = client.post("/webhook/qq", json={"message": "继续说说", "user_id": "u2"})
    assert r3.status_code == 200
    assert "紫色大象计划" not in llm.last_system
    # 群聊：不注入跨会话摘要
    r4 = client.post(
        "/webhook/qq",
        json={
            "message": "傻妞，请帮我分析一下这个问题为什么会出现，并给出完整的处理方案说明",
            "user_id": "u1",
            "is_group": True,
            "group_id": "g9",
            "mentions": ["qq-bot"],
        },
    )
    assert r4.status_code == 200
    assert "全局近况" not in llm.last_system


def test_tool_result_routed_back_to_requester(tmp_path):
    store = ConversationStore(str(tmp_path / "c.db"))
    store.ensure_conversation("conv-a")  # 真实管线在发起回合时已建档
    workers = WorkerManager(str(tmp_path / "c.db"))
    worker = workers.create("conv-a", "conv-a", "owner")
    delivered = []

    async def deliver(conv_id, text):
        delivered.append((conv_id, text))

    bus = EventBus()
    bus.subscribe(make_tool_result_handler(store, workers=workers, deliver=deliver))

    registry = ToolRegistry()

    async def slow(args):
        await asyncio.sleep(0.05)
        return "搜索到的答案"

    registry.register(
        Tool(
            name="slow",
            description="慢工具",
            parameters={"type": "object", "properties": {}},
            func=slow,
        )
    )
    runner = AsyncToolRunner()
    ctx = {"conversation_id": "conv-a", "principal": "owner", "event_bus": bus}

    async def scenario():
        await runner.start(registry, "slow", {}, ctx)
        await asyncio.sleep(0.15)

    run(scenario())
    history = store.history("conv-a")
    assert any("搜索到的答案" in m["content"] for m in history)
    assert delivered and delivered[0][0] == "conv-a" and "搜索到的答案" in delivered[0][1]
    assert "搜索到的答案" in worker.last_result
    # 归属不一致的事件被丢弃，不串话
    bad = Trigger(
        source="tool",
        kind="tool_result",
        text="别人的结果",
        thread_id="conv-b",
        meta={"task_id": "task-x", "conversation_id": "conv-a", "principal": "owner"},
    )
    run(bus.publish(bad))
    assert store.history("conv-b") == []
    assert all("别人的结果" not in m["content"] for m in store.history("conv-a"))


def test_speculative_undelivered_draft_does_not_consume_energy(tmp_path):
    llm = RecordingLLM(content="我不知道这个问题的答案，帮不上忙。")
    client = make_client_with(tmp_path, llm)
    client.put(
        "/channels/qq/groups/g3/policy",
        json={"mode": "proactive", "proactive_threshold": 0.5, "cooldown_seconds": 0},
    )
    r = client.post(
        "/webhook/qq",
        json={
            "message": "这是什么情况？谁知道怎么办？",
            "user_id": "u9",
            "is_group": True,
            "group_id": "g3",
        },
    )
    assert r.status_code == 200
    assert r.json()["skipped"] is True
    assert r.json()["energy"] == 100


# ---------------------------------------------------------------- Codex PR #3 再复审 P2 回归


def test_status_endpoints_require_api_key_and_redact_when_unset(tmp_path):
    # 配置了 SERVICE_API_KEY：无 key / 错 key 一律 401，带对了才给明细
    llm = RecordingLLM()
    client = make_client_with(tmp_path, llm, service_api_key="svc-test-key")
    assert client.get("/superagent/status").status_code == 401
    assert client.get("/superagent/status", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/watchdog/status").status_code == 401
    assert client.post("/watchdog/check").status_code == 401
    ok = client.get("/superagent/status", headers={"X-API-Key": "svc-test-key"})
    assert ok.status_code == 200 and "workers" in ok.json()
    ok2 = client.get("/watchdog/status", headers={"X-API-Key": "svc-test-key"})
    assert ok2.status_code == 200 and "findings" in ok2.json()

    # 未配置 key：只给计数摘要，Worker 记录/Trigger 文本/findings 明细不出门
    client2 = make_client_with(tmp_path / "b", RecordingLLM())
    r = client2.post(
        "/webhook/qq",
        json={"message": "请帮我分析紫色大象计划为什么会出现，并给出完整方案", "user_id": "u1"},
    )
    assert r.status_code == 200
    status = client2.get("/superagent/status")
    assert status.status_code == 200
    body = status.json()
    assert body["workers"] == {"count": body["workers"]["count"]}
    assert "recent_triggers" not in body
    assert "紫色大象计划" not in status.text
    assert "last_result" not in status.text and "conversation_id" not in status.text
    wd = client2.get("/watchdog/status").json()
    assert "findings" not in wd and "findings_count" in wd
    health = client2.get("/health")
    assert "last_result" not in health.text and "紫色大象计划" not in health.text


def test_channel_boot_password_authenticates_without_leaking(tmp_path):
    password = "pw-test-9527"
    settings = Settings(
        openai_api_key="sk-test",
        boot_password=password,
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    llm = RecordingLLM()
    client = TestClient(create_app(settings, llm, store))

    r1 = client.post("/webhook/qq", json={"message": "开机", "user_id": "u1"})
    assert r1.status_code == 200 and "请输入开机密码" in r1.json()["response"]
    # 渠道发正确开机密码：认证用原文，必须成功（此前被打码误伤）
    r2 = client.post("/webhook/qq", json={"message": password, "user_id": "u1"})
    assert r2.status_code == 200 and "认证成功" in r2.json()["response"]

    # 密码不进会话历史、事件总线、全局摘要、模型上下文
    history = store.history("qq:u1")
    assert all(password not in m["content"] for m in history)
    router = client.app.state.router
    assert all(password not in line for _p, _c, line in router.global_digest)
    assert all(password not in t.text for t in client.app.state.event_bus.recent(20))
    assert all(
        password not in str(m) for call in llm.calls for m in call
    )


def test_group_async_result_not_pushed_private_is(tmp_path):
    store = ConversationStore(str(tmp_path / "c.db"))
    store.ensure_conversation("feishu:oc_group123")
    store.ensure_conversation("feishu:ou_user456")
    delivered = []

    async def deliver(conv_id, text):
        delivered.append((conv_id, text))

    bus = EventBus()
    bus.subscribe(make_tool_result_handler(store, deliver=deliver))
    registry = ToolRegistry()

    async def slow(args):
        await asyncio.sleep(0.02)
        return "后台答案"

    registry.register(
        Tool(
            name="slow",
            description="慢工具",
            parameters={"type": "object", "properties": {}},
            func=slow,
        )
    )
    runner = AsyncToolRunner()

    async def scenario():
        # 群聊来源：会话 ID 与私聊同为 channel:<id>，靠 is_group 区分
        await runner.start(
            registry,
            "slow",
            {},
            {
                "conversation_id": "feishu:oc_group123",
                "principal": "feishu:u1",
                "is_group": True,
                "event_bus": bus,
            },
        )
        # 私聊来源：应主动推送
        await runner.start(
            registry,
            "slow",
            {},
            {
                "conversation_id": "feishu:ou_user456",
                "principal": "feishu:u1",
                "is_group": False,
                "event_bus": bus,
            },
        )
        await asyncio.sleep(0.12)

    run(scenario())
    # 群聊只落库不推送（绝不能把群 ID 当 open_id 私聊发送）
    assert any("后台答案" in m["content"] for m in store.history("feishu:oc_group123"))
    assert all(conv != "feishu:oc_group123" for conv, _t in delivered)
    # 私聊正常推送
    assert any(conv == "feishu:ou_user456" and "后台答案" in t for conv, t in delivered)


def test_wrong_password_attempt_while_awaiting_is_redacted_everywhere(tmp_path):
    password = "pw-test-9527"
    wrong_attempt = "wrong-attempt-31337"
    settings = Settings(
        openai_api_key="sk-test",
        boot_password=password,
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    llm = RecordingLLM()
    client = TestClient(create_app(settings, llm, store))

    r1 = client.post("/webhook/qq", json={"message": "开机", "user_id": "u1"})
    assert r1.status_code == 200 and "请输入开机密码" in r1.json()["response"]
    # 等待认证时输错：尝试内容按敏感内容处理，不得进历史/总线/digest
    r2 = client.post("/webhook/qq", json={"message": wrong_attempt, "user_id": "u1"})
    assert r2.status_code == 200 and "密码错误" in r2.json()["response"]

    history = store.history("qq:u1")
    assert all(wrong_attempt not in m["content"] for m in history)
    assert any("开机密码已隐藏" in m["content"] for m in history)
    router = client.app.state.router
    assert all(wrong_attempt not in line for _p, _c, line in router.global_digest)
    assert all(wrong_attempt not in t.text for t in client.app.state.event_bus.recent(20))

    # 之后重新开机并输对，仍能认证成功（认证校验用原文）
    client.post("/webhook/qq", json={"message": "开机", "user_id": "u1"})
    r3 = client.post("/webhook/qq", json={"message": password, "user_id": "u1"})
    assert r3.status_code == 200 and "认证成功" in r3.json()["response"]

    # 认证后正常对话：错输尝试与正确密码都不进模型上下文（含全局近况注入）
    r4 = client.post("/webhook/qq", json={"message": "你好傻妞", "user_id": "u1"})
    assert r4.status_code == 200
    assert llm.calls
    assert all(wrong_attempt not in str(m) for call in llm.calls for m in call)
    assert all(password not in str(m) for call in llm.calls for m in call)


def test_group_truncated_reply_persisted_as_sent(tmp_path):
    tail_marker = "未见尾巴标记XYZ"
    long_reply = "这是一段很长的群聊回复内容。" * 20 + tail_marker
    settings = Settings(
        openai_api_key="sk-test",
        boot_password="",
        db_path=str(tmp_path / "api.db"),
        im_group_reply_max_chars=50,
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    llm = RecordingLLM(content=long_reply)
    client = TestClient(create_app(settings, llm, store))

    r = client.post(
        "/webhook/qq",
        json={
            "message": "傻妞，讲讲这个事情",
            "user_id": "u1",
            "is_group": True,
            "group_id": "g-trunc",
            "mentions": ["qq-bot"],
        },
    )
    assert r.status_code == 200
    sent = r.json()["response"]
    assert sent and len(sent) < len(long_reply) and tail_marker not in sent

    # 落库历史与群里实际发出的一致，未见尾巴不进后续上下文
    history = store.history("qq:g-trunc")
    assistant_msgs = [m["content"] for m in history if m["role"] == "assistant"]
    assert assistant_msgs and assistant_msgs[-1] == sent
    assert all(tail_marker not in m["content"] for m in history)


# ---------------------------------------------------------------- Codex PR #3 第五轮 P2 回归


def test_async_result_queued_until_turn_persisted(tmp_path):
    """异步结果在发起回合落库前完成时排队，历史顺序为 问题→回复→结果。"""
    store = ConversationStore(str(tmp_path / "c.db"))
    store.ensure_conversation("conv-a")
    gate = TurnGate()
    bus = EventBus()
    bus.subscribe(make_tool_result_handler(store, gate=gate))
    trigger = Trigger(
        source="tool",
        kind="tool_result",
        text="搜索到的答案",
        thread_id="conv-a",
        meta={
            "task_id": "task-1",
            "tool_name": "web_search",
            "status": "done",
            "conversation_id": "conv-a",
            "principal": "owner",
        },
    )

    async def scenario():
        gate.begin("conv-a")  # 发起回合进行中，尚未落库
        await bus.publish(trigger)
        # 结果已到达但不得抢在问题/回复之前落库
        assert store.history("conv-a") == []
        store.append("conv-a", "user", "帮我搜一下")
        store.append("conv-a", "assistant", "好的，后台搜索中。")
        await gate.end("conv-a")

    run(scenario())
    history = store.history("conv-a")
    assert [m["role"] for m in history] == ["user", "assistant", "assistant"]
    assert "搜索到的答案" in history[-1]["content"]


def test_spill_bound_to_conversation_and_purged_on_delete(tmp_path):
    """Spill 存档绑会话/主体：跨会话读不到，删会话时同步清理。"""
    spills = SpillStore(str(tmp_path / "s.db"))
    spill_id = spills.spill(
        "某人的长消息全文", conversation_id="qq:u1", principal="qq:u1"
    )
    tool = make_read_spill_tool(spills)
    # 本会话可读
    ok = run(
        tool.func(
            {
                "spill_id": spill_id,
                "_context": {"conversation_id": "qq:u1", "principal": "qq:u1"},
            }
        )
    )
    assert "某人的长消息全文" in ok
    # 跨会话/跨主体读不到
    denied = run(
        tool.func(
            {
                "spill_id": spill_id,
                "_context": {"conversation_id": "qq:u2", "principal": "qq:u2"},
            }
        )
    )
    assert "某人的长消息全文" not in denied
    # 删会话清理存档
    assert spills.delete_for_conversation("qq:u1") == 1
    assert spills.read(spill_id) is None


def test_delete_conversation_purges_spill_and_router_digest(tmp_path):
    """DELETE 会话后 Spill 全文与 Router 摘要都不残留。"""
    client = make_client(tmp_path)
    long_text = "请分析这段很长的材料：" + "内容" * 400
    r = client.post("/webhook/qq", json={"message": long_text, "user_id": "u-del"})
    assert r.status_code == 200
    app = client.app
    router = app.state.router
    spill_store = app.state.spill_store
    assert any(conv == "qq:u-del" for _p, conv, _line in router.global_digest)
    # 存档确实绑了该会话
    assert spill_store.delete_for_conversation("qq:nobody") == 0

    r2 = client.delete("/conversations/qq:u-del")
    assert r2.status_code == 200
    assert all(conv != "qq:u-del" for _p, conv, _line in router.global_digest)
    # 该会话的 Spill 已被删（再删为 0 条）
    assert spill_store.delete_for_conversation("qq:u-del") == 0
    # 摘要不再注入后续上下文
    assert "qq:u-del" not in router.global_context("qq:u-del")


def test_router_forget_conversation_clears_digest(tmp_path):
    router, _workers = make_router(tmp_path)
    router._remember("会话A的摘要", "owner", "conv-a")
    router._remember("会话B的摘要", "owner", "conv-b")
    assert router.forget_conversation("conv-a") == 1
    ctx = router.global_context("owner")
    assert "会话A的摘要" not in ctx and "会话B的摘要" in ctx


def test_speculative_group_reply_with_alert_within_cap(tmp_path):
    """投机群回复追加低能量警报后仍不超字数上限，警报完整保留。"""
    cap = 80
    settings = Settings(
        openai_api_key="test",
        boot_password="",
        db_path=str(tmp_path / "api.db"),
        im_group_reply_max_chars=cap,
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    llm = RecordingLLM(content="这是一段很长的投机草稿内容，需要被截断处理。" * 10)
    client = TestClient(create_app(settings, llm, store))
    client.put(
        "/channels/qq/groups/g-cap/policy",
        json={
            "mode": "proactive",
            "proactive_threshold": 0.5,
            "cooldown_seconds": 0,
            "max_replies_per_hour": 1000,
        },
    )
    last = None
    # 每条交付扣 2 点能量，40 条后能量 20 触发低能量警报
    for _ in range(41):
        r = client.post(
            "/webhook/qq",
            json={
                "message": "这是什么情况？谁知道怎么办？",
                "user_id": "u9",
                "is_group": True,
                "group_id": "g-cap",
            },
        )
        assert r.status_code == 200
        last = r.json()
        assert last["skipped"] is False
        assert len(last["response"]) <= cap
    assert "警报警报" in last["response"]


# ---------------------------------------------------------------- Codex PR #3 第六/七轮 P2 回归


def test_async_result_for_deleted_conversation_is_dropped(tmp_path):
    """会话已删除时晚到的异步结果整条丢弃，不复活会话、不送达。"""
    store = ConversationStore(str(tmp_path / "c.db"))
    store.ensure_conversation("conv-del")
    store.append("conv-del", "user", "帮我搜一下")
    delivered = []

    async def deliver(conv_id, text):
        delivered.append((conv_id, text))

    gate = TurnGate()
    bus = EventBus()
    bus.subscribe(make_tool_result_handler(store, deliver=deliver, gate=gate))
    trigger = Trigger(
        source="tool",
        kind="tool_result",
        text="迟到的搜索结果",
        thread_id="conv-del",
        meta={
            "task_id": "task-del",
            "tool_name": "web_search",
            "status": "done",
            "conversation_id": "conv-del",
            "principal": "owner",
        },
    )

    async def scenario():
        gate.begin("conv-del")  # 回合进行中，结果先排队
        await bus.publish(trigger)
        assert store.delete_conversation("conv-del") is True  # 排队期间被删
        await gate.end("conv-del")  # 刷出时应发现已删并丢弃
        # 无闸门直达已删会话同样丢弃
        await bus.publish(trigger)

    run(scenario())
    assert store.history("conv-del") == []
    assert all(c["id"] != "conv-del" for c in store.list_conversations())
    assert delivered == []
    # append_if_exists 本身不重建
    assert store.append_if_exists("conv-del", "assistant", "x") is False
    assert all(c["id"] != "conv-del" for c in store.list_conversations())


def test_watchdog_honors_max_failures_threshold(tmp_path):
    """未达 max_failures 不报 repeated_failure；达到（或阈值为 1）才报。"""
    workers = WorkerManager(str(tmp_path / "w.db"))
    w = workers.create("t1", "c1")
    w.status = "failed"
    w.failures = 1
    w.last_error = "第一次失败"
    watchdog = Watchdog(str(tmp_path / "w.db"), workers, max_failures=3)
    assert not any(f.kind == "repeated_failure" for f in watchdog.check_once())
    w.failures = 3
    assert any(f.kind == "repeated_failure" for f in watchdog.check_once())
    # 阈值配为 1 时首次失败即告警
    w.failures = 1
    strict = Watchdog(str(tmp_path / "w2.db"), workers, max_failures=1)
    assert any(f.kind == "repeated_failure" for f in strict.check_once())


def test_async_runner_bounds_finished_task_retention():
    """已完成任务记录有界保留：超量/超龄清理，近期结果仍可查。"""
    registry = ToolRegistry()

    async def quick(args):
        return f"result-{args.get('n')}"

    registry.register(
        Tool(
            name="quick",
            description="快工具",
            parameters={"type": "object", "properties": {}},
            func=quick,
        )
    )
    runner = AsyncToolRunner(max_finished_tasks=2, finished_ttl_seconds=3600)
    ctx = {"conversation_id": "conv-a", "principal": "owner"}

    async def scenario():
        ids = []
        for n in range(4):
            started = await runner.start(registry, "quick", {"n": n}, ctx)
            ids.append(started.split("task_id=")[1].split("（")[0])
            await asyncio.sleep(0.02)  # 等该任务完成并触发清理
        return ids

    ids = run(scenario())
    assert len(runner.tasks) <= 2
    assert runner._handles == {}
    assert "不存在" in runner.result(ids[0], ctx)  # 最旧的已被清理
    assert runner.result(ids[-1], ctx) == "result-3"  # 最近的仍可查
    # stop 已结束任务仍给出状态而非“不存在”
    assert "已结束" in runner.stop(ids[-1], ctx)

    # 超龄清理
    expiring = AsyncToolRunner(max_finished_tasks=10, finished_ttl_seconds=0.01)

    async def scenario2():
        started = await expiring.start(registry, "quick", {"n": 9}, ctx)
        task_id = started.split("task_id=")[1].split("（")[0]
        await asyncio.sleep(0.03)
        return task_id

    task_id = run(scenario2())
    assert "不存在" in expiring.result(task_id, ctx)


def test_stream_turn_gates_async_results(tmp_path):
    """流式回合（带工具）落库前异步结果排队，历史顺序为 问题→回复→结果。"""
    settings = Settings(
        openai_api_key="test-key",
        boot_password="test-boot-pw",
        db_path=str(tmp_path / "api.db"),
        _env_file=None,
    )
    store = ConversationStore(settings.db_path)
    holder = {}

    class PublishingLLM(StubLLM):
        async def chat(self, messages, **kwargs):
            # 模拟工具循环中异步搜索先完成、结果事件已回投
            bus = holder["app"].state.event_bus
            await bus.publish(
                Trigger(
                    source="tool",
                    kind="tool_result",
                    text="流式搜索结果",
                    thread_id="conv-stream",
                    meta={
                        "task_id": "task-stream",
                        "tool_name": "web_search",
                        "status": "done",
                        "conversation_id": "conv-stream",
                        "principal": "owner",
                    },
                )
            )
            # 回合未落库，结果不得抢先进入历史
            assert store.history("conv-stream") == []
            return ChatResult(
                content="好的，后台搜索中。", model="stub", provider="stub", tokens_used=7
            )

    app = create_app(settings, PublishingLLM(), store)
    holder["app"] = app
    client = TestClient(app)
    r_boot = client.post("/session/conv-stream/boot", json={"password": "test-boot-pw"})
    assert r_boot.json()["booted"] is True
    r = client.post(
        "/chat/stream",
        json={"message": "帮我搜一下", "conversation_id": "conv-stream"},
    )
    assert r.status_code == 200 and '"done"' in r.text
    history = store.history("conv-stream")
    assert [m["role"] for m in history] == ["user", "assistant", "assistant"]
    assert history[0]["content"] == "帮我搜一下"
    assert "流式搜索结果" in history[-1]["content"]


# ---------------------------------------------------------------- v3 收尾小修回归


def test_watchdog_findings_bounded_and_deduped(tmp_path):
    """持续问题不无限插入 finding：窗口内去重刷新，总量封顶修剪。"""
    workers = WorkerManager(str(tmp_path / "w.db"))
    w = workers.create("t1", "c1")
    w.status = "running"
    base = time.time()
    w.last_progress_at = base - 3600
    watchdog = Watchdog(
        str(tmp_path / "w.db"),
        workers,
        stale_seconds=600,
        max_findings=5,
        dedupe_window_seconds=3600,
    )
    # 周期巡检同一持续卡死问题：每轮都报，但落库只保留一条并刷新
    for i in range(10):
        findings = watchdog.check_once(now=base + i * 60)
        assert any(f.kind == "stale_worker" for f in findings)
    rows = watchdog.store.recent(100)
    assert len([r for r in rows if r["kind"] == "stale_worker"]) == 1
    # 去重窗口外再次出现视为新事件
    watchdog.check_once(now=base + 7200)
    rows = watchdog.store.recent(100)
    assert len([r for r in rows if r["kind"] == "stale_worker"]) == 2
    # 不同目标持续产生新 finding 时总量封顶，只保留最近 max_findings 条
    for n in range(10):
        other = workers.create(f"t{n + 2}", f"c{n + 2}")
        other.status = "running"
        other.last_progress_at = base - 3600
        watchdog.check_once(now=base + 7300 + n)
    assert len(watchdog.store.recent(100)) <= 5


def test_turn_gate_held_while_draining():
    """排空期间闸门保持关闭：新结果继续排队，新回合等排空后才开始。"""
    gate = TurnGate()
    order: list[str] = []
    release = asyncio.Event()

    async def first() -> None:
        await release.wait()  # 模拟渠道送达 await 网络 I/O
        order.append("first")

    async def second() -> None:
        order.append("second")

    async def third() -> None:
        order.append("third")

    async def scenario() -> None:
        gate.begin("conv-drain")
        assert gate.defer("conv-drain", first)
        assert gate.defer("conv-drain", second)
        drain = asyncio.create_task(gate.end("conv-drain"))
        await asyncio.sleep(0.02)  # 排空已开始，卡在 first 的送达上
        # 排空期间到达的结果不得插队立即执行，只能排队
        assert gate.defer("conv-drain", third)
        # 新回合须等排空完成
        waiter = asyncio.create_task(gate.wait_idle("conv-drain"))
        await asyncio.sleep(0.02)
        assert not waiter.done()
        assert order == []
        release.set()
        await drain
        await waiter
        # 全部按到达顺序送达后闸门才放行
        assert order == ["first", "second", "third"]
        assert not gate.defer("conv-drain", second)

    run(scenario())


def test_watchdog_distinct_infra_findings_not_deduped(tmp_path):
    """多个独立 infra 问题不得互相覆盖：同问题去重、不同问题各留一条。"""
    workers = WorkerManager(str(tmp_path / "w.db"))
    problems = ["模型服务商 a 当前不可用", "模型服务商 b 当前不可用", "数据库不可达：locked"]
    watchdog = Watchdog(
        str(tmp_path / "w.db"),
        workers,
        infra_check=lambda: list(problems),
        dedupe_window_seconds=3600,
    )
    base = time.time()
    watchdog.check_once(now=base)
    # 窗口内重复巡检：同一批问题只刷新，不新增、不互相覆盖
    watchdog.check_once(now=base + 60)
    rows = [r for r in watchdog.store.recent(100) if r["kind"] == "infra"]
    assert sorted(r["detail"] for r in rows) == sorted(problems)
    assert all(r["created_at"] == base + 60 for r in rows)


def test_watchdog_refreshed_finding_ordered_by_refresh_time(tmp_path):
    """去重刷新后按刷新时间排序与修剪：活跃行不沉底、不被当最旧误删。"""
    store = WatchdogStore(
        str(tmp_path / "w.db"), max_findings=3, dedupe_window_seconds=3600
    )
    base = time.time()
    assert store.add(Finding("stale_worker", "w1", "卡死", base))
    assert store.add(Finding("stale_worker", "w2", "卡死", base + 10))
    assert store.add(Finding("stale_worker", "w3", "卡死", base + 20))
    # w1 持续被刷新（去重），刷新时间最新，应排到最前
    assert not store.add(Finding("stale_worker", "w1", "仍卡死", base + 30))
    rows = store.recent(100)
    assert [r["target"] for r in rows] == ["w1", "w3", "w2"]
    # 新增 w4 触发封顶修剪：按刷新时间淘汰最旧的 w2，而非插入最早的 w1
    assert store.add(Finding("stale_worker", "w4", "卡死", base + 40))
    rows = store.recent(100)
    assert [r["target"] for r in rows] == ["w4", "w1", "w3"]


def test_watchdog_legacy_overflow_trimmed_on_init_and_dedupe(tmp_path):
    """旧库 findings 已超上限：初始化与去重刷新路径都须修剪到上限。"""
    import sqlite3

    db = str(tmp_path / "w.db")
    base = time.time()
    # 模拟封顶前的旧库：无 dedupe_key 列，存量 10 条 > 上限 3
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE watchdog_findings ("
        " id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " kind TEXT NOT NULL, target TEXT NOT NULL,"
        " detail TEXT NOT NULL, created_at REAL NOT NULL)"
    )
    for n in range(10):
        conn.execute(
            "INSERT INTO watchdog_findings (kind, target, detail, created_at)"
            " VALUES (?, ?, ?, ?)",
            ("stale_worker", f"w{n}", "卡死", base + n * 10),
        )
    conn.commit()
    conn.close()

    # 初始化即修剪：只保留刷新时间最近的 3 条
    store = WatchdogStore(db, max_findings=3, dedupe_window_seconds=3600)
    rows = store.recent(100)
    assert [r["target"] for r in rows] == ["w9", "w8", "w7"]

    # 人为再塞回超上限存量，随后仅走去重刷新（不新增行）也须修剪
    conn = sqlite3.connect(db)
    for n in range(5):
        conn.execute(
            "INSERT INTO watchdog_findings"
            " (kind, target, detail, created_at, dedupe_key)"
            " VALUES (?, ?, ?, ?, '')",
            ("stale_worker", f"old{n}", "卡死", base - 1000 + n),
        )
    conn.commit()
    conn.close()
    assert not store.add(Finding("stale_worker", "w9", "仍卡死", base + 100))
    rows = store.recent(100)
    assert [r["target"] for r in rows] == ["w9", "w8", "w7"]
