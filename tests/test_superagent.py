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
from app.tools import AsyncToolRunner, Tool, ToolRegistry, default_registry, make_read_spill_tool
from app.watchdog import Watchdog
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
