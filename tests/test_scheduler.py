import asyncio
from datetime import datetime, timedelta
from typing import ClassVar

from fastapi.testclient import TestClient

from app.llm import ChatResult
from app.main import create_app
from app.memory import ConversationStore
from app.scheduler import TZ, JobStore, Scheduler, compute_next_run, make_scheduler_tools
from app.settings import Settings
from app.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


def test_compute_next_run():
    now = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    assert compute_next_run(delay_minutes=30, now=now) == now + timedelta(minutes=30)
    assert compute_next_run(at_time="09:00", now=now).day == 18  # 已过 → 明天
    assert compute_next_run(at_time="11:30", now=now).hour == 11
    assert compute_next_run(run_at="2026-12-20T08:00:00+08:00", now=now).day == 20


def test_due_jobs_compare_instants_across_timezones(tmp_path):
    # 02:00Z == 10:00+08:00：按文本字典序会误判为早于 09:00+08:00，必须按时刻比较
    store = JobStore(str(tmp_path / "j.db"))
    store.add("c1", "跨时区提醒", datetime.fromisoformat("2026-12-17T02:00:00+00:00"))
    at_0900 = datetime(2026, 12, 17, 9, 0, tzinfo=TZ)
    at_1000 = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    assert store.due_jobs(at_0900) == []
    due = store.due_jobs(at_1000)
    assert len(due) == 1 and due[0]["text"] == "跨时区提醒"
    # run_at 带 Z 后缀也要落到正确的本地时刻
    nxt = compute_next_run(run_at="2026-12-17T02:00:00+00:00", now=at_0900)
    assert nxt.astimezone(TZ).hour == 10


def test_job_store_and_tick_once(tmp_path):
    store = JobStore(str(tmp_path / "j.db"))
    fired = []
    scheduler = Scheduler(store, on_fire=fired.append)
    now = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    job_id = store.add("conv1", "喝水", now - timedelta(minutes=1))
    store.add("conv1", "未来提醒", now + timedelta(hours=1))

    result = run(scheduler.tick(now))
    assert [j["id"] for j in result] == [job_id]
    assert fired[0]["text"] == "喝水"
    assert store.events()[0]["text"] == "喝水"
    # 一次性提醒触发后失效，重复 tick 不再触发
    assert run(scheduler.tick(now)) == []
    assert len(store.list()) == 1
    assert store.cancel(store.list()[0]["id"]) is True
    assert store.list() == []
    store.close()


def test_daily_repeat_advances(tmp_path):
    store = JobStore(str(tmp_path / "j.db"))
    scheduler = Scheduler(store)
    now = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    store.add("c", "晨跑", now - timedelta(hours=2), repeat="daily")
    run(scheduler.tick(now))
    jobs = store.list()
    assert len(jobs) == 1
    assert datetime.fromisoformat(jobs[0]["next_run"]) > now
    store.close()


def test_scheduler_tools(tmp_path):
    store = JobStore(str(tmp_path / "j.db"))
    registry = ToolRegistry()
    for tool in make_scheduler_tools(Scheduler(store)):
        registry.register(tool)
    ctx = {"conversation_id": "conv9"}
    text = run(
        registry.execute("set_reminder", '{"text": "开会", "delay_minutes": 15}', context=ctx)
    )
    assert "提醒已设置" in text and "开会" in text
    listed = run(registry.execute("list_reminders", "{}", context=ctx))
    assert "开会" in listed
    store.close()


class StubLLM:
    providers: ClassVar[list] = []

    async def chat(self, messages, **_kwargs):
        return ChatResult(content="好的。", model="stub", provider="stub")

    async def stream_chat(self, messages, **_kwargs):
        yield "好"

    def provider_status(self):
        return []

    async def aclose(self):
        return None


def test_reminder_endpoints_and_delivery(tmp_path):
    settings = Settings(openai_api_key="test-key", db_path=str(tmp_path / "a.db"), _env_file=None)
    store = ConversationStore(settings.db_path)
    app = create_app(settings, StubLLM(), store)
    client = TestClient(app)

    r = client.post(
        "/reminders",
        json={
            "text": "喝水",
            "conversation_id": "conv1",
            "run_at": "2026-12-17T09:00:00+08:00",
        },
    )
    assert r.status_code == 200
    job_id = r.json()["id"]
    assert client.get("/reminders").json()["total"] == 1

    now = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    run(app.state.scheduler.tick(now))

    due = client.get("/reminders/due").json()
    assert due["total"] == 1 and due["events"][0]["text"] == "喝水"
    # 提醒已写入会话历史
    history = store.history("conv1")
    assert any("⏰ 提醒：喝水" in m["content"] for m in history)
    # 一次性提醒已失效
    assert client.get("/reminders").json()["total"] == 0
    assert client.delete(f"/reminders/{job_id}").status_code == 404


def test_reminder_callback_failure_retries_with_backoff(tmp_path):
    """投递回调抛错时不标记 fired：一次性提醒保留，退避后重试成功才失效。"""
    store = JobStore(str(tmp_path / "j.db"))
    calls = {"n": 0}

    def flaky(job):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("sqlite transient error")

    scheduler = Scheduler(store, on_fire=flaky, retry_base_seconds=60)
    now = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    store.add("conv1", "喝水", now - timedelta(minutes=1))

    # 第一次回调失败：未触发、未记事件、提醒仍 active
    assert run(scheduler.tick(now)) == []
    assert store.events() == []
    jobs = store.list()
    assert len(jobs) == 1 and jobs[0]["failures"] == 1

    # 退避期内不重试（避免高频打转）
    assert run(scheduler.tick(now + timedelta(seconds=30))) == []
    assert calls["n"] == 1

    # 退避到期后重试成功：触发、记事件、一次性提醒失效
    fired = run(scheduler.tick(now + timedelta(seconds=61)))
    assert [j["text"] for j in fired] == ["喝水"]
    assert calls["n"] == 2
    assert store.events()[0]["text"] == "喝水"
    assert store.list() == []
    store.close()


def test_reminder_backoff_does_not_overflow_after_many_failures(tmp_path):
    """failures 极大（连续失败上千次）时退避计算不能溢出，仍按上限重试。"""
    store = JobStore(str(tmp_path / "j.db"))

    def always_fail(job):
        raise RuntimeError("still down")

    scheduler = Scheduler(store, on_fire=always_fail, retry_base_seconds=60)
    now = datetime(2026, 12, 17, 10, 0, tzinfo=TZ)
    job_id = store.add("conv1", "喝水", now - timedelta(minutes=1))
    store._conn.execute("UPDATE jobs SET failures = 2000 WHERE id = ?", (job_id,))
    store._conn.commit()

    assert run(scheduler.tick(now)) == []
    jobs = store.list()
    assert len(jobs) == 1 and jobs[0]["failures"] == 2001
    store.close()
