from app.memory import ConversationStore


def test_roundtrip_and_persistence(tmp_path):
    db = str(tmp_path / "test.db")
    store = ConversationStore(db)
    conv = store.create_conversation("测试")
    store.append(conv, "user", "你好傻妞")
    store.append(conv, "assistant", "希瑞哥哥好")
    history = store.history(conv)
    assert [m["content"] for m in history] == ["你好傻妞", "希瑞哥哥好"]
    store.close()

    reopened = ConversationStore(db)
    assert len(reopened.history(conv)) == 2
    assert reopened.delete_conversation(conv) is True
    assert reopened.history(conv) == []
    reopened.close()


def test_history_truncation(tmp_path):
    store = ConversationStore(str(tmp_path / "t.db"))
    conv = store.create_conversation()
    for i in range(10):
        store.append(conv, "user", f"消息{i}" * 20)
    history = store.history(conv, max_chars=100)
    assert 0 < len(history) < 10
    assert history[-1]["content"].startswith("消息9")
    store.close()
