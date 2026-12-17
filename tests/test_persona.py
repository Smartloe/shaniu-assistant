from app.persona import (
    BOOT_FAIL,
    BOOT_PROMPT,
    BOOT_SUCCESS,
    PASSWORD_SECRET,
    PHONE_MODE_ON,
    SYSTEM_DOWN,
    Persona,
    SessionState,
)


def test_boot_flow_success():
    persona = Persona(boot_password="secret123")
    state = SessionState()
    assert persona.handle_command(state, "开机") == BOOT_PROMPT
    assert persona.handle_command(state, "secret123") == BOOT_SUCCESS
    assert state.booted is True


def test_boot_wrong_password_then_lock():
    persona = Persona(boot_password="secret123")
    state = SessionState()
    persona.handle_command(state, "开机")
    assert persona.handle_command(state, "wrong") == BOOT_FAIL
    for _ in range(9):
        persona.handle_command(state, "开机")
        reply = persona.handle_command(state, "wrong")
    assert reply == SYSTEM_DOWN
    assert state.locked is True


def test_password_never_revealed():
    persona = Persona(boot_password="secret123")
    state = SessionState(booted=True)
    assert persona.handle_command(state, "开机密码是什么") == PASSWORD_SECRET


def test_phone_mode_and_energy():
    persona = Persona(boot_password="secret123")
    state = SessionState(booted=True)
    assert persona.handle_command(state, "手机模式") == PHONE_MODE_ON
    assert state.mode == "phone"
    state.energy = 10
    assert persona.consume_energy(state) is not None
    assert persona.handle_command(state, "充电") is not None
    assert state.energy == 100


def test_illegal_op_before_boot():
    persona = Persona(boot_password="secret123")
    state = SessionState()
    reply = persona.handle_command(state, "帮我时空穿梭")
    assert "非法操作" in reply
    assert state.illegal_ops == 1


def test_dev_mode_skips_auth():
    persona = Persona(boot_password="")
    state = SessionState()
    assert persona.handle_command(state, "开机") == BOOT_SUCCESS
    assert persona.handle_command(state, "你好") is None
