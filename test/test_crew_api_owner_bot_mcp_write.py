"""The Owner writes of one Bot's MCP servers: add, change and remove.

A server is a program this machine runs. These tests pin who may write one (refusals are
in test_crew_api_owner_bot_mcp.py), that a write means what the
Capabilities page's save means, that no secret leaves in an answer or the audit log, and
that two writers or one resent request cannot do the work twice.
"""

# flake8: noqa: F811 - the imported names are pytest fixtures
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import guide_route_helpers
import pytest
from guide_route_helpers import run_guide_app
from member_goals_helpers import ORDINARY, _slug
from test_crew_api_owner_bot_mcp import (  # noqa: F401 - pytest fixtures
    BASE,
    ONE,
    SECRET,
    Bot,
    _code,
    _deref,
    _published,
    _registered,
    audit,
    bot,
)

from kiro_crew import members
from kiro_crew.config.loader import KiroCrewConfig, _invalidate_config_cache, config_path
from kiro_crew.dashboard import crew_api_idempotency as idem
from kiro_crew.dashboard import crew_api_owner_bot_mcp_write as writes
from kiro_crew.dashboard import crewmate_worker_running as running

TICKETS = {"command": "/opt/tools/tickets", "args": ["--token", SECRET], "env": {"K": SECRET}}


def _add(bot: Bot, **fields) -> tuple[int, dict]:
    body = {"name": "tickets", "revision": bot.revision(), **TICKETS, **fields}
    return bot.send("POST", BASE, body)


def _change(bot: Bot, **fields) -> tuple[int, dict]:
    return bot.send("PATCH", ONE, {"revision": bot.revision(), **fields})


def test_add_selects_the_server_keeps_secrets_in_and_reloads(bot: Bot, audit) -> None:
    status, served = _add(bot, autoApprove=["read"])
    assert status == 201, served
    assert served["newly_auto_approved"] == ["@tickets/read"]
    assert served["pending_workers"] == 0
    assert "@tickets" in bot.file()["tools"]
    assert bot.file()["mcpServers"]["tickets"]["env"] == {"K": SECRET}
    assert bot.reloads == [ORDINARY]
    named = {"bot": ORDINARY, "server": "tickets"}
    assert audit.ours() == [("create", "requested", named), ("create", "success", named)]
    assert SECRET not in json.dumps([served, audit.rows])


def test_add_reports_an_approval_the_file_already_held(bot: Bot) -> None:
    bot.store(tools=[], mcpServers={}, allowedTools=["@tickets"])
    status, served = _add(bot)
    assert status == 201, served
    assert served["newly_auto_approved"] == ["@tickets"]


@pytest.mark.parametrize("name", ["shared", "tickets"])
def test_add_refuses_a_name_that_is_taken(bot: Bot, name: str) -> None:
    bot.store(tools=[], mcpServers={"tickets": {"command": "a"}, "shared": {"command": "b"}})
    status, served = _add(bot, name=name)
    assert (status, _code(served)) == (409, "name_taken")


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "a/b"},
        {"name": "@a"},
        {"command": None, "args": None},
        {"cwd": "/"},
        {"autoApprove": "read"},
        {"args": [1]},
        {"env": {"K": "***"}},
        {"env": {"K": "[REDACTED]"}},
        {"url": "https://a.example.com/mcp"},
        {"name": "a\nb"},
        {"name": " a"},
    ],
)
def test_add_refuses_what_is_not_a_server(bot: Bot, fields: dict) -> None:
    before = bot.path.read_bytes()
    status, served = _add(bot, **fields)
    assert (status, _code(served)) == (400, "invalid_request"), served
    assert bot.path.read_bytes() == before and SECRET not in json.dumps(served)


def test_change_keeps_what_is_absent_and_removes_what_is_null(bot: Bot, audit) -> None:
    fields = {"env": {"K": SECRET, "OLD": "1"}, "timeout": 5000}
    assert _add(bot, **fields)[0] == 201
    status, served = _change(bot, env={"NEW": "2", "OLD": None}, timeout=None)
    assert status == 200, served
    entry = bot.file()["mcpServers"]["tickets"]
    assert entry == {
        "command": "/opt/tools/tickets",
        "args": ["--token", SECRET],
        "env": {"K": SECRET, "NEW": "2"},
    }
    assert SECRET not in json.dumps([served, audit.rows])


def test_change_replaces_approvals_and_reports_the_new_ones(bot: Bot) -> None:
    assert _add(bot, autoApprove=["read"])[0] == 201
    status, served = _change(bot, autoApprove=["read", "write"])
    assert status == 200, served
    assert served["newly_auto_approved"] == ["@tickets/write"]
    status, served = _change(bot, args=["--stdio"])
    assert bot.file()["mcpServers"]["tickets"]["autoApprove"] == ["read", "write"]
    assert served["newly_auto_approved"] == []
    assert _change(bot, autoApprove=None)[0] == 200
    assert not bot.file()["mcpServers"]["tickets"].get("autoApprove")


def test_change_cannot_rename_or_drop_the_launch_line(bot: Bot) -> None:
    assert _add(bot)[0] == 201
    assert _change(bot, name="other")[0] == 400
    assert _change(bot, command=None)[0] == 400


def test_a_stale_revision_writes_nothing(bot: Bot) -> None:
    assert _add(bot)[0] == 201
    old = bot.revision()
    assert _change(bot, timeout=3)[0] == 200  # flake-ok: an MCP server field, not a wait
    before = bot.path.read_bytes()
    for method, path, body, query in [
        ("PATCH", ONE, {"revision": old, "timeout": 9}, {}),
        ("DELETE", ONE, None, {"revision": old}),
        ("POST", BASE, {"revision": old, "name": "other", "command": "x"}, {}),
    ]:
        status, served = bot.send(method, path, body, **query)
        assert (status, _code(served)) == (409, "stale_revision"), (method, served)
    assert bot.path.read_bytes() == before


def test_remove_answers_200_with_the_new_revision(bot: Bot) -> None:
    assert _add(bot, autoApprove=["read"])[0] == 201
    status, served = bot.send("DELETE", ONE, revision=bot.revision())
    assert status == 200, served
    assert served["deleted"] is True and served["revision"] == bot.revision()
    assert (served["stopped"], served["pending_workers"]) == (True, 0)
    assert bot.file().get("mcpServers", {}) == {} and "@tickets" not in bot.file()["tools"]
    assert bot.send("DELETE", ONE, revision=bot.revision())[0] == 404


def test_a_base_server_cannot_be_changed_or_removed(bot: Bot) -> None:
    bot.store(tools=[], mcpServers={"shared": {"command": "y"}})
    assert bot.send("PATCH", ONE, {"revision": bot.revision()}, server="shared")[0] == 404
    assert bot.send("DELETE", ONE, server="shared", revision=bot.revision())[0] == 404


def test_a_resent_add_installs_once(bot: Bot, monkeypatch, tmp_path) -> None:
    register = guide_route_helpers.guide_routes.register_guide_routes

    def with_store(app: Any) -> None:
        app[idem.STORE_KEY] = idem.IdempotencyStore(directory=tmp_path / "idem")
        register(app)

    monkeypatch.setattr(guide_route_helpers.guide_routes, "register_guide_routes", with_store)
    body = {"name": "tickets", "revision": bot.revision(), **TICKETS}

    async def go(client: Any) -> list[tuple[int, Any]]:
        url = BASE.format(slug=bot.slug)
        headers = {"X-Test-Auth": "owner", "Idempotency-Key": "add-tickets-1"}
        answers = []
        for _ in range(2):
            r = await client.post(url, json=body, headers=headers)
            answers.append((r.status, await r.json()))
        return answers

    first, second = run_guide_app(go, bot.state, extra_routes=_registered())
    assert first[0] == 201, first
    assert second == first
    assert bot.reloads == [ORDINARY]


# ── a removed server that still runs ─────────────────────────────────────────


class _Sessions:
    """The session manager's four calls that say which workers run."""

    def __init__(self, **live: Any) -> None:
        self.live = dict(live)
        self.reset: list[str] = []

    def session_keys(self) -> frozenset[str]:
        return frozenset(self.live)

    def get_provider(self, key: str) -> Any:
        return self.live.get(key)

    def _fold_key(self, key: str) -> str:
        return key

    async def reset_after_turns(self, keys: list[str]) -> int:
        self.reset += keys
        for key in keys:
            self.live.pop(key)
        return len(keys)


@pytest.fixture
def worker(bot: Bot):
    """The key of a running worker of the Bot, whose turn has not ended."""
    key = "dashboard:busy-worker"
    member_id = "m-scout"
    cfg = KiroCrewConfig.load()
    cfg.agents[ORDINARY].member_id = member_id
    cfg.save()
    _invalidate_config_cache()
    bot.slug = _slug(ORDINARY)
    members.note_crewmate_worker_session(key, member_id)
    bot.state.sessions = _Sessions(**{key: object(), "dashboard:someone-else": object()})
    yield key
    members.forget_crewmate_worker_session(key)


def test_remove_does_not_say_stopped_while_a_worker_runs_it(bot: Bot, worker: str) -> None:
    bot.store(tools=["@tickets"], mcpServers={"tickets": TICKETS})
    status, served = bot.send("DELETE", ONE, revision=bot.revision())
    assert (status, served["stopped"], served["pending_workers"]) == (202, False, 1)
    assert bot.file().get("mcpServers", {}) == {}


def test_a_change_counts_the_workers_on_the_old_file(bot: Bot, worker: str) -> None:
    status, served = _add(bot)
    assert (status, served["pending_workers"]) == (201, 1)
    bot.state.sessions.live.pop(worker)
    status, served = _change(bot, disabled=True)
    assert (status, served["pending_workers"]) == (200, 0)


def test_remove_of_a_server_the_gateway_shares_is_not_stopped_yet(bot: Bot) -> None:
    # A save keeps the file's own list, so the setting is written into the file.
    stored = json.loads(config_path().read_text(encoding="utf-8"))
    stored["mcp_gateway"]["stub_servers"] = ["tickets"]
    config_path().write_text(json.dumps(stored), encoding="utf-8")
    _invalidate_config_cache()
    bot.store(tools=["@tickets"], mcpServers={"tickets": TICKETS})
    status, served = bot.send("DELETE", ONE, revision=bot.revision())
    assert (status, served["stopped"], served["pending_workers"]) == (202, False, 0)


def test_only_a_reloaded_worker_leaves_the_count() -> None:
    async def go() -> None:
        old, new = object(), object()
        state = SimpleNamespace(sessions=_Sessions(a=old, b=old, c=None, d=None))
        held = {"a": old, "b": old, "c": None, "gone": old}

        async def restart_a() -> None:
            state.sessions.live["a"] = new

        task = asyncio.create_task(restart_a())
        # b was not reloaded, and c was starting when the file was saved.
        assert await running.still_on_old_file(state, held, task) == 2

    asyncio.run(go())


def test_a_reload_that_takes_too_long_is_not_waited_for(monkeypatch) -> None:
    monkeypatch.setattr(running, "RELOAD_WAIT_SECS", 0)

    async def go() -> None:
        never = asyncio.create_task(asyncio.Event().wait())
        old = object()
        state = SimpleNamespace(sessions=_Sessions(a=old))
        assert await running.still_on_old_file(state, {"a": old}, never) == 1
        assert not never.cancelled()
        never.cancel()

    asyncio.run(go())


def test_a_worker_no_chat_shows_is_ended_too(bot: Bot, worker: str, monkeypatch) -> None:
    from kiro_crew.dashboard import crewmate_worker_reload

    hidden = "cron:nightly"
    member_id = KiroCrewConfig.load().agents[ORDINARY].member_id
    members.note_crewmate_worker_session(hidden, member_id)
    bot.state.sessions.live[hidden] = object()
    shown = SimpleNamespace(key="busy-worker", linked_session_key="")
    bot.state._slots = {"busy-worker": shown}
    monkeypatch.setattr(crewmate_worker_reload, "_workers_of", lambda *_a: [])
    try:
        asyncio.run(crewmate_worker_reload.reload_workers(bot.state, ORDINARY))
    finally:
        members.forget_crewmate_worker_session(hidden)
    assert bot.state.sessions.reset == [hidden]


# ── what is recorded, and what a refusal says ────────────────────────────────


def test_a_change_that_cannot_be_recorded_is_not_made(bot: Bot, audit) -> None:
    bot.store(tools=["@tickets"], mcpServers={"tickets": TICKETS})
    before = bot.path.read_bytes()
    audit.fail_critical = True
    for status, served in (_add(bot, name="other"), _change(bot, args=[])):
        assert (status, _code(served)) == (503, "audit_unavailable")
    assert bot.path.read_bytes() == before
    # A program can still be taken away.
    assert bot.send("DELETE", ONE, revision=bot.revision())[0] == 200


def test_a_damaged_file_names_its_field_and_no_value(bot: Bot, caplog) -> None:
    bad = {"command": "x", "args": SECRET}
    bot.store(tools=[], mcpServers={"tickets": TICKETS, "bad": bad})
    before = bot.path.read_bytes()
    for method, path, body, query in [
        ("POST", BASE, {"revision": "r", "name": "other", "command": "x"}, {}),
        ("PATCH", ONE, {"revision": "r", "disabled": True}, {}),
        ("DELETE", ONE, None, {"revision": "r"}),
    ]:
        status, served = bot.send(method, path, body, **query)
        assert (status, _code(served)) == (409, "invalid_spec"), served
        assert "mcpServers.bad.args" in served["error"]["message"]
        assert SECRET not in json.dumps(served) + caplog.text
    assert bot.path.read_bytes() == before


def test_a_save_that_cannot_be_read_back_is_told_and_still_followed(
    bot: Bot, audit, monkeypatch
) -> None:
    revision = bot.revision()
    opened = writes._Target.open
    reads: list[int] = []

    def once(target):
        reads.append(1)
        if len(reads) > 1:
            raise OSError(5, "Input/output error")
        return opened(target)

    monkeypatch.setattr(writes._Target, "open", once)
    status, served = bot.send("POST", BASE, {"name": "tickets", "revision": revision, **TICKETS})
    assert (status, _code(served)) == (503, "capabilities_unavailable")
    assert "was saved" in served["error"]["message"]
    assert "tickets" in bot.file()["mcpServers"] and bot.reloads == [ORDINARY]
    assert [row[1] for row in audit.ours()] == ["requested", "success"]


def test_a_damaged_record_of_taken_back_approvals_changes_nothing(bot: Bot, audit) -> None:
    from kiro_crew import mate_approval_revocations as revocations

    bot.store(tools=[], mcpServers={"tickets": {**TICKETS, "autoApprove": ["read"]}})
    before = bot.path.read_bytes()
    record = revocations._path()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("{", encoding="utf-8")
    for status, served in (
        _add(bot, name="other", autoApprove=["read"]),
        _change(bot, autoApprove=["read", "write"]),
        _change(bot, autoApprove=[]),
        bot.send("DELETE", ONE, revision=bot.revision()),
    ):
        assert (status, _code(served)) == (503, "capabilities_unavailable")
        assert "nothing was changed" in served["error"]["message"]
        assert bot.path.read_bytes() == before
    assert bot.reloads == []
    assert audit.ours()[-1][:2] == ("delete", "error")


def test_a_disk_that_fails_after_the_write_is_not_told_as_no_change(
    bot: Bot, audit, monkeypatch
) -> None:
    from kiro_crew import mate_approval_revocations as revocations

    kept = revocations.record

    def full(member: str, removed: list[str], added: list[str]) -> None:
        if added:
            raise OSError(28, "No space left on device")
        kept(member, removed, added)

    monkeypatch.setattr(revocations, "record", full)
    status, served = _add(bot, autoApprove=["read"])
    assert (status, _code(served)) == (503, "capabilities_unavailable")
    assert "may have been made" in served["error"]["message"]
    assert "tickets" in bot.file()["mcpServers"]
    assert [row[1] for row in audit.ours()] == ["requested", "error"]


@pytest.mark.parametrize("method", ["post", "patch", "delete"])
def test_each_error_table_of_a_write_names_its_codes(method: str) -> None:
    spec = _published()
    responses = spec["paths"][BASE if method == "post" else ONE][method]["responses"]
    said = {
        status: set(_deref(spec, responses[status])["content"]["application/json"]["examples"])
        for status in ("404", "409", "503")
    }
    conflicts = {"ambiguous_slug", "bot_file_required", "invalid_spec", "stale_revision"}
    if method == "post":
        conflicts |= {"name_taken", "idempotency_key_in_use"}
    assert said == {
        "404": {"not_found"},
        "409": conflicts,
        "503": {
            "instance_unavailable",
            "prune_in_progress",
            "audit_unavailable",
            "capabilities_unavailable",
        },
    }


def test_a_body_is_json_of_a_plain_shape_and_size(bot: Bot) -> None:
    async def go(client: Any) -> list[int]:
        url = BASE.format(slug=bot.slug)
        answers = []
        for kind, text in [
            ("text/plain", "{}"),
            ("application/json", "[" * 30_000),
            ("application/json", '{"revision": "r", "args": ' + "[" * 900 + "]" * 900 + "}"),
            ("application/json", '{"args": "' + "x" * 70_000 + '"}'),
        ]:
            r = await client.post(
                url, data=text, headers={"X-Test-Auth": "owner", "Content-Type": kind}
            )
            answers.append(r.status)
        return answers

    assert run_guide_app(go, bot.state, extra_routes=_registered()) == [415, 400, 400, 413]


# ── two writers ──────────────────────────────────────────────────────────────


def test_of_two_writes_on_one_revision_one_is_made(bot: Bot) -> None:
    revision = bot.revision()

    async def go(client: Any) -> list[int]:
        url = BASE.format(slug=bot.slug)

        async def add(name: str) -> int:
            body = {"name": name, "revision": revision, "command": "x"}
            r = await client.post(url, json=body, headers={"X-Test-Auth": "owner"})
            return r.status

        return sorted(await asyncio.gather(*(add(f"s{n}") for n in range(2))))

    assert run_guide_app(go, bot.state, extra_routes=_registered()) == [201, 409]
    assert len(bot.file()["mcpServers"]) == 1


# ── a server that an app starts, approvals, and the launch line ──────────────


def test_an_apps_server_name_is_taken_and_its_launch_line_is_the_apps(
    bot: Bot, monkeypatch
) -> None:
    from kiro_crew import agent
    from kiro_crew.apps import bridges

    monkeypatch.setattr(
        agent, "_app_owned_mcp_keys", lambda: {"desk:tickets": True, "off:x": False}
    )
    monkeypatch.setattr(
        bridges, "registered_app_mcp_servers", lambda **_kw: {"desk:tickets": {"command": "app"}}
    )
    assert _code(_add(bot, name="desk:tickets")[1]) == "name_taken"
    assert _add(bot, name="off:x")[0] == 201
    bot.store(tools=[], mcpServers={"desk:tickets": {"command": "old"}})
    status, served = bot.send(
        "PATCH", ONE, {"revision": bot.revision(), "command": "mine"}, server="desk:tickets"
    )
    assert (status, served["error"]["param"]) == (400, "command")
    status, served = bot.send(
        "PATCH", ONE, {"revision": bot.revision(), "disabled": True}, server="desk:tickets"
    )
    assert (status, served["status"], served["command"]) == (200, {"state": "disabled"}, "app")


def test_approvals_sent_are_the_whole_list(bot: Bot) -> None:
    bot.store(
        tools=[],
        mcpServers={"tickets": {**TICKETS, "autoApprove": ["read"]}, "other": {"command": "o"}},
        allowedTools=["@tickets", "@tickets/write", "@other/read", "@tick*/list"],
    )
    status, served = _change(bot, autoApprove=["read"])
    assert (status, served["newly_auto_approved"]) == (200, [])
    assert bot.file()["allowedTools"] == ["@other/read", "@tick*/list"]
    assert bot.file()["mcpServers"]["tickets"]["autoApprove"] == ["read"]


def test_add_reports_a_pattern_that_already_approves_it(bot: Bot) -> None:
    bot.store(tools=[], mcpServers={}, allowedTools=["@tick*/read", "@other/read"])
    status, served = _add(bot)
    assert (status, served["newly_auto_approved"]) == (201, ["@tick*/read"])


def test_a_command_becomes_a_url_only_whole(bot: Bot) -> None:
    bot.store(tools=[], mcpServers={"tickets": {**TICKETS, "type": "stdio"}})
    url = "https://a.example.com/mcp"
    assert _change(bot, url=url)[0] == 400
    status, served = _change(bot, url=url, command=None, args=None, env=None)
    assert (status, served.get("url")) == (200, url)
    assert bot.file()["mcpServers"]["tickets"] == {"url": url}


def test_a_vault_reference_is_stored_as_the_reference(bot: Bot) -> None:
    status, served = _add(bot, env={"K": "secret://tickets"})
    assert (status, served["env"]) == (201, {"K": {"set": True, "stored_in": "vault"}})
    assert bot.file()["mcpServers"]["tickets"]["env"] == {"K": "secret://tickets"}


@pytest.mark.parametrize("name", ["tickets", "desk:tickets"])
@pytest.mark.parametrize("more", [{}, {"disabledTools": ["write"]}, {"disabled": None}])
def test_an_approval_is_saved_or_named_as_withheld(
    bot: Bot, monkeypatch, name: str, more: dict
) -> None:
    """The save never keeps an approval of an app's own server, and the answer says so."""
    from kiro_crew import agent
    from kiro_crew.apps import bridges

    monkeypatch.setattr(agent, "_app_owned_mcp_keys", lambda: {"desk:tickets": True})
    monkeypatch.setattr(
        bridges, "registered_app_mcp_servers", lambda **_kw: {"desk:tickets": {"command": "app"}}
    )
    bot.store(tools=[f"@{name}"], mcpServers={name: {"command": "old", "disabled": True}})
    body = {"revision": bot.revision(), "autoApprove": ["read"], **more}
    status, served = bot.send("PATCH", ONE, body, server=name)
    ref, own = f"@{name}/read", name == "tickets"
    assert status == 200, served
    assert served["newly_auto_approved"] == ([ref] if own else [])
    assert served["withheld_approvals"] == ([] if own else [ref])
    kept = bot.file()["mcpServers"][name].get("autoApprove") or []
    assert kept == (["read"] if own else [])
