import asyncio
import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import chatbot.main as main
from chatbot.relational_database import OBSERVABILITY_SQL

UPDATE = json.dumps({"event": "message-update", "data": {"message": "hi"}})
COMPLETE = json.dumps({"event": "message-complete", "data": {"status": "done"}})


@pytest.fixture
def database(monkeypatch):
    database = MagicMock()
    monkeypatch.setattr(main.RelationalDatabase, "get_instance", lambda: database)
    return database


def run(stream_events, clock, raise_at=None, close_after=None):
    """Runs record_turn_metrics over events, each one taking `clock` seconds to arrive."""
    now = [100.0]
    main.time.perf_counter = lambda: now[0]
    closed = []

    async def stream():
        try:
            for index, event in enumerate(stream_events):
                if index == raise_at:
                    raise RuntimeError("the flow failed")
                now[0] += clock
                yield event
        finally:
            closed.append(True)

    async def consume():
        wrapper = main.record_turn_metrics(stream(), started=100.0, llm_outcome="answered")
        try:
            async for index, _ in _enumerate(wrapper):
                if close_after is not None and index + 1 >= close_after:
                    await wrapper.aclose()
                    return
        except RuntimeError:
            pass

    asyncio.run(consume())
    return closed


async def _enumerate(stream):
    index = 0
    async for item in stream:
        yield index, item
        index += 1


@pytest.fixture(autouse=True)
def real_clock():
    import time
    original = time.perf_counter
    yield
    main.time.perf_counter = original


def test_a_completed_turn_records_how_it_was_handled_and_how_long_it_took(database):
    run([UPDATE, UPDATE, COMPLETE], clock=1.5)
    database.record_turn.assert_called_once_with("answered", 1500, 4500, True)


def test_a_turn_without_reply_messages_has_no_first_reply_time(database):
    run([COMPLETE], clock=2.0)
    database.record_turn.assert_called_once_with("answered", None, 2000, True)


def test_a_turn_cut_off_by_the_client_is_recorded_without_a_full_reply_time(database):
    closed = run([UPDATE, UPDATE, COMPLETE], clock=1.0, close_after=1)
    database.record_turn.assert_called_once_with("answered", 1000, None, False)
    assert closed, "the reply stream is closed too, so the turn lock is released"


def test_a_failing_flow_is_recorded_as_not_completed(database):
    run([UPDATE, UPDATE], clock=1.0, raise_at=1)
    database.record_turn.assert_called_once_with("answered", 1000, None, False)


def test_a_database_error_never_breaks_the_reply(database, capsys):
    database.record_turn.side_effect = RuntimeError("database went away")
    run([UPDATE, COMPLETE], clock=1.0)
    assert "Couldn't record" in capsys.readouterr().out


def test_events_are_passed_on_unchanged(database):
    received = []

    async def consume():
        async def stream():
            for event in (UPDATE, "not json", COMPLETE):
                yield event
        async for event in main.record_turn_metrics(stream(), 0.0, "answered"):
            received.append(event)

    asyncio.run(consume())
    assert received == [UPDATE, "not json", COMPLETE]


# --- what Grafana is allowed to see ---

def test_the_views_never_touch_users_or_conversations():
    tables = set(re.findall(r"public\.(\w+)", OBSERVABILITY_SQL))
    assert tables == {"login_event", "turn_metric"}
    assert "password" not in OBSERVABILITY_SQL.lower()
    assert "Asia/Kolkata" in OBSERVABILITY_SQL


def test_grafana_only_gets_read_access_to_the_observability_schema():
    setup = Path("deploy/grafana/setup.sql").read_text()
    assert "GRANT USAGE ON SCHEMA observability" in setup
    assert "GRANT SELECT ON ALL TABLES IN SCHEMA observability" in setup
    assert "default_transaction_read_only = on" in setup
    assert "GRANT" not in setup.replace("GRANT USAGE ON SCHEMA observability", "") \
        .replace("GRANT SELECT ON ALL TABLES IN SCHEMA observability", "") \
        .replace("GRANT SELECT ON TABLES TO grafana_ro", "")


def test_the_dashboard_is_in_ist_and_has_the_three_measures():
    dashboard = json.loads(Path("deploy/grafana/dashboards/chatbot.json").read_text())
    assert dashboard["timezone"] == "Asia/Kolkata"
    titles = " | ".join(panel["title"] for panel in dashboard["panels"])
    for expected in ("Daily unique customers (IST)", "LLM fallback rate", "p95 reply time"):
        assert expected in titles
    assert all(panel["datasource"]["uid"] == "chatbot-postgres" for panel in dashboard["panels"])
    # No two panels on the same spot
    cells = [(x, y) for panel in dashboard["panels"]
             for x in range(panel["gridPos"]["x"], panel["gridPos"]["x"] + panel["gridPos"]["w"])
             for y in range(panel["gridPos"]["y"], panel["gridPos"]["y"] + panel["gridPos"]["h"])]
    assert len(cells) == len(set(cells))


def test_grafana_is_only_reachable_through_the_https_load_balancer():
    compose = Path("compose.yaml").read_text()
    grafana = compose.split("  grafana:")[1].split("\n  nginx:")[0]
    assert "ports:" not in grafana
    assert "CHATBOT_GRAFANA_ADMIN_PASSWORD:?" in grafana
    assert "location /grafana/" in Path("deploy/nginx/nginx.conf").read_text()
