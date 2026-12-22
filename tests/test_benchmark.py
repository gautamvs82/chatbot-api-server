import argparse
import json
import threading
import time

import pytest
import requests

from chatbot.benchmark import (FALLBACK_REPLY, LLM_SCRIPTS, NO_LLM_SCRIPTS, TurnResult, percentile, run_user,
                               send_message, start_offsets, summarize)


class FakeResponse:
    def __init__(self, status_code=200, lines=(), text="", llm_outcome="answered"):
        self.status_code, self.lines, self.text = status_code, lines, text
        self.headers = {"X-Chatbot-LLM": llm_outcome} if llm_outcome else {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_lines(self, decode_unicode=False):
        return iter(self.lines)


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error

    def post(self, *args, **kwargs):
        if self.error:
            raise self.error
        return self.response


def sse(event, **data):
    return "data: " + json.dumps({"event": event, "data": data})


def send(session):
    result = TurnResult(user=0, conversation=0, message=0)
    send_message(session, "http://server", "user", "conv", "Hi", 10, result)
    return result


def test_percentile_is_the_nearest_rank():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert percentile([3.0], 99) == 3.0
    assert percentile([], 50) is None


def test_a_streamed_reply_records_its_messages_and_times():
    result = send(FakeSession(FakeResponse(lines=[
        "", sse("message-update", message="I'm checking with the backend ..."), ": ping",
        sse("message-update", message="Your address has been updated."), sse("message-complete", status="done")])))
    assert result.ok and not result.fallback
    assert result.replies == ["I'm checking with the backend ...", "Your address has been updated."]
    assert 0 <= result.first_reply_seconds <= result.full_reply_seconds


COMPLETE_REPLY = [sse("message-update", message="Could you please share the promo code ?"),
                  sse("message-complete", status="done")]


@pytest.mark.parametrize("llm_outcome, fallback", [
    ("answered", False), ("not-needed", False), ("keyword-fallback", True), ("failed", True)])
def test_the_header_says_whether_the_llm_answered(llm_outcome, fallback):
    result = send(FakeSession(FakeResponse(lines=COMPLETE_REPLY, llm_outcome=llm_outcome)))
    assert result.ok
    assert result.llm_outcome == llm_outcome
    assert result.fallback == fallback


def test_without_the_header_the_sorry_reply_still_counts_as_failed():
    result = send(FakeSession(FakeResponse(lines=[sse("message-update", message=FALLBACK_REPLY),
                                                  sse("message-complete", status="done")], llm_outcome=None)))
    assert result.ok and result.fallback
    assert result.llm_outcome == "failed"


def test_without_the_header_other_replies_are_unknown():
    result = send(FakeSession(FakeResponse(lines=COMPLETE_REPLY, llm_outcome=None)))
    assert result.llm_outcome == "unknown" and not result.fallback


@pytest.mark.parametrize("session, error", [
    (FakeSession(FakeResponse(status_code=409, text="Conflict")), "HTTP 409: Conflict"),
    (FakeSession(FakeResponse(lines=[sse("message-update", message="Hi")])), "without message-complete"),
    (FakeSession(error=requests.ConnectionError("refused")), "ConnectionError"),
])
def test_failed_messages_are_errors(session, error):
    result = send(session)
    assert not result.ok
    assert error in result.error


def test_the_summary_counts_each_outcome_and_keeps_fallbacks_out_of_the_llm_latency():
    results = [
        TurnResult(0, 0, 0, status_code=200, first_reply_seconds=1.0, full_reply_seconds=10.0, llm_outcome="answered"),
        TurnResult(1, 0, 0, status_code=200, first_reply_seconds=2.0, full_reply_seconds=20.0, llm_outcome="answered"),
        TurnResult(2, 0, 0, status_code=200, first_reply_seconds=60.0, full_reply_seconds=60.5,
                   llm_outcome="keyword-fallback"),
        TurnResult(3, 0, 0, status_code=200, first_reply_seconds=61.0, full_reply_seconds=61.0, llm_outcome="failed",
                   replies=[FALLBACK_REPLY]),
        TurnResult(4, 0, 0, status_code=409, error="HTTP 409: Conflict"),
    ]
    summary = summarize(5, results, wall_seconds=60.0)
    assert (summary["messages"], summary["answered"], summary["keyword_fallbacks"], summary["failed"],
            summary["errors"]) == (5, 2, 1, 1, 1)
    assert summary["fallbacks"] == 2 and summary["conflicts_409"] == 1
    assert summary["full_reply"]["p50"] == 10.0 and summary["full_reply"]["max"] == 20.0
    # What the customers waited includes the fallbacks, but not the message that got no reply
    assert summary["full_reply_all"]["max"] == 61.0
    assert summary["answered_per_minute"] == 2.0


def test_start_times_are_spread_evenly_over_the_ramp_up():
    assert start_offsets(4, 40) == [0.0, 10.0, 20.0, 30.0]
    assert start_offsets(3, 0) == [0.0, 0.0, 0.0]


class RecordingServer:
    """Answers every call at once, and records when each message was sent."""

    def __init__(self):
        self.sent, self.messages, self.conversations = [], [], 0
        self.headers = {}

    def post(self, url, json=None, **kwargs):
        if url.endswith("/api/create-conversation"):
            self.conversations += 1
            return FakeJson({"conversation_id": f"conv-{self.conversations}"})
        if url.endswith("/api/update-conversation"):
            self.sent.append(time.monotonic())
            self.messages.append(json["message"])
            return FakeResponse(lines=COMPLETE_REPLY)
        return FakeJson({})

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class FakeJson:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_a_user_waits_the_think_time_before_every_message_after_the_first(monkeypatch):
    server, sleeps = RecordingServer(), []
    monkeypatch.setattr("chatbot.benchmark.requests.Session", lambda: server)
    monkeypatch.setattr("chatbot.benchmark.time.sleep", sleeps.append)
    args = argparse.Namespace(url="http://server", auth_secret="benchmark-test-secret-benchmark-test", conversations_per_user=2, think_time=30.0, timeout=10,
                              scenario="llm")
    results = run_user(0, args, "run", threading.Barrier(1), start_offset=5.0)
    assert len(results) == 4 and all(result.ok for result in results)
    # The start offset, then the think time before each of the 3 later messages, including the next conversation's
    assert sleeps == [5.0, 30.0, 30.0, 30.0]


@pytest.mark.parametrize("scenario, scripts", [("llm", LLM_SCRIPTS), ("no-llm", NO_LLM_SCRIPTS)])
def test_the_scenario_picks_the_messages(monkeypatch, scenario, scripts):
    server = RecordingServer()
    monkeypatch.setattr("chatbot.benchmark.requests.Session", lambda: server)
    monkeypatch.setattr("chatbot.benchmark.time.sleep", lambda _: None)
    args = argparse.Namespace(url="http://server", auth_secret="benchmark-test-secret-benchmark-test", conversations_per_user=1, think_time=0.0, timeout=10,
                              scenario=scenario)
    run_user(0, args, "run", threading.Barrier(1))
    # The first message of each script has no order id or address to fill in
    assert server.messages[0] == scripts[0][0]
    assert len(server.messages) == len(scripts[0])


def test_each_customer_sends_a_token_made_for_their_username(monkeypatch):
    import jwt
    server = RecordingServer()
    monkeypatch.setattr("chatbot.benchmark.requests.Session", lambda: server)
    args = argparse.Namespace(url="http://server", auth_secret="benchmark-test-secret-benchmark-test",
                              conversations_per_user=1, think_time=0.0, timeout=10, scenario="no-llm")
    run_user(3, args, "run", threading.Barrier(1))
    token = server.headers["Authorization"].removeprefix("Bearer ")
    claims = jwt.decode(token, "benchmark-test-secret-benchmark-test", algorithms=["HS256"], issuer="chatbot-api")
    assert claims["sub"] == "benchmark.run.3"
