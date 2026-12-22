"""Measures how long customers wait for replies when many of them chat at the same time.

Each virtual user starts a conversation, sends a scripted customer's messages one at a time, waiting for the whole
reply to each before sending the next, as a person would, and then closes the conversation. By default all users
start together, so with --concurrency 10 there are up to 10 messages being answered at once. Real customers arrive
spread out and pause to type: --ramp-up spreads the users' start times over that many seconds, and --think-time
makes each user wait that long before each of their messages after the first, also before a new conversation.
For a steady load, give each user several conversations, for example:

    uv run python -m chatbot.benchmark --concurrency 2 4 6 10 --think-time 30 --ramp-up 40 --conversations-per-user 3

Start the server first, without --reload, then from the project root:

    uv run python -m chatbot.benchmark --concurrency 10 20

For each concurrency it prints how long a customer waited, from sending a message:
  - first reply: until the first reply message arrived, such as "I'm checking with the backend ..."
  - full reply: until the server said the reply was complete
once for every reply, and once for only the messages the LLM answered. It also counts how each message was handled,
from the server's X-Chatbot-LLM header: when the LLM fails or takes longer than LLM_TIMEOUT_SECONDS, the server
replies from the message's keywords instead ("keyword fallback"), which looks like any other reply but is less
accurate, or with "Sorry, I couldn't process that" when that doesn't work either ("failed").

--scenario no-llm sends only messages the server answers without the LLM ("Ok, thanks", "Bye"), which measures
what the API servers and the database can take, without the LLM's limit hiding it.

The conversations are saved in the database under users named benchmark.<run id>.<user number>.
"""
import argparse
import json
import math
import os
import random
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import requests

from .auth import create_access_token

FALLBACK_REPLY = "Sorry, I couldn't process that just now. Please try again."
# Values of the server's X-Chatbot-LLM header, see ChatBotConversation.llm_outcome
ANSWERED, KEYWORD_FALLBACK, FAILED = "answered", "keyword-fallback", "failed"

# Customers' messages, one list per conversation. Each message needs the LLM: closing messages such as "Thanks" are
# answered without it, so they would make the latency look better than it is. {order_id} and {pin} differ per
# conversation, so the prompts aren't all the same.
LLM_SCRIPTS = [
    ["I want to change the delivery address of my order",
     "The order is {order_id} and the new address is {house} Park Street, Pune {pin}"],
    ["My order {order_id} is delayed, where is it ?",
     "It was supposed to arrive yesterday"],
    ["My promo code SAVE10 is not working",
     "I tried it again on the checkout page and it still fails"],
    ["I haven't received the cashback for my order",
     "The order id is {order_id}"],
]
# Messages answered without the LLM, for measuring the API servers and the database on their own
NO_LLM_SCRIPTS = [
    ["Ok, thanks", "Thank you, bye"],
]
SCENARIOS = {"llm": LLM_SCRIPTS, "no-llm": NO_LLM_SCRIPTS}


@dataclass
class TurnResult:
    user: int
    conversation: int
    message: int
    status_code: Optional[int] = None
    first_reply_seconds: Optional[float] = None
    full_reply_seconds: Optional[float] = None
    replies: list = field(default_factory=list)
    # From the X-Chatbot-LLM header: answered, keyword-fallback, failed or not-needed
    llm_outcome: Optional[str] = None
    error: Optional[str] = None

    @property
    def fallback(self):
        return self.llm_outcome in (KEYWORD_FALLBACK, FAILED) or FALLBACK_REPLY in self.replies

    @property
    def ok(self):
        return self.error is None and self.full_reply_seconds is not None


def percentile(values, percent):
    """The nearest-rank percentile: the smallest value that percent of the values are at or below."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[rank - 1]


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def send_message(session, url, username, conversation_id, message, timeout, result):
    payload = {"username": username, "conversation_id": conversation_id, "message_id": uuid.uuid4().hex,
               "message": message, "sent_at": now_iso()}
    started = time.perf_counter()
    try:
        with session.post(f"{url}/api/update-conversation", json=payload, stream=True, timeout=timeout) as response:
            result.status_code = response.status_code
            if response.status_code != 200:
                result.error = f"HTTP {response.status_code}: {response.text[:200]}"
                return
            result.llm_outcome = response.headers.get("X-Chatbot-LLM")
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                event = json.loads(line[len("data:"):].strip())
                if event["event"] == "message-update":
                    if result.first_reply_seconds is None:
                        result.first_reply_seconds = time.perf_counter() - started
                    result.replies.append(event["data"]["message"])
                elif event["event"] == "message-complete":
                    result.full_reply_seconds = time.perf_counter() - started
                    break
        if result.full_reply_seconds is None:
            result.error = "The stream ended without message-complete"
        elif result.llm_outcome is None:
            # A server from before the header: only a failed message can be told apart, by its reply
            result.llm_outcome = FAILED if FALLBACK_REPLY in result.replies else "unknown"
    except requests.RequestException as error:
        result.error = f"{type(error).__name__}: {error}"


def start_offsets(concurrency, ramp_up):
    """When each user starts, in seconds after the first: spread evenly over the ramp-up."""
    return [user * ramp_up / concurrency for user in range(concurrency)]


def run_user(user, args, run_id, start_barrier, start_offset=0.0):
    """One customer: their conversations, one message at a time. Returns a TurnResult per message."""
    results = []
    username = f"benchmark.{run_id}.{user}"
    rng = random.Random(f"{run_id}-{user}")
    sent_any = False
    with requests.Session() as session:
        # The API needs a token for the user. The benchmark makes its own from the signing secret, so its users
        # needn't exist in the users table.
        token, _ = create_access_token(username, args.auth_secret, minutes=max(60, int(args.timeout // 60) + 60))
        session.headers["Authorization"] = f"Bearer {token}"
        start_barrier.wait()
        time.sleep(start_offset)
        for conversation in range(args.conversations_per_user):
            try:
                response = session.post(f"{args.url}/api/create-conversation",
                                        json={"username": username, "channel": "benchmark"}, timeout=args.timeout)
            except requests.RequestException as error:
                results.append(TurnResult(user, conversation, 0, error=f"create-conversation {type(error).__name__}"))
                continue
            if response.status_code != 200:
                results.append(TurnResult(user, conversation, 0, status_code=response.status_code,
                                          error=f"create-conversation HTTP {response.status_code}"))
                continue
            conversation_id = response.json()["conversation_id"]
            scripts = SCENARIOS[args.scenario]
            script = scripts[(user + conversation) % len(scripts)]
            values = {"order_id": "ORD-%07d" % rng.randrange(1000000, 9999999), "house": rng.randrange(1, 200),
                      "pin": rng.randrange(400001, 411999)}
            for index, template in enumerate(script):
                if sent_any and args.think_time:
                    time.sleep(args.think_time)
                result = TurnResult(user, conversation, index)
                send_message(session, args.url, username, conversation_id, template.format(**values), args.timeout,
                             result)
                results.append(result)
                sent_any = True
            try:
                session.post(f"{args.url}/api/close-conversation", timeout=args.timeout, json={
                    "username": username, "conversation_id": conversation_id,
                    "closed_by": "benchmark", "close_reason": "Benchmark finished"})
            except requests.RequestException:
                pass
    return results


def run_level(concurrency, args):
    run_id = f"{datetime.now().strftime('%Y%m%d%H%M%S')}-c{concurrency}"
    start_barrier = threading.Barrier(concurrency)
    offsets = start_offsets(concurrency, args.ramp_up)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(run_user, user, args, run_id, start_barrier, offsets[user])
                   for user in range(concurrency)]
        results = [result for future in futures for result in future.result()]
    return summarize(concurrency, results, time.perf_counter() - started)


def _seconds(values):
    return {"p50": percentile(values, 50), "p90": percentile(values, 90), "p95": percentile(values, 95),
            "p99": percentile(values, 99), "max": max(values) if values else None,
            "mean": statistics.fmean(values) if values else None}


def summarize(concurrency, results, wall_seconds):
    completed = [result for result in results if result.ok]
    answered = [result for result in completed if not result.fallback]
    errors = [result for result in results if not result.ok]
    return {
        "concurrency": concurrency,
        "messages": len(results),
        # Replied to without the LLM falling back, which includes direct replies that don't need it
        "answered": len(answered),
        "fallbacks": len(completed) - len(answered),
        "keyword_fallbacks": sum(1 for result in completed if result.llm_outcome == KEYWORD_FALLBACK),
        "failed": sum(1 for result in completed if result.fallback and result.llm_outcome != KEYWORD_FALLBACK),
        "errors": len(errors),
        "conflicts_409": sum(1 for result in errors if result.status_code == 409),
        "error_examples": sorted({result.error for result in errors})[:5],
        "wall_seconds": wall_seconds,
        "answered_per_minute": len(answered) / wall_seconds * 60 if wall_seconds else 0.0,
        # Every message that got a reply, the fallbacks included: what the customers actually waited
        "first_reply_all": _seconds([result.first_reply_seconds for result in completed]),
        "full_reply_all": _seconds([result.full_reply_seconds for result in completed]),
        # Only the messages the LLM answered
        "first_reply": _seconds([result.first_reply_seconds for result in answered]),
        "full_reply": _seconds([result.full_reply_seconds for result in answered]),
    }


def _format(value):
    return "-" if value is None else f"{value:.1f}s"


def _print_latency(title, summaries, first_key, full_key):
    print(title)
    header = f"{'users':>5}  {'reply':<11} {'p50':>7} {'p90':>7} {'p95':>7} {'p99':>7} {'max':>7}"
    print(header)
    print("-" * len(header))
    for summary in summaries:
        for label, key in (("first reply", first_key), ("full reply", full_key)):
            stats = summary[key]
            users = summary["concurrency"] if key == first_key else ""
            print(f"{users:>5}  {label:<11} " + " ".join(f"{_format(stats[p]):>7}"
                                                        for p in ("p50", "p90", "p95", "p99", "max")))
    print()


def print_report(summaries):
    print()
    _print_latency("What customers waited, from sending a message, for every reply:",
                   summaries, "first_reply_all", "full_reply_all")
    _print_latency("Only the answered messages (keyword fallbacks and failures left out):",
                   summaries, "first_reply", "full_reply")
    header = f"{'users':>5} {'messages':>9} {'answered':>9} {'keywords':>9} {'failed':>7} {'errors':>7} " \
             f"{'answered/min':>13} {'took':>7}"
    print(header)
    print("-" * len(header))
    for summary in summaries:
        print(f"{summary['concurrency']:>5} {summary['messages']:>9} {summary['answered']:>9} "
              f"{summary['keyword_fallbacks']:>9} {summary['failed']:>7} {summary['errors']:>7} "
              f"{summary['answered_per_minute']:>13.1f} {summary['wall_seconds']:>6.0f}s")
    print("  answered: by the LLM, or without it for messages that don't need it. keywords: the LLM failed or timed"
          " out and the reply came from the message's keywords. failed: the customer was asked to try again."
          " errors: no reply (HTTP error, 409 or no response).")
    for summary in summaries:
        for example in summary["error_examples"]:
            print(f"  {summary['concurrency']} users, error: {example}")
    print()
    for summary in summaries:
        waited, messages, answered = summary["full_reply_all"], summary["messages"], summary["answered"]
        customers = "1 customer" if summary["concurrency"] == 1 else f"{summary['concurrency']} customers"
        line = f"With {customers} at once: "
        if waited["p50"] is None:
            print(line + f"none of the {messages} messages got a reply.")
            continue
        line += (f"a customer waits about {_format(waited['p50'])} for a reply, and 1 in 20 waits more than "
                 f"{_format(waited['p95'])}. {answered} of {messages} messages were answered without a fallback")
        if answered:
            line += f", in about {_format(summary['full_reply']['p50'])}"
        print(line + ".")


def warm_up(args):
    """One conversation before measuring, so the first measured turns don't include loading the model."""
    print("Warming up with one conversation ...")
    results = run_user(0, argparse.Namespace(**{**vars(args), "conversations_per_user": 1, "think_time": 0}),
                       f"{datetime.now().strftime('%Y%m%d%H%M%S')}-warmup", threading.Barrier(1))
    for result in results:
        if not result.ok:
            raise SystemExit(f"Warm-up failed, is the server running at {args.url} ? {result.error}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:5090", help="the server (default: %(default)s)")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[10, 20],
                        help="customers chatting at the same time, one run each (default: %(default)s)")
    parser.add_argument("--conversations-per-user", type=int, default=1,
                        help="conversations each customer has, one after the other (default: %(default)s)")
    parser.add_argument("--think-time", type=float, default=0.0,
                        help="seconds a customer takes to type the next message (default: %(default)s)")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="llm",
                        help="llm: messages that need the LLM. no-llm: messages answered without it, to measure the "
                             "API servers and the database on their own (default: %(default)s)")
    parser.add_argument("--ramp-up", type=float, default=0.0,
                        help="seconds over which the customers' start times are spread evenly, instead of all "
                             "starting at once (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="seconds to wait for a reply before counting it as an error (default: %(default)s)")
    parser.add_argument("--pause", type=float, default=10.0,
                        help="seconds between runs, for the server to finish the last one (default: %(default)s)")
    parser.add_argument("--no-warm-up", dest="warm_up", action="store_false", help="skip the warm-up conversation")
    parser.add_argument("--auth-secret", default=os.environ.get("AUTH_SECRET"),
                        help="the server's AUTH_SECRET, to make the customers' access tokens (default: the AUTH_SECRET "
                             "environment variable)")
    parser.add_argument("--output", help="also save the results as JSON to this file")
    args = parser.parse_args(argv)
    if not args.auth_secret:
        parser.error("the server's AUTH_SECRET is needed: set the AUTH_SECRET environment variable or --auth-secret")

    if args.warm_up:
        warm_up(args)
    summaries = []
    for index, concurrency in enumerate(args.concurrency):
        if index:
            time.sleep(args.pause)
        print(f"Running {concurrency} customers at once, {args.conversations_per_user} conversation(s) each ...")
        summary = run_level(concurrency, args)
        print(f"  {summary['answered']} answered, {summary['fallbacks']} fallbacks, {summary['errors']} errors "
              f"in {summary['wall_seconds']:.0f}s")
        summaries.append(summary)
    print_report(summaries)
    if args.output:
        with open(args.output, "w") as output:
            json.dump({"settings": {k: v for k, v in vars(args).items() if k != "auth_secret"}, "results": summaries}, output, indent=2)
        print(f"\nSaved the results to {args.output}")


if __name__ == "__main__":
    main()
