import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import ChatBotConversation, find_order_ids, invalid_order_id_message
from chatbot.data_model import ChatBotState, TaskStatus

INTENT = "CASHBACK_NOT_RECEIVED"
FIRST, SECOND = "ORD-1000001", "ORD-2000002"


def make_conversation(prior, history=(), backend_status="OVERDUE"):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = list(history)
    conversation.current_chat_bot_state = prior
    conversation.get_cashback_details = MagicMock(side_effect=lambda order_id: {
        "order_id": order_id,
        "cashback_status": backend_status,
        "cashback_amount": 150.0,
        "expected_credit_date": "2026-12-20",
        "credited_on": None,
        "credited_to": "wallet",
        "ineligibility_reason": None,
    })
    conversation.raise_cashback_ticket = MagicMock(return_value="TKT-1")
    return conversation


def llm_state(status="NOT_STARTED", order_id=None, global_order_id=None, focus=INTENT, **slots):
    return ChatBotState.model_validate({
        "active_intents": [focus] if focus else [],
        "primary_focus_intent": focus,
        "global_order_id": global_order_id,
        "cashback_not_received": {"status": status, "order_id": order_id, **slots},
    })


def resolved_prior(status="COMPLETED", cashback_status="PENDING", order_id=FIRST, ticket_id=None):
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    return ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": INTENT,
        "global_order_id": order_id,
        "blocked_intents": [INTENT] if status == "FAILED" else [],
        "cashback_not_received": {"status": status, "order_id": order_id, "cashback_status": cashback_status,
                                  "cashback_amount": 150.0, "ticket_id": ticket_id},
    })


def run_turn(conversation, updated_state, user_message):
    # update_chat_bot_state() records the message before validate_and_correct() runs
    conversation.conversation_history.append(("User", user_message))
    conversation.validate_and_correct("user", "conv", updated_state, user_message)

    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "message-complete"
    return [event["data"]["message"] for event in events[:-1]]


@pytest.mark.parametrize("text,expected", [
    ("It is ORD-1234567", ["ORD-1234567"]),
    ("ord-1234567 please", ["ORD-1234567"]),
    ("ORD-1234567 and ORD-7654321", ["ORD-1234567", "ORD-7654321"]),
    ("ORD-123456", []),
    ("ORD-12345678", []),
    ("1234567", []),
    ("XORD-1234567", []),
    (None, []),
])
def test_find_order_ids(text, expected):
    assert find_order_ids(text) == expected


@pytest.mark.parametrize("status", ["CHECKING_WITH_BACKEND", "READY_FOR_EXECUTION", "COMPLETED", "FAILED"])
def test_status_without_any_order_id_asks_for_it(status):
    conversation = make_conversation(ChatBotState())

    messages = run_turn(conversation, llm_state(status=status), "my cashback is missing")

    assert len(messages) == 1 and "share the order id" in messages[0]
    assert conversation.current_chat_bot_state.cashback_not_received.status == TaskStatus.COLLECTING_SLOTS
    conversation.get_cashback_details.assert_not_called()


def test_order_id_the_customer_never_typed_is_rejected():
    conversation = make_conversation(ChatBotState())

    messages = run_turn(conversation, llm_state(order_id="ORD-5512001", global_order_id="ORD-5512001"),
                        "my cashback is missing")

    assert "share the order id" in messages[0]
    conversation.get_cashback_details.assert_not_called()
    assert conversation.current_chat_bot_state.cashback_not_received.order_id is None


def test_malformed_order_id_is_rejected():
    conversation = make_conversation(ChatBotState())

    messages = run_turn(conversation, llm_state(order_id="ORD-123"), "cashback for ORD-123 is missing")

    assert messages == [invalid_order_id_message(["ORD-123"])]
    conversation.get_cashback_details.assert_not_called()


def test_order_id_is_read_from_the_message_when_the_llm_misses_it():
    conversation = make_conversation(ChatBotState())

    run_turn(conversation, llm_state(), "cashback for ord-1000001 is missing")

    conversation.get_cashback_details.assert_called_once_with(FIRST)
    assert conversation.current_chat_bot_state.global_order_id == FIRST


def test_earlier_customer_order_id_is_reused():
    conversation = make_conversation(ChatBotState(global_order_id=FIRST), history=[("User", "change address for %s" % FIRST)])

    run_turn(conversation, llm_state(), "I also did not get the cashback for that order")

    conversation.get_cashback_details.assert_called_once_with(FIRST)


@pytest.mark.parametrize("status", ["COMPLETED", "CHECKING_WITH_BACKEND", "NOT_STARTED"])
def test_follow_up_on_same_order_replies_without_new_lookup_or_ticket(status):
    conversation = make_conversation(resolved_prior())

    messages = run_turn(conversation, llm_state(status=status, order_id=FIRST, global_order_id=FIRST), "Thanks")

    assert len(messages) == 1 and "already checked" in messages[0] and FIRST in messages[0]
    conversation.get_cashback_details.assert_not_called()
    conversation.raise_cashback_ticket.assert_not_called()
    assert INTENT not in conversation.current_chat_bot_state.active_intents


def test_retyping_the_same_order_does_not_repeat_the_lookup():
    conversation = make_conversation(resolved_prior())

    messages = run_turn(conversation, llm_state(status="CHECKING_WITH_BACKEND", order_id=FIRST), FIRST)

    assert "already checked" in messages[0]
    conversation.get_cashback_details.assert_not_called()


def test_follow_up_where_llm_drops_the_focus_still_gets_a_reply():
    conversation = make_conversation(resolved_prior())

    messages = run_turn(conversation, llm_state(global_order_id=FIRST, focus=None), "Thanks")

    assert len(messages) == 1 and "already checked" in messages[0]


def test_overdue_follow_up_mentions_the_ticket():
    conversation = make_conversation(resolved_prior(cashback_status="OVERDUE", ticket_id="TKT-1"))

    messages = run_turn(conversation, llm_state(status="COMPLETED", order_id=FIRST), "When will it come?")

    assert "TKT-1" in messages[0] and "3 business days" in messages[0]
    conversation.raise_cashback_ticket.assert_not_called()


def test_ticket_id_is_saved_when_raised():
    conversation = make_conversation(ChatBotState())

    run_turn(conversation, llm_state(), "cashback for %s is missing" % FIRST)

    assert conversation.current_chat_bot_state.cashback_not_received.ticket_id == "TKT-1"


def test_new_order_clears_the_previous_ticket():
    conversation = make_conversation(resolved_prior(cashback_status="OVERDUE", ticket_id="TKT-OLD"), backend_status="PENDING")

    run_turn(conversation, llm_state(status="COMPLETED", order_id=FIRST), "What about %s?" % SECOND)

    assert conversation.current_chat_bot_state.cashback_not_received.ticket_id is None


@pytest.mark.parametrize("llm_order_id,llm_global", [(FIRST, FIRST), (None, None), (SECOND, FIRST), (FIRST, SECOND)])
def test_different_order_in_message_starts_a_new_lookup_whatever_the_llm_returns(llm_order_id, llm_global):
    conversation = make_conversation(resolved_prior(status="FAILED", cashback_status="NOT_ELIGIBLE"))

    messages = run_turn(conversation, llm_state(status="FAILED", order_id=llm_order_id, global_order_id=llm_global),
                        "Please check %s instead" % SECOND)

    conversation.get_cashback_details.assert_called_once_with(SECOND)
    assert "TKT-1" in messages[-1]
    state = conversation.current_chat_bot_state
    assert state.cashback_not_received.order_id == SECOND
    assert state.global_order_id == SECOND
    assert state.cashback_not_received.status == TaskStatus.COMPLETED
    assert INTENT not in state.blocked_intents


def test_order_id_in_the_focus_field_falls_back_to_the_previous_focus():
    conversation = make_conversation(resolved_prior(status="FAILED", cashback_status="NOT_ELIGIBLE"))

    messages = run_turn(conversation, llm_state(status="FAILED", order_id=FIRST, focus=SECOND),
                        "Please check %s instead" % SECOND)

    assert conversation.current_chat_bot_state.primary_focus_intent == INTENT
    assert SECOND not in conversation.current_chat_bot_state.active_intents
    conversation.get_cashback_details.assert_called_once_with(SECOND)
    assert messages


def test_order_id_in_the_focus_field_uses_active_intents_on_the_first_turn():
    state = llm_state(focus=FIRST)
    state.active_intents = [FIRST, INTENT]
    conversation = make_conversation(ChatBotState())

    run_turn(conversation, state, "cashback for %s is missing" % FIRST)

    assert conversation.current_chat_bot_state.primary_focus_intent == INTENT
    conversation.get_cashback_details.assert_called_once_with(FIRST)


def test_unknown_focus_with_nothing_to_fall_back_on_is_cleared():
    conversation = make_conversation(ChatBotState())

    run_turn(conversation, llm_state(focus="NONSENSE"), "hello")

    assert conversation.current_chat_bot_state.primary_focus_intent is None
