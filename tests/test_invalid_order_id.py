import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import (
    ChatBotConversation,
    find_invalid_order_ids,
    find_order_ids,
    invalid_order_id_message,
)
from chatbot.data_model import ChatBotState, TaskStatus

CASHBACK = "CASHBACK_NOT_RECEIVED"
ADDRESS = "CHANGE_DELIVERY_ADDRESS"
TRACK = "TRACK_DELIVERY_DELAY"
VALID = "ORD-1000001"
INVALID = "ORD-0000123313424124"
NEW_ADDRESS = "12 MG Road, Pune 411001"


def make_conversation(prior=None, history=()):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = list(history)
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    conversation.current_chat_bot_state = ChatBotState().model_copy(deep=True, update=prior or {})
    conversation.get_cashback_details = MagicMock()
    conversation.get_delivery_delay_details = MagicMock()
    conversation.update_delivery_address = MagicMock(return_value=True)
    conversation.is_eligibile_for_address_change = MagicMock(return_value=(True, None))
    return conversation


def llm_state(focus, **slots):
    return ChatBotState.model_validate({"primary_focus_intent": focus, "active_intents": [focus], **slots})


def run_turn(conversation, updated_state, user_message):
    # update_chat_bot_state() records the message before validate_and_correct() runs
    conversation.conversation_history.append(("User", user_message))
    conversation.validate_and_correct("user", "conv", updated_state, user_message)

    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "message-complete"
    return [event["data"]["message"] for event in events[:-1]]


@pytest.mark.parametrize("text,valid,invalid", [
    ("The order id is ORD-0000123313424124", [], ["ORD-0000123313424124"]),
    ("It is ORD-1234567", ["ORD-1234567"], []),
    ("ord-123", [], ["ORD-123"]),
    ("ORD1234567", [], ["ORD1234567"]),
    ("ORD-12a4567", [], ["ORD-12A4567"]),
    ("ORD-1234567-8", [], ["ORD-1234567-8"]),
    ("ORD-", [], ["ORD"]),
    ("ORD-1234567 and ORD-99", ["ORD-1234567"], ["ORD-99"]),
    ("My order is late", [], []),
    ("Ordinary question", [], []),
    (None, [], []),
])
def test_order_id_parsing(text, valid, invalid):
    assert find_order_ids(text) == valid
    assert find_invalid_order_ids(text) == invalid


def test_invalid_order_id_while_collecting_says_it_is_invalid():
    # The conversation from the bug report
    history = [
        ("User", "I was promised a cashback on my last purchase but I haven't received it yet"),
        ("System", "Could you please share the order id for which you haven't received the cashback ? "
                   "It looks like ORD-1234567."),
    ]
    prior = {"primary_focus_intent": CASHBACK, "active_intents": [CASHBACK],
             "cashback_not_received": {"status": "COLLECTING_SLOTS"}}
    conversation = make_conversation(prior, history)

    messages = run_turn(conversation, llm_state(CASHBACK, cashback_not_received={"order_id": INVALID}),
                        "The order id is %s" % INVALID)

    assert messages == ["The order id ORD-0000123313424124 you provided is invalid. A valid order id looks like "
                        "ORD-1234567, with 7 digits after ORD-. Could you please check and share the correct order id ?"]
    assert conversation.current_chat_bot_state.cashback_not_received.status == TaskStatus.COLLECTING_SLOTS
    conversation.get_cashback_details.assert_not_called()


def test_corrected_order_id_after_an_invalid_one_is_checked():
    prior = {"primary_focus_intent": CASHBACK, "active_intents": [CASHBACK],
             "cashback_not_received": {"status": "COLLECTING_SLOTS"}}
    conversation = make_conversation(prior, [("User", "The order id is %s" % INVALID)])

    run_turn(conversation, llm_state(CASHBACK), "Sorry, it is %s" % VALID)

    conversation.get_cashback_details.assert_called_once_with(VALID)


def test_invalid_order_id_does_not_fall_back_to_an_earlier_one():
    # The customer typed a valid id earlier, but this message is about a different, mistyped one
    conversation = make_conversation({"global_order_id": VALID}, [("User", "Where is %s?" % VALID)])

    messages = run_turn(conversation, llm_state(TRACK), "Where is %s?" % INVALID)

    assert messages == [invalid_order_id_message([INVALID])]
    conversation.get_delivery_delay_details.assert_not_called()


def test_invalid_order_id_after_a_finished_flow_says_it_is_invalid():
    prior = {"primary_focus_intent": TRACK, "global_order_id": VALID,
             "track_delivery_delay": {"status": "COMPLETED", "order_id": VALID, "delivery_status": "DELAYED",
                                      "revised_eta": "2026-12-20"}}
    conversation = make_conversation(prior, [("User", "Where is %s?" % VALID)])

    messages = run_turn(conversation, llm_state(TRACK), "And where is ORD-77?")

    assert messages == [invalid_order_id_message(["ORD-77"])]
    assert conversation.current_chat_bot_state.track_delivery_delay.order_id == VALID
    conversation.get_delivery_delay_details.assert_not_called()


def test_invalid_order_id_asks_for_the_address_too_when_it_is_missing():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(ADDRESS), "Change the address of ORD-12")

    assert messages == [invalid_order_id_message(["ORD-12"]) + " Please also share the new delivery address."]


def test_invalid_order_id_never_changes_the_address_of_an_earlier_order():
    prior = {"primary_focus_intent": ADDRESS, "global_order_id": VALID,
             "change_delivery_address": {"status": "COMPLETED", "order_id": VALID, "new_address": "1 Old Street, Goa 403002"}}
    conversation = make_conversation(prior, [("User", "Change %s to 1 Old Street, Goa 403002" % VALID)])

    messages = run_turn(conversation, llm_state(ADDRESS, change_delivery_address={"new_address": NEW_ADDRESS}),
                        "Change ORD-12 to %s" % NEW_ADDRESS)

    assert messages == [invalid_order_id_message(["ORD-12"])]
    conversation.update_delivery_address.assert_not_called()


def test_valid_order_id_wins_over_an_invalid_one():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(TRACK), "Where is %s? Not ORD-99" % VALID)

    assert invalid_order_id_message(["ORD-99"]) not in messages
    conversation.get_delivery_delay_details.assert_called_once_with(VALID)


def test_invalid_order_id_in_a_promo_flow_is_ignored():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state("PROMO_CODE_ERRORS"), "My promo code fails on ORD-12")

    assert messages == ["Could you please share the promo code ?"]
