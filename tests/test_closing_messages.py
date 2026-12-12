import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import (
    ANYTHING_ELSE_QUESTION,
    FAREWELL_REPLY,
    THANKS_REPLY,
    ChatBotConversation,
    closing_message_kind,
)
from chatbot.data_model import ChatBotState

CASHBACK = "CASHBACK_NOT_RECEIVED"
ORDER_ID = "ORD-0000123"
CASHBACK_RESULT = ("Cashback of 150.00 rupees for order ORD-0000123 is being processed and will be credited to "
                   "your wallet by 2026-12-20.")
# The conversation from the bug report, up to the customer's "Ok, thanks"
CASHBACK_HISTORY = [
    ("User", "I was promised a cashback on my last purchase but I haven't received it yet"),
    ("System", "Could you please share the order id for which you haven't received the cashback ? It looks like ORD-1234567."),
    ("User", "The order id is %s" % ORDER_ID),
    ("System", "I'm checking the cashback details for order %s ..." % ORDER_ID),
    ("System", CASHBACK_RESULT),
]
FINISHED_CASHBACK = {
    "primary_focus_intent": CASHBACK,
    "global_order_id": ORDER_ID,
    "cashback_not_received": {"status": "COMPLETED", "order_id": ORDER_ID, "cashback_status": "PENDING",
                              "cashback_amount": 150.0},
}
COLLECTING_CASHBACK = {
    "primary_focus_intent": CASHBACK,
    "active_intents": [CASHBACK],
    "cashback_not_received": {"status": "COLLECTING_SLOTS"},
}


def make_conversation(saved_state, history, llm_result=None):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.relational_database.get_chat_bot_state.return_value = saved_state
    conversation.relational_database.get_message_history.return_value = list(history)
    conversation.conversation_history = []
    conversation.current_chat_bot_state = ChatBotState()
    conversation.UPDATE_STATE_PROMPT_FILE_NAME = "./resources/dst_ecommerce_support_chatbot_prompt.txt"
    conversation.get_cashback_details = MagicMock()
    structured_llm = MagicMock()
    structured_llm.invoke.return_value = llm_result or ChatBotState.model_validate(saved_state)
    conversation.base_llm = MagicMock()
    conversation.base_llm.with_structured_output.return_value = structured_llm
    return conversation


def send(conversation, message):
    conversation.update("user", "conv", message, "msg-1", "2026-12-12T10:00:00Z")

    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "message-complete"
    return [event["data"]["message"] for event in events if event["event"] == "message-update"]


@pytest.mark.parametrize("text,expected", [
    ("Ok, thanks", "thanks"),
    ("ok thanks", "thanks"),
    ("Thanks!", "thanks"),
    ("Thank you so much for your help \U0001F60A", "thanks"),
    ("Okay, thank you very much", "thanks"),
    ("thx", "thanks"),
    ("Great, much appreciated", "thanks"),
    ("Ok", "acknowledgement"),
    ("Got it.", "acknowledgement"),
    ("Alright, sounds good", "acknowledgement"),
    ("Bye", "goodbye"),
    ("Goodbye!", "goodbye"),
    ("Ok, take care", "goodbye"),
    ("Thanks, have a nice day", "goodbye"),
    ("No thanks", "farewell"),
    ("No, that's all", "farewell"),
    ("That’s it, thanks", "farewell"),
    ("Thanks, bye!", "goodbye"),
    ("No", "farewell"),
    ("Nope, I'm good", "farewell"),
    ("Ok, thanks. Where is my order?", None),
    ("Thanks, but my cashback for ORD-1234567 is still missing", None),
    ("Ok, the order id is ORD-1234567", None),
    ("No, I want to change the address", None),
    ("Thanksgiving order", None),
    ("Know what, okay", None),
    ("", None),
    (None, None),
])
def test_closing_message_kind(text, expected):
    assert closing_message_kind(text) == expected


def test_thanks_after_a_finished_flow_asks_if_anything_else_is_needed():
    conversation = make_conversation(FINISHED_CASHBACK, CASHBACK_HISTORY)

    assert send(conversation, "Ok, thanks") == [THANKS_REPLY]
    assert THANKS_REPLY == "You're welcome! Is there anything else I can help you with ?"


def test_closing_message_skips_the_llm_and_the_backend():
    conversation = make_conversation(FINISHED_CASHBACK, CASHBACK_HISTORY)

    send(conversation, "Ok, thanks")

    conversation.base_llm.with_structured_output.assert_not_called()
    conversation.get_cashback_details.assert_not_called()
    conversation.relational_database.update_chat_bot_state.assert_not_called()


def test_closing_message_and_reply_are_recorded():
    conversation = make_conversation(FINISHED_CASHBACK, CASHBACK_HISTORY)

    send(conversation, "Ok, thanks")

    saved = [call.args[2] for call in conversation.relational_database.add_message.call_args_list]
    assert [(item["sender"], item["message"]) for item in saved] == [("User", "Ok, thanks"), ("System", THANKS_REPLY)]


def test_acknowledgement_asks_if_anything_else_is_needed():
    conversation = make_conversation(FINISHED_CASHBACK, CASHBACK_HISTORY)

    assert send(conversation, "Got it") == [ANYTHING_ELSE_QUESTION]


@pytest.mark.parametrize("message", ["Bye", "No, that's all", "Thanks, bye"])
def test_farewell_ends_politely(message):
    conversation = make_conversation(FINISHED_CASHBACK, CASHBACK_HISTORY)

    assert send(conversation, message) == [FAREWELL_REPLY]


@pytest.mark.parametrize("message", ["No", "Ok", "Thanks"])
def test_any_closing_word_after_anything_else_ends_politely(message):
    history = CASHBACK_HISTORY + [("User", "Ok, thanks"), ("System", THANKS_REPLY)]
    conversation = make_conversation(FINISHED_CASHBACK, history)

    assert send(conversation, message) == [FAREWELL_REPLY]


def test_closing_message_at_the_start_of_a_conversation():
    conversation = make_conversation({}, [])

    assert send(conversation, "Thanks") == [THANKS_REPLY]


@pytest.mark.parametrize("message", ["Ok", "Thanks", "No", "No thanks", "That's all"])
def test_closing_word_while_a_flow_waits_for_details_keeps_the_flow_going(message):
    history = CASHBACK_HISTORY[:2]
    conversation = make_conversation(COLLECTING_CASHBACK, history)

    messages = send(conversation, message)

    conversation.base_llm.with_structured_output.assert_called_once()
    assert len(messages) == 1 and "share the order id" in messages[0]


def test_new_request_after_thanks_is_handled_normally():
    llm_result = ChatBotState.model_validate({**FINISHED_CASHBACK, "primary_focus_intent": "TRACK_DELIVERY_DELAY",
                                              "active_intents": ["TRACK_DELIVERY_DELAY"]})
    conversation = make_conversation(FINISHED_CASHBACK, CASHBACK_HISTORY, llm_result=llm_result)
    conversation.get_delivery_delay_details = MagicMock()

    messages = send(conversation, "Thanks. Also, where is my other order?")

    conversation.base_llm.with_structured_output.assert_called_once()
    assert THANKS_REPLY not in messages and FAREWELL_REPLY not in messages
    # The delivery flow picks up the order id the customer typed earlier
    assert messages[0] == "I'm checking the delivery details for order %s ..." % ORDER_ID


@pytest.mark.parametrize("message", ["Bye", "Goodbye", "Ok, bye", "Thanks, take care"])
def test_goodbye_ends_the_chat_even_while_a_flow_waits_for_details(message):
    conversation = make_conversation(COLLECTING_CASHBACK, CASHBACK_HISTORY[:2])

    assert send(conversation, message) == [FAREWELL_REPLY]
    conversation.base_llm.with_structured_output.assert_not_called()
    conversation.relational_database.update_chat_bot_state.assert_not_called()


def test_goodbye_with_a_request_is_handled_normally():
    llm_result = ChatBotState.model_validate({**COLLECTING_CASHBACK, "cashback_not_received": {
        "status": "CHECKING_WITH_BACKEND", "order_id": "ORD-1234567"}})
    conversation = make_conversation(COLLECTING_CASHBACK, CASHBACK_HISTORY[:2], llm_result=llm_result)
    conversation.get_cashback_details.return_value = {
        "order_id": "ORD-1234567", "cashback_status": "PENDING", "cashback_amount": 150.0,
        "expected_credit_date": "2026-12-20", "credited_on": None, "credited_to": "wallet",
        "ineligibility_reason": None}

    messages = send(conversation, "It is ORD-1234567, bye")

    assert FAREWELL_REPLY not in messages
    conversation.get_cashback_details.assert_called_once_with("ORD-1234567")
