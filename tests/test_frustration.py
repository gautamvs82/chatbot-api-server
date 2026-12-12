import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import (
    ANYTHING_ELSE_QUESTION,
    FAREWELL_REPLY,
    SORRY_PREFIX,
    ChatBotConversation,
    is_frustrated,
)
from chatbot.data_model import ChatBotState

TRACK = "TRACK_DELIVERY_DELAY"
CASHBACK = "CASHBACK_NOT_RECEIVED"
ORDER_ID = "ORD-0012345"
DELAY_RESULT = ("Your order ORD-0012345 is delayed because of bad weather on the delivery route. "
                "It should now arrive by 2026-12-20.")
# The conversation from the bug report, up to the customer's "That's too late"
DELAY_HISTORY = [
    ("User", "Hi, I want to track the my last order which was expected to be delivered yesterday"),
    ("System", "Could you please share the order id for the delivery you're asking about ? It looks like ORD-1234567."),
    ("User", "Ok, it is %s" % ORDER_ID),
    ("System", "I'm checking the delivery details for order %s ..." % ORDER_ID),
    ("System", DELAY_RESULT),
]
FINISHED_DELAY = {
    "primary_focus_intent": TRACK,
    "global_order_id": ORDER_ID,
    "track_delivery_delay": {"status": "COMPLETED", "order_id": ORDER_ID, "delivery_status": "DELAYED",
                             "delay_reason": "of bad weather on the delivery route", "revised_eta": "2026-12-20"},
}
COLLECTING_DELAY = {
    "primary_focus_intent": TRACK,
    "active_intents": [TRACK],
    "track_delivery_delay": {"status": "COLLECTING_SLOTS"},
}
DELAY_APOLOGY = ("I'm really sorry for the delay with order ORD-0012345, and I understand how frustrating this is. "
                 "It has been held up because of bad weather on the delivery route, and it should now arrive by "
                 "2026-12-20. " + ANYTHING_ELSE_QUESTION)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("chatbot.chatbot_conversation.time.sleep", lambda _: None)


def make_conversation(saved_state, history, llm_result=None):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.relational_database.get_chat_bot_state.return_value = saved_state
    conversation.relational_database.get_message_history.return_value = list(history)
    conversation.conversation_history = []
    conversation.current_chat_bot_state = ChatBotState()
    conversation.UPDATE_STATE_PROMPT_FILE_NAME = "./resources/dst_ecommerce_support_chatbot_prompt.txt"
    conversation.get_delivery_delay_details = MagicMock(side_effect=lambda order_id: {
        "order_id": order_id, "delivery_status": "DELAYED", "delay_reason": "of bad weather on the delivery route",
        "revised_eta": "2026-12-20", "delivered_on": None})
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
    ("That's too late", True),
    ("That’s way too long", True),
    ("Why is it taking so long?", True),
    ("This is unacceptable", True),
    ("I'm really frustrated", True),
    ("Very disappointing service", True),
    ("I'm still waiting for my order", True),
    ("This is a joke", True),
    ("Ok, thanks", False),
    ("Where is my order?", False),
    ("It is ORD-1234567", False),
    ("Change the address to 5 Late Road", False),
    ("", False),
    (None, False),
])
def test_is_frustrated(text, expected):
    assert is_frustrated(text) is expected


def test_complaint_about_a_delay_gets_an_apology():
    conversation = make_conversation(FINISHED_DELAY, DELAY_HISTORY)

    assert send(conversation, "That's too late") == [DELAY_APOLOGY]


def test_apology_skips_the_llm_and_the_backend_and_is_recorded():
    conversation = make_conversation(FINISHED_DELAY, DELAY_HISTORY)

    send(conversation, "That's too late")

    conversation.base_llm.with_structured_output.assert_not_called()
    conversation.get_delivery_delay_details.assert_not_called()
    conversation.relational_database.update_chat_bot_state.assert_not_called()
    saved = [call.args[2] for call in conversation.relational_database.add_message.call_args_list]
    assert [(item["sender"], item["message"]) for item in saved] == [("User", "That's too late"), ("System", DELAY_APOLOGY)]


def test_apology_without_a_known_reason():
    saved = {**FINISHED_DELAY, "track_delivery_delay": {**FINISHED_DELAY["track_delivery_delay"], "delay_reason": None}}
    conversation = make_conversation(saved, DELAY_HISTORY)

    messages = send(conversation, "This is ridiculous")

    assert messages == ["I'm really sorry for the delay with order ORD-0012345, and I understand how frustrating "
                        "this is. It should now arrive by 2026-12-20. " + ANYTHING_ELSE_QUESTION]


def test_complaint_about_a_finished_cashback_gets_an_apology():
    saved = {"primary_focus_intent": CASHBACK, "global_order_id": ORDER_ID,
             "cashback_not_received": {"status": "COMPLETED", "order_id": ORDER_ID, "cashback_status": "PENDING"}}
    conversation = make_conversation(saved, [("System", "Cashback ... will be credited by 2026-12-20.")])

    assert send(conversation, "That's way too slow, I'm not happy") == [SORRY_PREFIX + " " + ANYTHING_ELSE_QUESTION]


def test_no_after_the_apology_ends_the_chat():
    history = DELAY_HISTORY + [("User", "That's too late"), ("System", DELAY_APOLOGY)]
    conversation = make_conversation(FINISHED_DELAY, history)

    assert send(conversation, "No") == [FAREWELL_REPLY]


def test_complaint_while_a_flow_waits_for_details_apologises_and_asks_again():
    conversation = make_conversation(COLLECTING_DELAY, DELAY_HISTORY[:2])

    messages = send(conversation, "This is taking too long")

    conversation.base_llm.with_structured_output.assert_called_once()
    assert messages[0] == "I'm really sorry for the trouble."
    assert "share the order id" in messages[1] and len(messages) == 2


def test_complaint_with_a_new_order_id_apologises_and_checks_it():
    other = "ORD-7654321"
    llm_result = ChatBotState.model_validate({**FINISHED_DELAY, "active_intents": [TRACK]})
    conversation = make_conversation(FINISHED_DELAY, DELAY_HISTORY, llm_result=llm_result)

    messages = send(conversation, "Unacceptable. And where is %s?" % other)

    assert messages[0] == "I'm really sorry for the trouble."
    conversation.get_delivery_delay_details.assert_called_once_with(other)


def test_complaint_asking_for_another_flow_is_handled_normally():
    llm_result = ChatBotState.model_validate({**FINISHED_DELAY, "primary_focus_intent": "CHANGE_DELIVERY_ADDRESS",
                                              "active_intents": ["CHANGE_DELIVERY_ADDRESS"]})
    conversation = make_conversation(FINISHED_DELAY, DELAY_HISTORY, llm_result=llm_result)

    conversation.update_delivery_address = MagicMock(return_value=True)

    messages = send(conversation, "That's too late, change the address to 12 MG Road, Pune 411001")

    conversation.base_llm.with_structured_output.assert_called_once()
    assert messages[0] == "I'm really sorry for the trouble."
    assert DELAY_APOLOGY not in messages
    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address="12 MG Road, Pune 411001")


def test_complaint_with_no_flow_asks_what_went_wrong():
    conversation = make_conversation({}, [], llm_result=ChatBotState())

    assert send(conversation, "Your service is terrible") == [
        "I'm really sorry for the trouble.", "Could you please tell me more about the issue so I can help ?"]


def test_calm_message_gets_no_apology():
    conversation = make_conversation(COLLECTING_DELAY, DELAY_HISTORY[:2])

    messages = send(conversation, "Where is my order?")

    assert not any("sorry" in message.lower() for message in messages)
