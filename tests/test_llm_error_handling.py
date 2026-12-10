import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import ChatBotConversation
from chatbot.data_model import ChatBotState

SORRY = "Sorry, I couldn't process that just now. Please try again."
ORDER_ID = "ORD-1000001"


def make_conversation(llm_result, saved_state=None, history=()):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.relational_database.get_chat_bot_state.return_value = saved_state or {}
    conversation.relational_database.get_message_history.return_value = list(history)
    conversation.conversation_history = []
    conversation.current_chat_bot_state = ChatBotState()
    conversation.UPDATE_STATE_PROMPT_FILE_NAME = "./resources/dst_ecommerce_support_chatbot_prompt.txt"
    conversation.get_delivery_delay_details = MagicMock()
    structured_llm = MagicMock()
    if isinstance(llm_result, Exception):
        structured_llm.invoke.side_effect = llm_result
    else:
        structured_llm.invoke.return_value = llm_result
    conversation.base_llm = MagicMock()
    conversation.base_llm.with_structured_output.return_value = structured_llm
    return conversation


def send(conversation, message):
    conversation.update("user", "conv", message, "msg-1", "2026-12-10T10:00:00Z")

    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    return asyncio.run(collect())


def replies(events):
    return [event["data"]["message"] for event in events if event["event"] == "message-update"]


ERRORS = [
    Exception("prediction aborted, token repeat limit reached (status code: -1)"),
    ConnectionError("Ollama is not reachable"),
    ValueError("Invalid JSON output"),
]


@pytest.mark.parametrize("error", ERRORS, ids=["aborted", "connection", "invalid-output"])
def test_llm_error_gets_an_apology_instead_of_an_exception(error):
    events = send(make_conversation(error), "Okay, when will it come?")

    assert replies(events) == [SORRY]
    assert events[-1]["event"] == "message-complete"


def test_customer_message_and_apology_are_recorded():
    conversation = make_conversation(ConnectionError("down"))

    send(conversation, "Where is my order?")

    saved = [call.args[2] for call in conversation.relational_database.add_message.call_args_list]
    assert [(item["sender"], item["message"]) for item in saved] == [("User", "Where is my order?"), ("System", SORRY)]


def test_saved_state_is_left_unchanged_so_the_customer_can_retry():
    conversation = make_conversation(ConnectionError("down"))

    send(conversation, "Where is my order?")

    conversation.relational_database.update_chat_bot_state.assert_not_called()


def test_no_backend_is_called_when_the_llm_fails():
    saved = {"primary_focus_intent": "TRACK_DELIVERY_DELAY",
             "track_delivery_delay": {"status": "CHECKING_WITH_BACKEND", "order_id": ORDER_ID}}
    conversation = make_conversation(ConnectionError("down"), saved_state=saved)

    send(conversation, "Where is %s?" % ORDER_ID)

    conversation.get_delivery_delay_details.assert_not_called()


def test_message_that_cannot_be_escape_decoded_gets_an_apology():
    # Decoding happens while building the LLM request, and a stray backslash makes it raise
    events = send(make_conversation(ChatBotState()), "my path is C:\\x")

    assert replies(events) == [SORRY]


def test_normal_turn_is_unaffected():
    llm_state = ChatBotState.model_validate({"primary_focus_intent": "TRACK_DELIVERY_DELAY",
                                             "active_intents": ["TRACK_DELIVERY_DELAY"]})

    events = send(make_conversation(llm_state), "My delivery is late")

    assert SORRY not in replies(events)
    assert "share the order id" in replies(events)[0]
