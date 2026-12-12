import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import (
    INCOMPLETE_ADDRESS_MESSAGE,
    RESUME_MESSAGES,
    ChatBotConversation,
    find_address,
    is_complete_address,
)
from chatbot.data_model import ChatBotState

ADDRESS = "CHANGE_DELIVERY_ADDRESS"
CASHBACK = "CASHBACK_NOT_RECEIVED"
ORDER_ID = "ORD-5555567"
FIRST_ADDRESS = "Cannaught Palace, Delhi - 100001"
SECOND_ADDRESS = "Satyam Park, Rajkot 360003"
ALREADY_UPDATED = ("The delivery address for order ORD-5555567 was already updated to Cannaught Palace, Delhi - 100001. "
                   "To change it again, please reply with just the new address.")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("chatbot.chatbot_conversation.time.sleep", lambda _: None)


@pytest.mark.parametrize("text,bare_allowed,expected", [
    ("The new address is Satyam Park, Rajkot 360003", False, SECOND_ADDRESS),
    ("Order id is ORD-5555567 and address is Cannaught Palace, Delhi - 100001", False, FIRST_ADDRESS),
    ("Address is Cannaught Palace, Delhi - 100001 and the order id is ORD-5555567", False, FIRST_ADDRESS),
    ("New address: 12 MG Road, Pune 411001", False, "12 MG Road, Pune 411001"),
    ("Please change it to 7 Lake View, Goa 403001", False, "7 Lake View, Goa 403001"),
    ("Deliver ORD-5555567 to 44 Station Road, Kochi instead", False, "44 Station Road, Kochi instead"),
    ("Update the address to 12 MG Road, Pune 411001 for order ORD-5555567 please", False, "12 MG Road, Pune 411001"),
    ("Satyam Park, Rajkot 360003", True, SECOND_ADDRESS),
    ("Sorry, it is Satyam Park, Rajkot 360003", True, SECOND_ADDRESS),
    ("Ok, the correct address is Satyam Park, Rajkot 360003", False, SECOND_ADDRESS),
    ("Here it is: Satyam Park, Rajkot 360003", True, SECOND_ADDRESS),
    ("Satyam Park, Rajkot 360003", False, None),
    ("Could you please change the delivery address for my last order ?", False, None),
    ("My address is wrong", False, None),
    ("Change the address to my office", False, None),
    ("Before that, could you please change the delivery address for my last order ?", True, None),
    ("It is ORD-5555567", True, None),
    ("Thanks", True, None),
    ("My cashback for 2 orders is missing, can you check?", True, None),
    (None, True, None),
])
def test_find_address(text, bare_allowed, expected):
    assert find_address(text, bare_allowed=bare_allowed) == expected


def make_conversation(prior, history):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = list(history)
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    conversation.current_chat_bot_state = ChatBotState().model_copy(deep=True, update=prior)
    conversation.is_eligibile_for_address_change = MagicMock(return_value=(True, None))
    conversation.update_delivery_address = MagicMock(return_value=True)
    conversation.get_cashback_details = MagicMock()
    return conversation


def run_turn(conversation, llm_fields, user_message):
    # update_chat_bot_state() records the message before validate_and_correct() runs
    conversation.conversation_history.append(("User", user_message))
    conversation.validate_and_correct("user", "conv", ChatBotState.model_validate(llm_fields), user_message)

    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    return [event["data"]["message"] for event in asyncio.run(collect())[:-1]]


FINISHED_ADDRESS = {"status": "COMPLETED", "order_id": ORDER_ID, "new_address": FIRST_ADDRESS,
                    "is_address_eligible_for_change": True}
# The conversation from the bug report, after the first address change finished
HISTORY = [
    ("User", "I have not received the cashback for one of my orders"),
    ("System", "Could you please share the order id for which you haven't received the cashback ? It looks like ORD-1234567."),
    ("User", "Before that, could you please change the delivery address for my last order ?"),
    ("System", "Could you please share order id and delivery address ?"),
    ("User", "Order id is %s and address is %s" % (ORDER_ID, FIRST_ADDRESS)),
    ("System", ALREADY_UPDATED),
]


def test_second_address_is_used_when_the_llm_keeps_the_first_one():
    prior = {"primary_focus_intent": ADDRESS, "active_intents": [CASHBACK], "global_order_id": ORDER_ID,
             "change_delivery_address": FINISHED_ADDRESS, "cashback_not_received": {"status": "COLLECTING_SLOTS"}}
    conversation = make_conversation(prior, HISTORY)

    messages = run_turn(conversation, {"primary_focus_intent": CASHBACK, "active_intents": [CASHBACK],
                                       "change_delivery_address": FINISHED_ADDRESS},
                        "The new address is %s" % SECOND_ADDRESS)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=SECOND_ADDRESS)
    assert ALREADY_UPDATED not in messages
    assert "Your address has been updated." in messages
    # The cashback question the customer left waiting picks up again afterwards
    assert messages[-2] == RESUME_MESSAGES[CASHBACK]


def test_bare_address_after_being_asked_for_one_is_used():
    prior = {"primary_focus_intent": ADDRESS, "global_order_id": ORDER_ID, "change_delivery_address": FINISHED_ADDRESS}
    conversation = make_conversation(prior, HISTORY)

    run_turn(conversation, {"primary_focus_intent": ADDRESS, "change_delivery_address": FINISHED_ADDRESS}, SECOND_ADDRESS)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=SECOND_ADDRESS)


def test_same_address_again_is_not_changed_twice():
    prior = {"primary_focus_intent": ADDRESS, "global_order_id": ORDER_ID, "change_delivery_address": FINISHED_ADDRESS}
    conversation = make_conversation(prior, HISTORY)

    messages = run_turn(conversation, {"primary_focus_intent": ADDRESS, "change_delivery_address": FINISHED_ADDRESS},
                        "The address is %s" % FIRST_ADDRESS)

    conversation.update_delivery_address.assert_not_called()
    assert messages == [ALREADY_UPDATED]


def test_address_is_read_when_the_llm_misses_it_in_a_new_request():
    prior = {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS],
             "change_delivery_address": {"status": "COLLECTING_SLOTS"}}
    conversation = make_conversation(prior, HISTORY[2:4])

    run_turn(conversation, {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS]},
             "Order id is %s and address is %s" % (ORDER_ID, FIRST_ADDRESS))

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=FIRST_ADDRESS)



@pytest.mark.parametrize("address,expected", [
    ("Satyam Park, Rajkot 360003", True),
    ("Cannaught Palace, Delhi - 100001", True),
    ("12 MG Road, Pune 411 001", True),
    ("Flat 4B, Sea View Apartments, Marine Drive, Mumbai 400020", True),
    ("12 MG Road, Pune", False),
    ("my office", False),
    ("asdf", False),
    ("Pune 41100", False),
    ("Pune 011001", False),
    ("Call me on 9876543210", False),
    ("Order 411001", False),
    ("411001", False),
    ("", False),
    (None, False),
])
def test_is_complete_address(address, expected):
    assert is_complete_address(address) is expected


COLLECTING_ADDRESS = {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS],
                      "change_delivery_address": {"status": "COLLECTING_SLOTS"}}
ASKED_FOR_ADDRESS = [("User", "I want to change the delivery address of my order"),
                     ("System", "Could you please share order id and delivery address ?")]


@pytest.mark.parametrize("llm_address", ["my office", None], ids=["llm-extracts-it", "llm-misses-it"])
def test_address_without_a_pin_code_is_reported_and_not_used(llm_address):
    conversation = make_conversation(COLLECTING_ADDRESS, ASKED_FOR_ADDRESS)
    typed = "my office" if llm_address else "12 MG Road, Pune"

    messages = run_turn(conversation, {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS],
                                       "change_delivery_address": {"order_id": ORDER_ID, "new_address": llm_address}},
                        "Order id is %s and address is %s" % (ORDER_ID, typed))

    assert messages == [INCOMPLETE_ADDRESS_MESSAGE % typed]
    conversation.update_delivery_address.assert_not_called()
    address = conversation.current_chat_bot_state.change_delivery_address
    assert address.status == "COLLECTING_SLOTS"
    assert address.order_id == ORDER_ID and address.new_address is None


def test_incomplete_address_without_an_order_id_asks_for_both():
    conversation = make_conversation(COLLECTING_ADDRESS, ASKED_FOR_ADDRESS)

    messages = run_turn(conversation, {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS],
                                       "change_delivery_address": {"new_address": "my office"}},
                        "The address is my office")

    assert messages == [INCOMPLETE_ADDRESS_MESSAGE % "my office" + " Please also share the order id."]


def test_complete_address_after_an_incomplete_one_is_used():
    conversation = make_conversation(COLLECTING_ADDRESS, ASKED_FOR_ADDRESS)
    run_turn(conversation, {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS],
                            "change_delivery_address": {"order_id": ORDER_ID, "new_address": "my office"}},
             "Order id is %s and address is my office" % ORDER_ID)

    messages = run_turn(conversation, {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS],
                                       "change_delivery_address": {"order_id": ORDER_ID, "new_address": "my office"}},
                        "Sorry, it is %s" % SECOND_ADDRESS)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=SECOND_ADDRESS)
    assert messages[-1] == "Your address has been updated."


def test_incomplete_second_address_after_a_finished_change_is_reported():
    prior = {"primary_focus_intent": ADDRESS, "global_order_id": ORDER_ID, "change_delivery_address": FINISHED_ADDRESS}
    conversation = make_conversation(prior, HISTORY)

    messages = run_turn(conversation, {"primary_focus_intent": ADDRESS, "change_delivery_address": FINISHED_ADDRESS},
                        "The new address is 12 MG Road, Pune")

    assert messages == [INCOMPLETE_ADDRESS_MESSAGE % "12 MG Road, Pune"]
    conversation.update_delivery_address.assert_not_called()
    assert conversation.current_chat_bot_state.change_delivery_address.new_address == FIRST_ADDRESS
