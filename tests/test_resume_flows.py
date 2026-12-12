import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import RESUME_MESSAGES, ChatBotConversation
from chatbot.data_model import ChatBotState, TaskStatus

PROMO = "PROMO_CODE_ERRORS"
ADDRESS = "CHANGE_DELIVERY_ADDRESS"
CASHBACK = "CASHBACK_NOT_RECEIVED"
TRACK = "TRACK_DELIVERY_DELAY"
ORDER_ID = "ORD-1000001"
OTHER_ORDER_ID = "ORD-2000002"
NEW_ADDRESS = "12 MG Road, Pune 411001"
ASK_PROMO = "Could you please share the promo code ?"
ASK_TRACK_ORDER = "Could you please share the order id for the delivery you're asking about ? It looks like ORD-1234567."
ASK_CASHBACK_ORDER = ("Could you please share the order id for which you haven't received the cashback ? "
                      "It looks like ORD-1234567.")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("chatbot.chatbot_conversation.time.sleep", lambda _: None)


def make_conversation(prior=None, history=()):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = list(history)
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    conversation.current_chat_bot_state = ChatBotState().model_copy(deep=True, update=prior or {})
    conversation.is_eligibile_for_address_change = MagicMock(return_value=(True, None))
    conversation.update_delivery_address = MagicMock(return_value=True)
    conversation.get_cart_value = MagicMock(return_value=2000)
    conversation.get_cashback_details = MagicMock(side_effect=lambda order_id: {
        "order_id": order_id, "cashback_status": "PENDING", "cashback_amount": 150.0,
        "expected_credit_date": "2026-12-20", "credited_on": None, "credited_to": "wallet",
        "ineligibility_reason": None})
    conversation.get_delivery_delay_details = MagicMock(side_effect=lambda order_id: {
        "order_id": order_id, "delivery_status": "ON_TIME", "revised_eta": "2026-12-20", "delivered_on": None})
    return conversation


def llm_state(focus, active_intents, **fields):
    return ChatBotState.model_validate({"primary_focus_intent": focus, "active_intents": active_intents, **fields})


def run_turn(conversation, updated_state, user_message):
    # update_chat_bot_state() records the message before validate_and_correct() runs
    conversation.conversation_history.append(("User", user_message))
    conversation.validate_and_correct("user", "conv", updated_state, user_message)

    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "message-complete"
    return [event["data"]["message"] for event in events[:-1]]


def promo_then_address_conversation(llm_active_intents):
    # The conversation from the bug report
    prior = {"primary_focus_intent": PROMO, "active_intents": [PROMO], "promo_code_errors": {"status": "COLLECTING_SLOTS"}}
    history = [("User", "Hi, I'm getting promo code errors"), ("System", ASK_PROMO)]
    conversation = make_conversation(prior, history)
    messages = run_turn(conversation, llm_state(ADDRESS, llm_active_intents),
                        "But, before that, could you please update the address for my last order ?")
    assert messages == ["Could you please share order id and delivery address ?"]
    return conversation


def test_promo_code_flow_picks_up_again_after_the_address_change():
    conversation = promo_then_address_conversation([PROMO, ADDRESS])

    messages = run_turn(conversation, llm_state(ADDRESS, [PROMO, ADDRESS], change_delivery_address={
        "order_id": ORDER_ID, "new_address": NEW_ADDRESS}), "It is %s, deliver it to %s" % (ORDER_ID, NEW_ADDRESS))

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=NEW_ADDRESS)
    assert messages[-3:] == ["Your address has been updated.", RESUME_MESSAGES[PROMO], ASK_PROMO]
    state = conversation.current_chat_bot_state
    assert state.primary_focus_intent == PROMO
    assert state.promo_code_errors.status == TaskStatus.COLLECTING_SLOTS


def test_waiting_flow_is_kept_even_if_the_llm_drops_it():
    conversation = promo_then_address_conversation([ADDRESS])
    assert PROMO in conversation.current_chat_bot_state.active_intents

    messages = run_turn(conversation, llm_state(ADDRESS, [ADDRESS], change_delivery_address={
        "order_id": ORDER_ID, "new_address": NEW_ADDRESS}), "It is %s, deliver it to %s" % (ORDER_ID, NEW_ADDRESS))

    assert messages[-2:] == [RESUME_MESSAGES[PROMO], ASK_PROMO]


def test_promo_code_given_earlier_is_checked_when_the_flow_picks_up_again():
    conversation = make_conversation()
    message = "My promo code SUMMER20 isn't working, but first change the address of %s to %s" % (ORDER_ID, NEW_ADDRESS)

    messages = run_turn(conversation, llm_state(ADDRESS, [PROMO, ADDRESS], promo_code_errors={"promo_code": "SUMMER20"},
                                                change_delivery_address={"order_id": ORDER_ID, "new_address": NEW_ADDRESS}),
                        message)

    assert messages[-3:] == [RESUME_MESSAGES[PROMO], "I'm checking with the backend ...",
                             "Your code SUMMER20 is valid and can be applied to your cart"]
    assert conversation.current_chat_bot_state.active_intents == []


def test_waiting_cashback_question_asks_for_its_own_order_id():
    # The customer asked about cashback, then about another order's delivery. That order id may not be the cashback one.
    prior = {"primary_focus_intent": CASHBACK, "active_intents": [CASHBACK],
             "cashback_not_received": {"status": "COLLECTING_SLOTS"}}
    history = [("User", "My cashback is missing"), ("System", ASK_CASHBACK_ORDER)]
    conversation = make_conversation(prior, history)

    messages = run_turn(conversation, llm_state(TRACK, [CASHBACK, TRACK], global_order_id=OTHER_ORDER_ID),
                        "Wait, first tell me where is %s" % OTHER_ORDER_ID)

    conversation.get_delivery_delay_details.assert_called_once_with(OTHER_ORDER_ID)
    conversation.get_cashback_details.assert_not_called()
    assert messages[-2:] == [RESUME_MESSAGES[CASHBACK], ASK_CASHBACK_ORDER]


def test_waiting_delay_check_asks_for_its_order_id_instead_of_reusing_the_address_one():
    # The conversation from the bug report: the LLM copies the address change's order id into the waiting delay flow
    prior = {"primary_focus_intent": ADDRESS, "active_intents": [TRACK, ADDRESS],
             "track_delivery_delay": {"status": "COLLECTING_SLOTS"},
             "change_delivery_address": {"status": "COLLECTING_SLOTS"}}
    history = [("User", "Hi, I want to track the delay for my order"),
               ("System", ASK_TRACK_ORDER),
               ("User", "But, before that, could you please update the address for my last order ?"),
               ("System", "Could you please share order id and delivery address ?")]
    conversation = make_conversation(prior, history)
    address = "Satyam Park, Rajkot, 360003"

    messages = run_turn(conversation, llm_state(ADDRESS, [TRACK, ADDRESS], global_order_id=ORDER_ID,
                                                track_delivery_delay={"status": "CHECKING_WITH_BACKEND", "order_id": ORDER_ID},
                                                change_delivery_address={"order_id": ORDER_ID, "new_address": address}),
                        "Order id is %s and the address is %s" % (ORDER_ID, address))

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=address)
    conversation.get_delivery_delay_details.assert_not_called()
    assert messages[-3:] == ["Your address has been updated.", RESUME_MESSAGES[TRACK], ASK_TRACK_ORDER]
    state = conversation.current_chat_bot_state
    assert state.primary_focus_intent == TRACK
    assert state.track_delivery_delay.status == TaskStatus.COLLECTING_SLOTS
    assert state.track_delivery_delay.order_id is None

    # The customer then gives the delay's order id
    messages = run_turn(conversation, llm_state(TRACK, [TRACK]), "It is %s" % OTHER_ORDER_ID)

    conversation.get_delivery_delay_details.assert_called_once_with(OTHER_ORDER_ID)


def test_waiting_address_change_keeps_its_own_order_id():
    prior = {"primary_focus_intent": ADDRESS, "active_intents": [ADDRESS], "global_order_id": ORDER_ID,
             "change_delivery_address": {"status": "COLLECTING_SLOTS", "order_id": ORDER_ID}}
    history = [("User", "Change the address of my order"), ("System", "Could you please share order id and delivery address ?"),
               ("User", "It is %s" % ORDER_ID), ("System", "Could you please share delivery address ?")]
    conversation = make_conversation(prior, history)

    messages = run_turn(conversation, llm_state(TRACK, [ADDRESS, TRACK], global_order_id=OTHER_ORDER_ID,
                                                change_delivery_address={"order_id": OTHER_ORDER_ID}),
                        "Before that, where is %s?" % OTHER_ORDER_ID)

    conversation.get_delivery_delay_details.assert_called_once_with(OTHER_ORDER_ID)
    assert messages[-2:] == [RESUME_MESSAGES[ADDRESS], "Could you please share delivery address ?"]
    assert conversation.current_chat_bot_state.change_delivery_address.order_id == ORDER_ID


def test_several_waiting_flows_pick_up_one_after_another():
    conversation = make_conversation()
    message = "%s is running late and my cashback for it is missing. Change its address to %s" % (ORDER_ID, NEW_ADDRESS)

    messages = run_turn(conversation, llm_state(ADDRESS, [TRACK, CASHBACK, ADDRESS], global_order_id=ORDER_ID,
                                                change_delivery_address={"order_id": ORDER_ID, "new_address": NEW_ADDRESS}),
                        message)

    conversation.get_delivery_delay_details.assert_called_once_with(ORDER_ID)
    conversation.get_cashback_details.assert_called_once_with(ORDER_ID)
    assert RESUME_MESSAGES[TRACK] in messages and RESUME_MESSAGES[CASHBACK] in messages
    assert conversation.current_chat_bot_state.active_intents == []


def test_flow_the_customer_never_asked_for_does_not_start():
    # The LLM can list a flow nobody mentioned
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(ADDRESS, [CASHBACK, ADDRESS], change_delivery_address={
        "order_id": ORDER_ID, "new_address": NEW_ADDRESS}), "Change the address of %s to %s" % (ORDER_ID, NEW_ADDRESS))

    assert messages[-1] == "Your address has been updated."
    conversation.get_cashback_details.assert_not_called()


def test_follow_up_on_a_finished_flow_does_not_restart_a_waiting_one():
    prior = {"primary_focus_intent": ADDRESS, "active_intents": [PROMO], "global_order_id": ORDER_ID,
             "promo_code_errors": {"status": "COLLECTING_SLOTS"},
             "change_delivery_address": {"status": "COMPLETED", "order_id": ORDER_ID, "new_address": NEW_ADDRESS}}
    conversation = make_conversation(prior, [("User", "Change %s to %s" % (ORDER_ID, NEW_ADDRESS))])

    messages = run_turn(conversation, llm_state(ADDRESS, [PROMO]), "Is the address right?")

    assert len(messages) == 1 and "already updated" in messages[0]


def test_failed_flow_does_not_pick_up_again():
    prior = {"primary_focus_intent": PROMO, "active_intents": [TRACK, PROMO], "blocked_intents": [TRACK],
             "track_delivery_delay": {"status": "FAILED", "order_id": ORDER_ID, "delivery_status": "NOT_FOUND"}}
    conversation = make_conversation(prior, [("User", "Where is %s?" % ORDER_ID)])

    messages = run_turn(conversation, llm_state(PROMO, [TRACK, PROMO], promo_code_errors={"promo_code": "SUMMER20"}),
                        "My code SUMMER20 fails")

    assert messages[-1] == "Your code SUMMER20 is valid and can be applied to your cart"
    conversation.get_delivery_delay_details.assert_not_called()


def test_flow_the_llm_left_out_of_active_intents_still_picks_up_again():
    # The conversation from the bug report, with the LLM listing no active intents on the first turn
    conversation = make_conversation()
    messages = run_turn(conversation, llm_state(CASHBACK, []), "I have not received the cashback for one of my orders")
    assert messages == [ASK_CASHBACK_ORDER]
    assert conversation.current_chat_bot_state.active_intents == [CASHBACK]

    messages = run_turn(conversation, llm_state(ADDRESS, [ADDRESS]),
                        "Before that, could you please change the delivery address for my last order ?")
    assert messages == ["Could you please share order id and delivery address ?"]

    address = "Cannaught Palace, Delhi - 100002"
    messages = run_turn(conversation, llm_state(ADDRESS, [ADDRESS]),
                        "Order id is ORD-5555568 and address is %s" % address)

    conversation.update_delivery_address.assert_called_once_with(order_id="ORD-5555568", new_address=address)
    conversation.get_cashback_details.assert_not_called()
    assert messages[-3:] == ["Your address has been updated.", RESUME_MESSAGES[CASHBACK], ASK_CASHBACK_ORDER]


def test_finished_flow_is_not_added_back_to_active_intents():
    conversation = make_conversation()

    run_turn(conversation, llm_state(CASHBACK, []), "My cashback for %s is missing" % ORDER_ID)

    conversation.get_cashback_details.assert_called_once_with(ORDER_ID)
    assert conversation.current_chat_bot_state.active_intents == []


def test_flow_the_llm_marks_blocked_still_picks_up_again():
    # The conversation from the bug report: the LLM put the cashback flow in blocked_intents after "before that"
    conversation = make_conversation()
    run_turn(conversation, llm_state(CASHBACK, [CASHBACK]), "I have not received the cashback for one of my orders")
    run_turn(conversation, llm_state(ADDRESS, [CASHBACK, ADDRESS], blocked_intents=[CASHBACK]),
             "Before that, could you please change the delivery address for my last order ?")
    assert conversation.current_chat_bot_state.blocked_intents == []

    address = "Cannaught Palace, Delhi - 100003"
    messages = run_turn(conversation, llm_state(ADDRESS, [CASHBACK, ADDRESS], blocked_intents=[CASHBACK]),
                        "Order id is ORD-5555569 and address is %s" % address)

    assert messages[-3:] == ["Your address has been updated.", RESUME_MESSAGES[CASHBACK], ASK_CASHBACK_ORDER]


def test_llm_cannot_unblock_a_failed_flow():
    prior = {"primary_focus_intent": TRACK, "blocked_intents": [TRACK],
             "track_delivery_delay": {"status": "FAILED", "order_id": ORDER_ID, "delivery_status": "NOT_FOUND"}}
    conversation = make_conversation(prior, [("User", "Where is %s?" % ORDER_ID)])

    run_turn(conversation, llm_state(PROMO, [PROMO], blocked_intents=[]), "My promo code fails")

    assert conversation.current_chat_bot_state.blocked_intents == [TRACK]
