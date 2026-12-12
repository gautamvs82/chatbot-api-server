from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import ChatBotConversation, find_mentioned_intents
from chatbot.data_model import ChatBotState, TaskStatus

ADDRESS = "CHANGE_DELIVERY_ADDRESS"
CASHBACK = "CASHBACK_NOT_RECEIVED"
PROMO = "PROMO_CODE_ERRORS"
TRACK = "TRACK_DELIVERY_DELAY"
ORDER_ID = "ORD-1000001"


def route(llm_focus, user_message, prior_focus=None, prior_slots=None, llm_slots=None):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = [("User", user_message)]
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    conversation.current_chat_bot_state = ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": prior_focus,
        "active_intents": [prior_focus] if prior_focus else [],
        **(prior_slots or {}),
    })
    updated = ChatBotState.model_validate({
        "primary_focus_intent": llm_focus,
        "active_intents": [llm_focus] if llm_focus else [],
        **(llm_slots or {}),
    })
    conversation.validate_and_correct("user", "conv", updated, user_message)
    return conversation.current_chat_bot_state


@pytest.mark.parametrize("text,expected", [
    ("Change the delivery address of my order", [ADDRESS]),
    ("Please deliver order ORD-1000025 to 44 Station Road, Kochi instead", [ADDRESS]),
    ("I did not get my cashback", [CASHBACK]),
    ("My cash back is missing", [CASHBACK]),
    ("cash-back please", [CASHBACK]),
    ("You promised money back and it never hit my wallet", [CASHBACK]),
    ("My promo code SUMMER20 is not working", [PROMO]),
    ("This coupon fails", [PROMO]),
    ("My discount isn't working", [PROMO]),
    ("My order is running late", [TRACK]),
    ("My delivery is late, where is my package?", [TRACK]),
    ("Why is package ORD-1000034 taking so long to reach me?", [TRACK]),
    ("My parcel still hasn't shown up", [TRACK]),
    ("Why has my order not arrived yet?", [TRACK]),
    ("Hi, order X is running late. Can I change the delivery address?", [ADDRESS, TRACK]),
    ("Where is the cashback for my order?", [CASHBACK]),
    ("The delay in my promo code is annoying", [PROMO]),
    ("Change the address and also my cashback is missing", [ADDRESS, CASHBACK]),
    ("Thanks", []),
    ("Okay, when will it come?", []),
    ("It is ORD-1234567", []),
    ("Actually change it to 7 Lake View, Goa 403001", []),
    ("5 Late Road, Goa", []),
    ("Chocolate cake", []),
    ("I'm a promoter", []),
    ("", []),
    (None, []),
])
def test_find_mentioned_intents(text, expected):
    assert find_mentioned_intents(text) == expected


# --- The misrouting seen with the real model ---

@pytest.mark.parametrize("message", ["Thanks", "Okay", "Actually change it to 7 Lake View, Goa 403001"])
def test_message_mentioning_no_flow_cannot_move_address_to_promo(message):
    state = route(PROMO, message, prior_focus=ADDRESS)

    assert state.primary_focus_intent == ADDRESS
    assert PROMO not in state.active_intents


@pytest.mark.parametrize("prior_focus", [ADDRESS, CASHBACK, None])
def test_cashback_message_goes_to_cashback_whatever_the_llm_picks(prior_focus):
    state = route(ADDRESS, "Please check cashback for ORD-1000004 instead", prior_focus=prior_focus)

    assert state.primary_focus_intent == CASHBACK
    assert CASHBACK in state.active_intents
    assert state.cashback_not_received.order_id == "ORD-1000004"


# --- Each case of the rule ---

@pytest.mark.parametrize("llm_focus,message,expected", [
    (TRACK, "Change my address to 5 Park Street", ADDRESS),
    (ADDRESS, "My promo code is broken", PROMO),
    (PROMO, "My order is running late", TRACK),
    (None, "My order is running late", TRACK),
])
def test_one_mentioned_flow_overrides_the_llm(llm_focus, message, expected):
    assert route(llm_focus, message).primary_focus_intent == expected


@pytest.mark.parametrize("llm_focus,prior_focus,expected", [
    (ADDRESS, None, ADDRESS),
    (CASHBACK, ADDRESS, CASHBACK),
    (PROMO, CASHBACK, CASHBACK),
    (PROMO, None, ADDRESS),
])
def test_several_mentioned_flows_prefer_the_llm_then_the_current_then_priority(llm_focus, prior_focus, expected):
    state = route(llm_focus, "Change the address and also my cashback is missing", prior_focus=prior_focus)

    assert state.primary_focus_intent == expected


def test_first_message_mentioning_no_flow_trusts_the_llm():
    assert route(PROMO, "SUMMER20 fails").primary_focus_intent == PROMO


def test_no_flow_mentioned_and_no_llm_focus_stays_without_focus():
    assert route(None, "Hello").primary_focus_intent is None


def test_message_about_the_current_flow_keeps_it():
    assert route(CASHBACK, "Cashback please", prior_focus=CASHBACK).primary_focus_intent == CASHBACK


def test_street_name_does_not_move_address_collection_to_delay():
    state = route(ADDRESS, "5 Late Road, Goa", prior_focus=ADDRESS)

    assert state.primary_focus_intent == ADDRESS


def test_invalid_llm_focus_is_still_corrected_before_routing():
    assert route(ORDER_ID, "Thanks", prior_focus=TRACK).primary_focus_intent == TRACK


# --- A rejected flow keeps its previous state ---

def test_rejected_flow_keeps_its_slots():
    state = route(ADDRESS, "Please check cashback for %s instead" % ORDER_ID,
                  llm_slots={"change_delivery_address": {"status": "CHECKING_WITH_BACKEND", "order_id": ORDER_ID}})

    assert state.change_delivery_address.status == TaskStatus.NOT_STARTED
    assert state.change_delivery_address.order_id is None


def test_rejected_promo_flow_keeps_its_slots():
    state = route(PROMO, "Thanks", prior_focus=ADDRESS, llm_slots={"promo_code_errors": {"status": "COLLECTING_SLOTS", "promo_code": "X"}})

    assert state.promo_code_errors.status == TaskStatus.NOT_STARTED
    assert state.promo_code_errors.promo_code is None


def test_intent_active_before_the_turn_stays_active_when_rejected():
    conversation_state = route(PROMO, "Thanks", prior_focus=PROMO)
    assert PROMO in conversation_state.active_intents

    # Rejecting the LLM's pick doesn't drop an intent that was already pending
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = []
    conversation.current_chat_bot_state = ChatBotState(primary_focus_intent=ADDRESS, active_intents=[ADDRESS, TRACK])
    updated = ChatBotState(primary_focus_intent=TRACK, active_intents=[ADDRESS, TRACK])

    conversation.validate_and_correct("user", "conv", updated, "Okay")

    assert conversation.current_chat_bot_state.primary_focus_intent == ADDRESS
    assert TRACK in conversation.current_chat_bot_state.active_intents


def test_finished_address_change_is_not_repeated_after_a_rejected_route():
    finished = {"status": "COMPLETED", "order_id": ORDER_ID, "new_address": "12 MG Road, Pune 411001"}

    state = route(PROMO, "Thanks", prior_focus=ADDRESS, prior_slots={"change_delivery_address": finished},
                  llm_slots={"change_delivery_address": {"status": "CHECKING_WITH_BACKEND", "order_id": ORDER_ID}})

    assert state.change_delivery_address.status == TaskStatus.COMPLETED
