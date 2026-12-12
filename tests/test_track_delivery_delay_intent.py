import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import ChatBotConversation, invalid_order_id_message
from chatbot.data_model import ChatBotState, TaskStatus, TrackDeliveryDelaySlots

INTENT = "TRACK_DELIVERY_DELAY"
ADDRESS_INTENT = "CHANGE_DELIVERY_ADDRESS"
ORDER_ID = "ORD-1000001"
OTHER_ORDER_ID = "ORD-2000002"
ADDRESS = "12 MG Road, Pune 411001"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("chatbot.chatbot_conversation.time.sleep", lambda _: None)


def details(delivery_status="DELAYED", **overrides):
    return {"delivery_status": delivery_status, "delay_reason": "of bad weather", "revised_eta": "2026-12-20",
            "delivered_on": None, **overrides}


def make_conversation(prior=None, backend=None):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = []
    conversation.current_chat_bot_state = prior or ChatBotState()
    conversation.get_cashback_details = MagicMock()
    conversation.get_delivery_delay_details = MagicMock(return_value=backend or details())
    conversation.is_eligibile_for_address_change = MagicMock(return_value=(True, None))
    conversation.update_delivery_address = MagicMock(return_value=True)
    return conversation


def llm_state(status="NOT_STARTED", order_id=None, global_order_id=None, focus=INTENT, active_intents=(INTENT,)):
    return ChatBotState.model_validate({
        "active_intents": list(active_intents),
        "primary_focus_intent": focus,
        "global_order_id": global_order_id,
        "track_delivery_delay": {"status": status, "order_id": order_id},
    })


def correct(conversation, state, user_message="Where is my order?"):
    # update_chat_bot_state() records the message before validate_and_correct() runs
    conversation.conversation_history.append(("User", user_message))
    conversation.validate_and_correct("user", "conv", state, user_message)
    return conversation.current_chat_bot_state


def respond(conversation):
    async def collect():
        return [json.loads(event) async for event in conversation.generate_responses("user", "conv")]

    events = asyncio.run(collect())
    assert events[-1]["event"] == "message-complete"
    return [event["data"]["message"] for event in events[:-1]]


# --- Data model ---

def test_slots_start_empty():
    slots = TrackDeliveryDelaySlots()

    assert slots.status == TaskStatus.NOT_STARTED
    assert slots.order_id is None
    assert slots.delivery_status is None
    assert slots.delay_reason is None
    assert slots.revised_eta is None
    assert slots.delivered_on is None
    assert ChatBotState().track_delivery_delay == slots


def test_llm_output_is_parsed_into_the_slots():
    state = llm_state(status="COLLECTING_SLOTS", order_id=ORDER_ID)

    assert state.track_delivery_delay.status == TaskStatus.COLLECTING_SLOTS
    assert state.track_delivery_delay.order_id == ORDER_ID


def test_invalid_status_is_rejected():
    with pytest.raises(ValueError):
        TrackDeliveryDelaySlots(status="SOMETHING_ELSE")


# --- Focus handling ---

def test_intent_is_kept_as_the_focus():
    assert correct(make_conversation(), llm_state()).primary_focus_intent == INTENT


def test_intent_stays_active_until_it_finishes():
    assert correct(make_conversation(), llm_state()).active_intents == [INTENT]


def test_message_with_no_intent_stays_on_this_intent():
    prior = ChatBotState(primary_focus_intent=INTENT)

    state = correct(make_conversation(prior), llm_state(focus=None, active_intents=[]), "ok")

    assert state.primary_focus_intent == INTENT


def test_unknown_focus_falls_back_to_the_active_intent():
    assert correct(make_conversation(), llm_state(focus=ORDER_ID)).primary_focus_intent == INTENT


def test_unknown_focus_falls_back_to_the_previous_focus():
    prior = ChatBotState(primary_focus_intent=INTENT)

    state = correct(make_conversation(prior), llm_state(focus=ORDER_ID, active_intents=[]))

    assert state.primary_focus_intent == INTENT


def test_corrected_state_is_saved():
    conversation = make_conversation()

    state = correct(conversation, llm_state())

    conversation.relational_database.update_chat_bot_state.assert_called_once_with("user", "conv", state)


# --- Working alongside the other intents ---

def test_focus_on_this_intent_does_not_call_other_backends():
    conversation = make_conversation()
    correct(conversation, llm_state(order_id=ORDER_ID, global_order_id=ORDER_ID), "Where is %s?" % ORDER_ID)

    respond(conversation)

    conversation.get_cashback_details.assert_not_called()
    conversation.is_eligibile_for_address_change.assert_not_called()
    conversation.update_delivery_address.assert_not_called()


def test_finished_address_change_survives_a_turn_on_this_intent():
    prior = ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": ADDRESS_INTENT,
        "change_delivery_address": {"status": "COMPLETED", "order_id": ORDER_ID, "new_address": ADDRESS},
    })

    state = correct(make_conversation(prior), llm_state())

    assert state.change_delivery_address.status == TaskStatus.COMPLETED
    assert state.change_delivery_address.new_address == ADDRESS


def address_and_delay_turn(conversation, active_intents=(INTENT, ADDRESS_INTENT), order_id=ORDER_ID, new_address=ADDRESS):
    # "order X is late, change the address to Y": the prompt makes the address change the focus
    message = "%s is running late. Change the delivery address to %s" % (order_id or "My order", new_address)
    state = llm_state(focus=ADDRESS_INTENT, active_intents=active_intents, global_order_id=order_id)
    state.change_delivery_address.order_id = order_id
    state.change_delivery_address.new_address = new_address
    correct(conversation, state, message)
    return respond(conversation)


def test_delay_is_answered_after_the_address_change_in_the_same_message():
    conversation = make_conversation()

    messages = address_and_delay_turn(conversation)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=ADDRESS)
    conversation.get_delivery_delay_details.assert_called_once_with(ORDER_ID)
    assert "has been updated" in " ".join(messages)
    assert "delayed because of bad weather" in messages[-1]
    state = conversation.current_chat_bot_state
    assert state.primary_focus_intent == INTENT
    assert state.track_delivery_delay.status == TaskStatus.COMPLETED
    assert state.active_intents == []


def test_delay_is_answered_after_an_ineligible_address_change():
    conversation = make_conversation()
    conversation.is_eligibile_for_address_change = MagicMock(return_value=(False, "it has shipped"))

    messages = address_and_delay_turn(conversation)

    assert "not eligible" in " ".join(messages)
    assert "delayed because" in messages[-1]


def test_plain_address_change_does_not_check_the_delay():
    conversation = make_conversation()

    messages = address_and_delay_turn(conversation, active_intents=[ADDRESS_INTENT])

    conversation.get_delivery_delay_details.assert_not_called()
    assert "delayed" not in " ".join(messages)


def test_delay_waits_while_the_address_change_is_still_collecting():
    conversation = make_conversation()

    messages = address_and_delay_turn(conversation, order_id=None)

    conversation.get_delivery_delay_details.assert_not_called()
    assert messages == ["Could you please share order id ?"]
    assert INTENT in conversation.current_chat_bot_state.active_intents


def test_follow_up_on_a_finished_address_change_does_not_start_a_delay_check():
    prior = ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": ADDRESS_INTENT,
        "change_delivery_address": {"status": "COMPLETED", "order_id": ORDER_ID, "new_address": ADDRESS},
    })
    conversation = make_conversation(prior)
    correct(conversation, llm_state(focus=ADDRESS_INTENT, active_intents=[INTENT, ADDRESS_INTENT]), "Thanks")

    messages = respond(conversation)

    conversation.get_delivery_delay_details.assert_not_called()
    assert len(messages) == 1 and "already updated" in messages[0]


def test_turn_about_another_intent_cannot_mark_the_delay_finished():
    state = correct(make_conversation(), llm_state(status="COMPLETED", focus=ADDRESS_INTENT, active_intents=[ADDRESS_INTENT]),
                    "Change my address")

    assert state.track_delivery_delay.status != TaskStatus.COMPLETED


def test_finished_delay_survives_a_turn_about_another_intent():
    prior = ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": INTENT,
        "track_delivery_delay": {"status": "COMPLETED", "order_id": ORDER_ID, "delivery_status": "DELAYED"},
    })

    state = correct(make_conversation(prior), llm_state(focus=ADDRESS_INTENT, active_intents=[ADDRESS_INTENT]),
                    "Change my address")

    assert state.track_delivery_delay.status == TaskStatus.COMPLETED
    assert state.track_delivery_delay.delivery_status == "DELAYED"


# --- Status and order id: what the LLM returns is not taken on trust ---

def test_status_moves_to_collecting_without_an_order_id():
    state = correct(make_conversation(), llm_state())

    assert state.track_delivery_delay.status == TaskStatus.COLLECTING_SLOTS


def test_status_moves_to_checking_with_an_order_id():
    state = correct(make_conversation(), llm_state(order_id=ORDER_ID), "Where is %s?" % ORDER_ID)

    assert state.track_delivery_delay.status == TaskStatus.CHECKING_WITH_BACKEND
    assert state.global_order_id == ORDER_ID


def test_global_order_id_satisfies_the_order_id_slot():
    conversation = make_conversation()
    conversation.conversation_history.append(("User", "Change the address of %s" % ORDER_ID))

    state = correct(conversation, llm_state(global_order_id=ORDER_ID), "It is also running late")

    assert state.track_delivery_delay.order_id == ORDER_ID


def test_order_id_is_read_from_the_message_when_the_llm_misses_it():
    state = correct(make_conversation(), llm_state(), "Where is ord-1000001?")

    assert state.track_delivery_delay.order_id == ORDER_ID


def test_order_id_the_customer_never_typed_is_rejected():
    state = correct(make_conversation(), llm_state(order_id=ORDER_ID, global_order_id=ORDER_ID), "Where is my order?")

    assert state.track_delivery_delay.order_id is None
    assert state.track_delivery_delay.status == TaskStatus.COLLECTING_SLOTS


def test_malformed_order_id_is_rejected():
    conversation = make_conversation()
    correct(conversation, llm_state(order_id="ORD-77"), "Where is ORD-77?")

    assert respond(conversation) == [invalid_order_id_message(["ORD-77"])]
    conversation.get_delivery_delay_details.assert_not_called()


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED", "CHECKING_WITH_BACKEND", "READY_FOR_EXECUTION"])
def test_llm_status_on_a_new_request_is_ignored(status):
    conversation = make_conversation()
    correct(conversation, llm_state(status=status))

    assert "share the order id" in respond(conversation)[0]
    conversation.get_delivery_delay_details.assert_not_called()


def test_backend_details_invented_by_the_llm_are_discarded():
    state = llm_state()
    state.track_delivery_delay.delay_reason = "aliens"
    state.track_delivery_delay.revised_eta = "2099-01-01"

    corrected = correct(make_conversation(), state)

    assert corrected.track_delivery_delay.delay_reason is None
    assert corrected.track_delivery_delay.revised_eta is None


# --- Backend outcomes ---

@pytest.mark.parametrize("backend,expected,final_status", [
    (details("DELAYED"), "Your order ORD-1000001 is delayed because of bad weather. It should now arrive by 2026-12-20.", TaskStatus.COMPLETED),
    (details("ON_TIME", delay_reason=None), "Your order ORD-1000001 is on time and should arrive by 2026-12-20.", TaskStatus.COMPLETED),
    (details("DELIVERED", delay_reason=None, delivered_on="2026-12-01"), "Our records show that order ORD-1000001 was delivered on 2026-12-01.", TaskStatus.COMPLETED),
    (details("NOT_FOUND", delay_reason=None, revised_eta=None), "I couldn't find delivery details for order ORD-1000001. Please check the order id.", TaskStatus.FAILED),
    (details("SOMETHING_NEW"), "I couldn't find delivery details for order ORD-1000001. Please check the order id.", TaskStatus.FAILED),
])
def test_backend_outcomes(backend, expected, final_status):
    conversation = make_conversation(backend=backend)
    correct(conversation, llm_state(), "Where is %s?" % ORDER_ID)

    messages = respond(conversation)

    assert messages == ["I'm checking the delivery details for order %s ..." % ORDER_ID, expected]
    conversation.get_delivery_delay_details.assert_called_once_with(ORDER_ID)
    state = conversation.current_chat_bot_state
    assert state.track_delivery_delay.status == final_status
    assert INTENT not in state.active_intents
    assert (INTENT in state.blocked_intents) == (final_status == TaskStatus.FAILED)


def test_replies_are_recorded_in_history_and_database():
    conversation = make_conversation()
    correct(conversation, llm_state(), "Where is %s?" % ORDER_ID)

    messages = respond(conversation)

    assert conversation.conversation_history[1:] == [("System", message) for message in messages]
    assert conversation.relational_database.add_message.call_count == len(messages)


def test_finishing_when_the_llm_omitted_the_active_intent():
    conversation = make_conversation()
    correct(conversation, llm_state(active_intents=[]), "Where is %s?" % ORDER_ID)

    assert respond(conversation)
    assert conversation.current_chat_bot_state.track_delivery_delay.status == TaskStatus.COMPLETED


def test_asks_then_answers_over_two_turns():
    conversation = make_conversation()
    correct(conversation, llm_state())
    assert "share the order id" in respond(conversation)[0]

    correct(conversation, llm_state(status="COLLECTING_SLOTS"), "It is %s" % ORDER_ID)

    assert "delayed because" in respond(conversation)[-1]
    conversation.get_delivery_delay_details.assert_called_once_with(ORDER_ID)


# --- Follow-ups after a finished request ---

def finished_prior(status="COMPLETED", delivery_status="DELAYED"):
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    return ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": INTENT,
        "global_order_id": ORDER_ID,
        "blocked_intents": [INTENT] if status == "FAILED" else [],
        "track_delivery_delay": {"status": status, "order_id": ORDER_ID, "delivery_status": delivery_status,
                                 "delay_reason": "of bad weather", "revised_eta": "2026-12-20"},
    })


@pytest.mark.parametrize("llm_status", ["COMPLETED", "CHECKING_WITH_BACKEND", "NOT_STARTED"])
@pytest.mark.parametrize("message", ["Thanks", ORDER_ID])
def test_follow_up_on_the_same_order_repeats_the_result_without_a_new_lookup(llm_status, message):
    conversation = make_conversation(finished_prior())
    correct(conversation, llm_state(status=llm_status, order_id=ORDER_ID), message)

    messages = respond(conversation)

    assert len(messages) == 1 and "delayed because of bad weather" in messages[0]
    conversation.get_delivery_delay_details.assert_not_called()
    assert INTENT not in conversation.current_chat_bot_state.active_intents


def test_follow_up_where_llm_drops_the_focus_still_gets_a_reply():
    conversation = make_conversation(finished_prior())
    correct(conversation, llm_state(focus=None, active_intents=[]), "Thanks")

    assert "delayed because" in respond(conversation)[0]


def test_different_order_starts_a_new_lookup_and_clears_the_old_result():
    conversation = make_conversation(finished_prior(status="FAILED", delivery_status="NOT_FOUND"), backend=details("ON_TIME", delay_reason=None))
    correct(conversation, llm_state(status="FAILED", order_id=ORDER_ID, global_order_id=ORDER_ID), "What about %s?" % OTHER_ORDER_ID)

    messages = respond(conversation)

    conversation.get_delivery_delay_details.assert_called_once_with(OTHER_ORDER_ID)
    assert "on time" in messages[-1]
    state = conversation.current_chat_bot_state
    assert state.track_delivery_delay.order_id == OTHER_ORDER_ID
    assert state.track_delivery_delay.delay_reason is None
    assert state.global_order_id == OTHER_ORDER_ID
    assert INTENT not in state.blocked_intents
