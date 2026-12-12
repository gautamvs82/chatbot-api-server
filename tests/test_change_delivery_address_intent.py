import asyncio
import json
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import ChatBotConversation
from chatbot.data_model import ChatBotState, TaskStatus

INTENT = "CHANGE_DELIVERY_ADDRESS"
ORDER_ID = "ORD-1000001"
OTHER_ORDER_ID = "ORD-2000002"
ADDRESS = "12 MG Road, Pune 411001"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("chatbot.chatbot_conversation.time.sleep", lambda _: None)


def make_conversation(prior=None, eligible=(True, None), update_succeeds=True):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = []
    conversation.current_chat_bot_state = prior or ChatBotState()
    conversation.is_eligibile_for_address_change = MagicMock(return_value=eligible)
    conversation.update_delivery_address = MagicMock(return_value=update_succeeds)
    return conversation


def llm_state(status="NOT_STARTED", order_id=None, new_address=None, global_order_id=None,
              focus=INTENT, active_intents=(INTENT,)):
    return ChatBotState.model_validate({
        "active_intents": list(active_intents),
        "primary_focus_intent": focus,
        "global_order_id": global_order_id,
        "change_delivery_address": {"status": status, "order_id": order_id, "new_address": new_address},
    })


def correct(conversation, state, user_message=None):
    # By default the customer typed exactly what the LLM extracted
    slots = state.change_delivery_address
    user_message = user_message or " ".join(filter(None, ["please change", slots.order_id, slots.new_address]))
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


def run_turn(conversation, state, user_message=None):
    correct(conversation, state, user_message)
    return respond(conversation)


# --- validate_and_correct ---

@pytest.mark.parametrize("order_id,new_address,expected", [
    (None, None, TaskStatus.COLLECTING_SLOTS),
    (ORDER_ID, None, TaskStatus.COLLECTING_SLOTS),
    (None, ADDRESS, TaskStatus.COLLECTING_SLOTS),
    (ORDER_ID, ADDRESS, TaskStatus.CHECKING_WITH_BACKEND),
])
@pytest.mark.parametrize("llm_status", ["NOT_STARTED", "COLLECTING_SLOTS"])
def test_status_follows_the_collected_slots(llm_status, order_id, new_address, expected):
    state = correct(make_conversation(), llm_state(status=llm_status, order_id=order_id, new_address=new_address))

    assert state.change_delivery_address.status == expected


def test_corrected_state_is_saved():
    conversation = make_conversation()

    state = correct(conversation, llm_state())

    conversation.relational_database.update_chat_bot_state.assert_called_once_with("user", "conv", state)


def test_correction_only_applies_to_the_focused_intent():
    state = correct(make_conversation(), llm_state(order_id=ORDER_ID, new_address=ADDRESS,
                                                   focus="PROMO_CODE_ERRORS", active_intents=["PROMO_CODE_ERRORS"]))

    assert state.change_delivery_address.status == TaskStatus.NOT_STARTED


def test_unknown_focus_falls_back_to_this_intent():
    prior = ChatBotState(primary_focus_intent=INTENT)

    state = correct(make_conversation(prior), llm_state(focus=ORDER_ID, active_intents=[]))

    assert state.primary_focus_intent == INTENT


# --- asking for missing slots ---

@pytest.mark.parametrize("order_id,new_address,question", [
    (None, None, "Could you please share order id and delivery address ?"),
    (ORDER_ID, None, "Could you please share delivery address ?"),
    (None, ADDRESS, "Could you please share order id ?"),
])
def test_asks_only_for_the_missing_slots(order_id, new_address, question):
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(order_id=order_id, new_address=new_address))

    assert messages == [question]
    conversation.is_eligibile_for_address_change.assert_not_called()
    conversation.update_delivery_address.assert_not_called()
    assert conversation.current_chat_bot_state.change_delivery_address.status == TaskStatus.COLLECTING_SLOTS


# --- eligible order ---

def test_eligible_order_gets_its_address_updated():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS))

    assert messages == ["I'm checking with the backend ...",
                        "Your order is eligible for the address change.",
                        "Updating the delivery address...",
                        "Your address has been updated."]
    conversation.is_eligibile_for_address_change.assert_called_once_with(ORDER_ID)
    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=ADDRESS)
    state = conversation.current_chat_bot_state
    assert state.change_delivery_address.status == TaskStatus.COMPLETED
    assert state.change_delivery_address.is_address_eligible_for_change is True
    assert INTENT not in state.active_intents
    assert INTENT not in state.blocked_intents


def test_replies_are_recorded_in_history_and_database():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS))

    assert conversation.conversation_history[1:] == [("System", message) for message in messages]
    assert conversation.relational_database.add_message.call_count == len(messages)


def test_collecting_over_two_turns_then_updates():
    conversation = make_conversation()

    assert run_turn(conversation, llm_state(order_id=ORDER_ID)) == ["Could you please share delivery address ?"]
    messages = run_turn(conversation, llm_state(status="COLLECTING_SLOTS", order_id=ORDER_ID, new_address=ADDRESS))

    assert messages[-1] == "Your address has been updated."
    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=ADDRESS)


def test_update_error_is_reported_to_the_customer():
    conversation = make_conversation(update_succeeds=False)

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS))

    assert messages[-1] == "Your address update encountered an error. Backend team is looking into it..."
    assert "Your address has been updated." not in messages


# --- ineligible order ---

def test_ineligible_order_is_refused_and_blocked():
    conversation = make_conversation(eligible=(False, "the package is out for delivery"))

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS))

    assert messages == ["I'm checking with the backend ...",
                        "Your order is not eligible for the address change as the package is out for delivery."]
    conversation.update_delivery_address.assert_not_called()
    state = conversation.current_chat_bot_state
    assert state.change_delivery_address.status == TaskStatus.FAILED
    assert state.change_delivery_address.is_address_eligible_for_change is False
    assert INTENT not in state.active_intents
    assert INTENT in state.blocked_intents


def test_failed_update_is_recorded_as_failed():
    conversation = make_conversation(update_succeeds=False)

    run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS))

    state = conversation.current_chat_bot_state
    assert state.change_delivery_address.status == TaskStatus.FAILED
    assert INTENT in state.blocked_intents
    assert INTENT not in state.active_intents


def test_final_status_is_saved_before_the_result_is_sent():
    conversation = make_conversation()
    saved_statuses = []
    conversation.relational_database.update_chat_bot_state.side_effect = lambda _user, _conv, state: \
        saved_statuses.append(state.change_delivery_address.status) or True
    conversation.relational_database.add_message.side_effect = lambda _user, _conv, data: \
        saved_statuses.append(data["message"])

    run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS))

    assert saved_statuses[-2:] == [TaskStatus.COMPLETED, "Your address has been updated."]


# --- What the LLM returns is not taken on trust ---

def test_global_order_id_satisfies_the_order_id_slot():
    conversation = make_conversation()
    conversation.conversation_history.append(("User", "cashback missing for %s" % ORDER_ID))

    run_turn(conversation, llm_state(new_address=ADDRESS, global_order_id=ORDER_ID), "Change that order to %s" % ADDRESS)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=ADDRESS)


def test_order_id_is_read_from_the_message_when_the_llm_misses_it():
    conversation = make_conversation()

    run_turn(conversation, llm_state(new_address=ADDRESS), "Change ord-1000001 to %s" % ADDRESS)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=ADDRESS)


@pytest.mark.parametrize("message", ["Please change my address", "Change ORD-123 to %s" % ADDRESS])
def test_order_id_the_customer_did_not_type_correctly_is_rejected(message):
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS), message)

    assert "order id" in messages[0]
    conversation.update_delivery_address.assert_not_called()


def test_address_the_customer_never_typed_is_rejected():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address="100 Main St, 10001"),
                        "Change the address of %s" % ORDER_ID)

    assert messages == ["Could you please share delivery address ?"]
    conversation.update_delivery_address.assert_not_called()


def test_address_formatting_differences_are_accepted():
    conversation = make_conversation()

    run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS),
             "Change %s to 12 mg road pune 411001" % ORDER_ID)

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address=ADDRESS)


def test_no_backend_call_when_llm_claims_checking_without_slots():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(status="CHECKING_WITH_BACKEND"), "Change my address")

    assert messages == ["Could you please share order id and delivery address ?"]
    conversation.is_eligibile_for_address_change.assert_not_called()
    conversation.update_delivery_address.assert_not_called()


@pytest.mark.parametrize("eligible", [(True, None), (False, "it has shipped")])
def test_finishing_when_the_llm_omitted_the_active_intent(eligible):
    conversation = make_conversation(eligible=eligible)

    messages = run_turn(conversation, llm_state(order_id=ORDER_ID, new_address=ADDRESS, active_intents=[]))

    assert messages
    assert conversation.current_chat_bot_state.change_delivery_address.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED", "READY_FOR_EXECUTION"])
def test_llm_status_on_a_new_request_is_ignored(status):
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(status=status), "Change my address")

    assert messages == ["Could you please share order id and delivery address ?"]


# --- Follow-ups after a finished request ---

def finished_prior(status="COMPLETED", eligible=True):
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    return ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": INTENT,
        "global_order_id": ORDER_ID,
        "blocked_intents": [INTENT] if status == "FAILED" else [],
        "change_delivery_address": {"status": status, "order_id": ORDER_ID, "new_address": ADDRESS,
                                    "is_address_eligible_for_change": eligible},
    })


@pytest.mark.parametrize("llm_status", ["CHECKING_WITH_BACKEND", "READY_FOR_EXECUTION", "COMPLETED", "NOT_STARTED"])
@pytest.mark.parametrize("message", ["Thanks", ORDER_ID, "Yes %s %s" % (ORDER_ID, ADDRESS)])
def test_follow_up_does_not_repeat_a_completed_update(llm_status, message):
    conversation = make_conversation(finished_prior())

    messages = run_turn(conversation, llm_state(status=llm_status, order_id=ORDER_ID, new_address=ADDRESS), message)

    assert len(messages) == 1 and "already updated to %s" % ADDRESS in messages[0]
    conversation.update_delivery_address.assert_not_called()
    assert INTENT not in conversation.current_chat_bot_state.active_intents


def test_new_address_the_llm_missed_is_still_used():
    # The LLM keeps the old address, but the customer typed a new one
    conversation = make_conversation(finished_prior())

    run_turn(conversation, llm_state(status="COMPLETED", order_id=ORDER_ID, new_address=ADDRESS),
             "Please update the address to 7 Lake View, Goa 403001")

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address="7 Lake View, Goa 403001")


def test_completed_follow_up_explains_how_to_change_it_again():
    conversation = make_conversation(finished_prior())

    messages = run_turn(conversation, llm_state(status="COMPLETED", order_id=ORDER_ID, new_address=ADDRESS),
                        "Can I change the address again?")

    assert "please reply with just the new address" in messages[0]
    conversation.update_delivery_address.assert_not_called()


def test_follow_up_where_llm_drops_the_focus_still_gets_a_reply():
    conversation = make_conversation(finished_prior())

    messages = run_turn(conversation, llm_state(focus=None, active_intents=[]), "Thanks")

    assert len(messages) == 1 and "already updated" in messages[0]
    conversation.update_delivery_address.assert_not_called()


@pytest.mark.parametrize("eligible,expected", [(False, "not eligible"), (True, "encountered an error")])
def test_follow_up_after_a_failure_explains_it(eligible, expected):
    conversation = make_conversation(finished_prior(status="FAILED", eligible=eligible))

    messages = run_turn(conversation, llm_state(status="FAILED", order_id=ORDER_ID, new_address=ADDRESS), "Okay")

    assert len(messages) == 1 and expected in messages[0]
    conversation.update_delivery_address.assert_not_called()


def test_new_address_after_a_finished_request_starts_a_new_update():
    conversation = make_conversation(finished_prior())

    run_turn(conversation, llm_state(status="COMPLETED", order_id=ORDER_ID, new_address="7 Lake View, Goa 403001"),
             "Actually change it to 7 Lake View, Goa 403001")

    conversation.update_delivery_address.assert_called_once_with(order_id=ORDER_ID, new_address="7 Lake View, Goa 403001")


def test_new_order_after_a_finished_request_asks_for_its_address():
    conversation = make_conversation(finished_prior())

    messages = run_turn(conversation, llm_state(status="COMPLETED", order_id=ORDER_ID, new_address=ADDRESS),
                        "Now change %s too" % OTHER_ORDER_ID)

    assert messages == ["Could you please share delivery address ?"]
    assert conversation.current_chat_bot_state.change_delivery_address.order_id == OTHER_ORDER_ID
    conversation.update_delivery_address.assert_not_called()


def test_retry_after_being_blocked_clears_the_block():
    conversation = make_conversation(finished_prior(status="FAILED", eligible=False))

    run_turn(conversation, llm_state(status="FAILED", order_id=OTHER_ORDER_ID, new_address=ADDRESS),
             "Change %s to %s" % (OTHER_ORDER_ID, ADDRESS))

    conversation.update_delivery_address.assert_called_once_with(order_id=OTHER_ORDER_ID, new_address=ADDRESS)
    assert INTENT not in conversation.current_chat_bot_state.blocked_intents


# --- Turns about another intent ---

def test_turn_about_another_intent_cannot_reopen_a_finished_change():
    other = "CASHBACK_NOT_RECEIVED"
    conversation = make_conversation(finished_prior())

    state = correct(conversation, llm_state(status="NOT_STARTED", focus=other, active_intents=[other]), "cashback missing")

    assert state.change_delivery_address.status == TaskStatus.COMPLETED
    assert state.change_delivery_address.new_address == ADDRESS


def test_turn_about_another_intent_cannot_mark_a_change_finished():
    other = "CASHBACK_NOT_RECEIVED"
    conversation = make_conversation()

    state = correct(conversation, llm_state(status="COMPLETED", order_id=ORDER_ID, focus=other, active_intents=[other]),
                    "cashback missing")

    assert state.change_delivery_address.status == TaskStatus.NOT_STARTED
