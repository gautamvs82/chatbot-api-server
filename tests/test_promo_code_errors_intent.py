import asyncio
import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from chatbot.chatbot_conversation import ChatBotConversation
from chatbot.data_model import ChatBotState, PromoCodeErrorSlots, TaskStatus

INTENT = "PROMO_CODE_ERRORS"
CODE = "SUMMER20"
CHECKING = "I'm checking with the backend ..."


def policy(minimum_cart_value=1000, expiry_date="2099-12-31", promo_code=CODE):
    return {"promo_code": promo_code, "expiry_date": expiry_date, "minimum_cart_value": minimum_cart_value}


def make_conversation(prior=None, promo_policy=None, cart_value=1200):
    # Skips __init__, which needs Ollama and the database
    conversation = ChatBotConversation.__new__(ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.conversation_history = []
    conversation.current_chat_bot_state = prior or ChatBotState()
    conversation.get_promo_code_policy = MagicMock(return_value=promo_policy or policy())
    conversation.get_cart_value = MagicMock(return_value=cart_value)
    return conversation


def llm_state(status="NOT_STARTED", promo_code=None, focus=INTENT, active_intents=(INTENT,)):
    return ChatBotState.model_validate({
        "active_intents": list(active_intents),
        "primary_focus_intent": focus,
        "promo_code_errors": {"status": status, "promo_code": promo_code},
    })


def correct(conversation, state, user_message=None):
    # By default the customer typed the code the LLM extracted
    code = state.promo_code_errors.promo_code
    user_message = user_message or ("My promo code %s is not working" % code if code else "My promo code is not working")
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


def finished_prior():
    # Same shape as update() builds: nested slots stay plain dicts after loading from the database
    return ChatBotState().model_copy(deep=True, update={
        "primary_focus_intent": INTENT,
        "promo_code_errors": {"status": "COMPLETED", "promo_code": CODE,
                              "result_message": "Your code SUMMER20 is valid and can be applied to your cart"},
    })


# --- Data model ---

def test_slots_start_empty():
    slots = PromoCodeErrorSlots()

    assert slots.status == TaskStatus.NOT_STARTED
    assert slots.promo_code is None
    assert ChatBotState().promo_code_errors == slots


def test_invalid_status_is_rejected():
    with pytest.raises(ValueError):
        PromoCodeErrorSlots(status="SOMETHING_ELSE")


# --- validate_and_correct ---

@pytest.mark.parametrize("llm_status", ["NOT_STARTED", "COLLECTING_SLOTS"])
@pytest.mark.parametrize("promo_code,expected", [
    (None, TaskStatus.COLLECTING_SLOTS),
    (CODE, TaskStatus.CHECKING_WITH_BACKEND),
])
def test_status_follows_the_promo_code(llm_status, promo_code, expected):
    state = correct(make_conversation(), llm_state(status=llm_status, promo_code=promo_code))

    assert state.promo_code_errors.status == expected


def test_corrected_state_is_saved():
    conversation = make_conversation()

    state = correct(conversation, llm_state())

    conversation.relational_database.update_chat_bot_state.assert_called_once_with("user", "conv", state)


def test_unknown_focus_falls_back_to_this_intent():
    prior = ChatBotState(primary_focus_intent=INTENT)

    state = correct(make_conversation(prior), llm_state(focus="SUMMER20", active_intents=[]))

    assert state.primary_focus_intent == INTENT


def test_message_mentioning_only_another_flow_leaves_this_intent():
    prior = ChatBotState(primary_focus_intent=INTENT, active_intents=[INTENT])

    state = correct(make_conversation(prior), llm_state(promo_code=CODE), "My cashback is missing")

    assert state.primary_focus_intent == "CASHBACK_NOT_RECEIVED"
    assert state.promo_code_errors.promo_code is None


# --- Asking for the code ---

def test_asks_for_a_missing_promo_code():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state())

    assert messages == ["Could you please share the promo code ?"]
    conversation.get_promo_code_policy.assert_not_called()
    conversation.get_cart_value.assert_not_called()
    assert conversation.current_chat_bot_state.promo_code_errors.status == TaskStatus.COLLECTING_SLOTS


def test_asks_then_checks_over_two_turns():
    conversation = make_conversation(cart_value=500)

    assert run_turn(conversation, llm_state()) == ["Could you please share the promo code ?"]
    messages = run_turn(conversation, llm_state(status="COLLECTING_SLOTS", promo_code=CODE), "The code is %s" % CODE)

    assert messages[0] == CHECKING
    conversation.get_promo_code_policy.assert_called_once_with(CODE)


# --- Checking the code against the cart ---

@pytest.mark.parametrize("cart_value,minimum,shortfall", [(500, 1000, 500), (1, 1000, 999), (999, 1000, 1)])
def test_cart_below_the_minimum_reports_the_shortfall(cart_value, minimum, shortfall):
    conversation = make_conversation(promo_policy=policy(minimum_cart_value=minimum), cart_value=cart_value)

    messages = run_turn(conversation, llm_state(promo_code=CODE))

    assert messages == [CHECKING, "Your cart value is lower than the promo code policy. "
                                  "Please add %d rupees worth of more items." % shortfall]
    assert conversation.current_chat_bot_state.promo_code_errors.status == TaskStatus.COMPLETED


@pytest.mark.parametrize("cart_value", [1000, 1200])
def test_cart_at_or_above_the_minimum_gets_the_valid_reply(cart_value):
    conversation = make_conversation(cart_value=cart_value)

    messages = run_turn(conversation, llm_state(promo_code=CODE))

    assert messages == [CHECKING, "Your code SUMMER20 is valid and can be applied to your cart"]
    assert conversation.current_chat_bot_state.promo_code_errors.status == TaskStatus.COMPLETED


def test_replies_are_recorded_in_history_and_database():
    conversation = make_conversation(cart_value=500)

    messages = run_turn(conversation, llm_state(promo_code=CODE))

    assert conversation.conversation_history[1:] == [("System", message) for message in messages]
    assert conversation.relational_database.add_message.call_count == len(messages)


def test_real_policy_mock_applies_the_higher_minimum_for_winter10():
    conversation = make_conversation()
    del conversation.get_promo_code_policy

    assert conversation.get_promo_code_policy("WINTER10")["minimum_cart_value"] == 1500
    assert conversation.get_promo_code_policy(CODE)["minimum_cart_value"] == 1000


# --- Expiry ---

def test_expired_code_is_reported_and_completed():
    conversation = make_conversation(promo_policy=policy(expiry_date="2020-01-01"))

    messages = run_turn(conversation, llm_state(promo_code=CODE))

    assert messages == [CHECKING, "Your code SUMMER20 expired on 2020-01-01."]
    assert conversation.current_chat_bot_state.promo_code_errors.status == TaskStatus.COMPLETED


def test_expiry_is_reported_ahead_of_the_cart_shortfall():
    conversation = make_conversation(promo_policy=policy(expiry_date="2020-01-01"), cart_value=1)

    assert "expired" in run_turn(conversation, llm_state(promo_code=CODE))[-1]


def test_code_is_still_valid_on_its_expiry_date():
    today = datetime.now().date().isoformat()
    conversation = make_conversation(promo_policy=policy(expiry_date=today))

    assert "is valid" in run_turn(conversation, llm_state(promo_code=CODE))[-1]


# --- Finishing ---

@pytest.mark.parametrize("promo_policy,cart_value", [(policy(), 1200), (policy(), 1), (policy(expiry_date="2020-01-01"), 1200)])
def test_finished_intent_leaves_active_intents(promo_policy, cart_value):
    conversation = make_conversation(promo_policy=promo_policy, cart_value=cart_value)

    run_turn(conversation, llm_state(promo_code=CODE))

    state = conversation.current_chat_bot_state
    assert INTENT not in state.active_intents
    assert INTENT not in state.blocked_intents


def test_finishing_when_the_llm_omitted_the_active_intent():
    conversation = make_conversation()

    assert run_turn(conversation, llm_state(promo_code=CODE, active_intents=[]))


# --- What the LLM returns is not taken on trust ---

@pytest.mark.parametrize("status", ["CHECKING_WITH_BACKEND", "READY_FOR_EXECUTION", "COMPLETED", "FAILED"])
def test_llm_status_without_a_code_is_ignored(status):
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(status=status))

    assert messages == ["Could you please share the promo code ?"]
    conversation.get_promo_code_policy.assert_not_called()


def test_code_the_customer_never_typed_is_rejected():
    conversation = make_conversation()

    messages = run_turn(conversation, llm_state(promo_code=CODE), "My promo code is not working")

    assert messages == ["Could you please share the promo code ?"]
    conversation.get_promo_code_policy.assert_not_called()


def test_part_of_a_typed_code_is_replaced_by_the_whole_code():
    # The LLM cut the code short: what the customer typed is checked, never the part
    conversation = make_conversation()

    run_turn(conversation, llm_state(promo_code="SUMMER"), "My promo code SUMMER20 fails")

    conversation.get_promo_code_policy.assert_called_once_with("SUMMER20")


def test_typed_code_is_normalized_to_upper_case():
    conversation = make_conversation()

    run_turn(conversation, llm_state(promo_code="summer20"), "My promo code summer20 fails")

    conversation.get_promo_code_policy.assert_called_once_with(CODE)


def test_code_from_an_earlier_message_is_used():
    conversation = make_conversation()
    conversation.conversation_history.append(("User", "It is %s" % CODE))

    run_turn(conversation, llm_state(promo_code=CODE), "Please check that promo code")

    conversation.get_promo_code_policy.assert_called_once_with(CODE)


def test_result_invented_by_the_llm_is_discarded():
    state = llm_state()
    state.promo_code_errors.result_message = "Everything is free"

    assert correct(make_conversation(), state).promo_code_errors.result_message is None


# --- Follow-ups after a finished request ---

@pytest.mark.parametrize("status", ["CHECKING_WITH_BACKEND", "COMPLETED", "FAILED", "READY_FOR_EXECUTION", "NOT_STARTED"])
def test_follow_up_repeats_the_result_without_a_new_check(status):
    conversation = make_conversation(finished_prior())

    messages = run_turn(conversation, llm_state(status=status, promo_code=CODE), "Thanks")

    assert messages == ["Your code SUMMER20 is valid and can be applied to your cart. "
                        "To check it again or try another code, please reply with the code."]
    conversation.get_promo_code_policy.assert_not_called()
    assert INTENT not in conversation.current_chat_bot_state.active_intents


def test_follow_up_where_llm_drops_the_focus_still_gets_a_reply():
    conversation = make_conversation(finished_prior())

    messages = run_turn(conversation, llm_state(focus=None, active_intents=[]), "Thanks")

    assert len(messages) == 1 and "is valid" in messages[0]


def test_follow_up_on_a_result_saved_before_result_message_existed():
    prior = finished_prior()
    prior.promo_code_errors = {"status": "COMPLETED", "promo_code": CODE}
    conversation = make_conversation(prior)

    messages = run_turn(conversation, llm_state(status="COMPLETED", promo_code=CODE), "Thanks")

    assert "already checked the code SUMMER20" in messages[0]


def test_retyping_the_code_checks_it_again_as_the_cart_may_have_changed():
    conversation = make_conversation(finished_prior(), promo_policy=policy(minimum_cart_value=1000), cart_value=1000)

    messages = run_turn(conversation, llm_state(status="COMPLETED", promo_code=CODE), "I added items. Check %s again" % CODE)

    conversation.get_promo_code_policy.assert_called_once_with(CODE)
    assert messages[-1] == "Your code SUMMER20 is valid and can be applied to your cart"


def test_new_code_after_a_finished_request_starts_a_new_check():
    conversation = make_conversation(finished_prior(), promo_policy=policy(minimum_cart_value=1500))

    messages = run_turn(conversation, llm_state(status="COMPLETED", promo_code="WINTER10"), "Try WINTER10 instead")

    conversation.get_promo_code_policy.assert_called_once_with("WINTER10")
    assert "Please add 300 rupees" in messages[-1]
    assert conversation.current_chat_bot_state.promo_code_errors.promo_code == "WINTER10"


def test_finished_promo_result_survives_a_turn_about_another_intent():
    other = "CASHBACK_NOT_RECEIVED"

    state = correct(make_conversation(finished_prior()), llm_state(focus=other, active_intents=[other]), "My cashback is missing")

    assert state.promo_code_errors.status == TaskStatus.COMPLETED
    assert state.promo_code_errors.promo_code == CODE


def test_turn_about_another_intent_cannot_mark_the_promo_finished():
    other = "CASHBACK_NOT_RECEIVED"

    state = correct(make_conversation(), llm_state(status="COMPLETED", focus=other, active_intents=[other]), "My cashback is missing")

    assert state.promo_code_errors.status == TaskStatus.NOT_STARTED


UNKNOWN_CODE_RESULT = "Your code FAKE99 is not a valid promo code. Please check the code and try again."


def test_unknown_code_is_reported_as_invalid():
    conversation = make_conversation()
    conversation.get_promo_code_policy = MagicMock(return_value=None)

    messages = run_turn(conversation, llm_state(promo_code="FAKE99"))

    assert messages == [CHECKING, UNKNOWN_CODE_RESULT]
    conversation.get_cart_value.assert_not_called()
    promo = conversation.current_chat_bot_state.promo_code_errors
    assert promo.status == TaskStatus.COMPLETED
    assert promo.result_message == UNKNOWN_CODE_RESULT


def test_follow_up_after_an_unknown_code_repeats_the_result():
    conversation = make_conversation()
    conversation.get_promo_code_policy = MagicMock(return_value=None)
    run_turn(conversation, llm_state(promo_code="FAKE99"))

    messages = run_turn(conversation, llm_state(status="COMPLETED", promo_code="FAKE99"), "Why?")

    assert messages == ["Your code FAKE99 is not a valid promo code. Please check the code and try again. "
                        "To check it again or try another code, please reply with the code."]


def test_corrected_code_after_an_unknown_one_is_checked():
    conversation = make_conversation()
    conversation.get_promo_code_policy = MagicMock(side_effect=lambda code: None if code == "FAKE99" else policy())
    run_turn(conversation, llm_state(promo_code="FAKE99"))

    messages = run_turn(conversation, llm_state(status="COMPLETED", promo_code=CODE), "Sorry, it is %s" % CODE)

    assert messages[-1] == "Your code SUMMER20 is valid and can be applied to your cart"


def test_mock_backend_does_not_know_made_up_codes():
    conversation = make_conversation()
    del conversation.get_promo_code_policy

    assert conversation.get_promo_code_policy("FAKE99") is None


@pytest.mark.parametrize("message,expected", [
    ("the promo code is WINTER10", "WINTER10"),
    ("My code: summer20 doesn't work", "SUMMER20"),
    ("WINTER10", "WINTER10"),
    ("I used coupon FREESHIP", "FREESHIP"),
    ("the promo code is not working", None),
    ("My promo code isn't valid", None),
    ("Track ORD-1234567 please", None),
    ("Could you please help me diagnose the promo code errors ?", None),
])
def test_finds_a_promo_code_in_a_message(message, expected):
    from chatbot.chatbot_conversation import find_promo_code
    assert find_promo_code(message) == expected


def test_code_in_the_message_counts_when_the_llm_returns_none():
    # The LLM is down (keyword fallback) or missed the code: the state is the previous one, without the code
    prior = ChatBotState.model_validate({"primary_focus_intent": INTENT, "active_intents": [INTENT],
                                         "promo_code_errors": {"status": "COLLECTING_SLOTS"}})
    conversation = make_conversation(prior)
    conversation.conversation_history = [("User", "Could you please help me diagnose the promo code errors ?"),
                                         ("System", "Could you please share the promo code ?"),
                                         ("User", "the promo code is WINTER10")]
    state = correct(conversation, llm_state(status="COLLECTING_SLOTS"), "the promo code is WINTER10")
    assert state.promo_code_errors.promo_code == "WINTER10"
    assert state.promo_code_errors.status == TaskStatus.CHECKING_WITH_BACKEND
