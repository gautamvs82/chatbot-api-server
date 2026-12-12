"""Integration tests for picking up a flow the customer put aside ("But, before that, ...").

Run whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. The backends are the
mocks in ChatBotConversation: every address change succeeds, every order is delayed by bad weather until 2026-12-20,
and every cashback of 150 rupees is pending until 2026-12-20. The promo code test sets its own promo policy, as the
mock's depends on today's date. Run with: uv run pytest -m integration
"""
import pytest

from chatbot.chatbot_conversation import normalize_address

pytestmark = pytest.mark.integration

ADDRESS_ORDER_ID = "ORD-1234567"
NEW_ADDRESS = "Satyam Park, Rajkot, 360003"
ASK_ORDER_ID_AND_ADDRESS = "Could you please share order id and delivery address ?"
ADDRESS_UPDATED = [
    "I'm checking with the backend ...",
    "Your order is eligible for the address change.",
    "Updating the delivery address...",
    "Your address has been updated.",
]
ASK_DELIVERY_ORDER_ID = ("Could you please share the order id for the delivery you're asking about ? "
                         "It looks like ORD-1234567.")
ASK_CASHBACK_ORDER_ID = ("Could you please share the order id for which you haven't received the cashback ? "
                         "It looks like ORD-1234567.")


def change_the_address_first(chat):
    replies = chat.send("But, before that, could you please update the address for my last order ?")
    assert replies == [ASK_ORDER_ID_AND_ADDRESS]

    replies = chat.send("Order id is %s and the address is %s" % (ADDRESS_ORDER_ID, NEW_ADDRESS))

    address = chat.state()["change_delivery_address"]
    assert address["status"] == "COMPLETED"
    assert address["order_id"] == ADDRESS_ORDER_ID
    assert normalize_address(address["new_address"]) == normalize_address(NEW_ADDRESS)
    return replies


def test_delay_check_picks_up_again_and_asks_for_its_own_order_id(chat, delivery_lookups):
    # The conversation from the bug report
    replies = chat.send("Hi, I want to track the delay for my order")
    assert replies == [ASK_DELIVERY_ORDER_ID]

    replies = change_the_address_first(chat)

    assert replies == ADDRESS_UPDATED + ["Now, let's look at your delivery delay.", ASK_DELIVERY_ORDER_ID]
    # The delay isn't checked against the address change's order, which may be a different one
    assert delivery_lookups == []
    state = chat.state()
    assert state["primary_focus_intent"] == "TRACK_DELIVERY_DELAY"
    assert state["track_delivery_delay"]["status"] == "COLLECTING_SLOTS"
    assert state["track_delivery_delay"]["order_id"] is None

    replies = chat.send("It is ORD-7654321")

    assert replies == [
        "I'm checking the delivery details for order ORD-7654321 ...",
        "Your order ORD-7654321 is delayed because of bad weather on the delivery route. It should now arrive by "
        "2026-12-20.",
    ]
    assert delivery_lookups == ["ORD-7654321"]


def test_cashback_question_picks_up_again_after_the_address_change(chat, cashback_lookups):
    # The conversation from the bug report, where the LLM had marked the cashback flow as blocked
    replies = chat.send("I have not received the cashback for one of my orders")
    assert replies == [ASK_CASHBACK_ORDER_ID]

    replies = change_the_address_first(chat)

    assert replies == ADDRESS_UPDATED + ["Now, let's look at your missing cashback.", ASK_CASHBACK_ORDER_ID]
    assert cashback_lookups == []
    state = chat.state()
    assert state["primary_focus_intent"] == "CASHBACK_NOT_RECEIVED"
    assert state["cashback_not_received"]["status"] == "COLLECTING_SLOTS"
    assert "CASHBACK_NOT_RECEIVED" not in state["blocked_intents"]

    replies = chat.send("It is ORD-0000123")

    assert replies == [
        "I'm checking the cashback details for order ORD-0000123 ...",
        "Cashback of 150.00 rupees for order ORD-0000123 is being processed and will be credited to your wallet "
        "by 2026-12-20.",
    ]
    assert cashback_lookups == ["ORD-0000123"]


def test_promo_code_question_picks_up_again_after_the_address_change(chat, promo_backend):
    # The conversation from the bug report
    promo_backend(expiry_date="2099-12-31")
    replies = chat.send("Hi, I'm getting promo code errors")
    assert replies == ["Could you please share the promo code ?"]

    replies = change_the_address_first(chat)

    assert replies == ADDRESS_UPDATED + ["Now, let's look at your promo code issue.",
                                         "Could you please share the promo code ?"]
    state = chat.state()
    assert state["primary_focus_intent"] == "PROMO_CODE_ERRORS"
    assert state["promo_code_errors"]["status"] == "COLLECTING_SLOTS"

    replies = chat.send("It is SUMMER20")

    assert replies == ["I'm checking with the backend ...", "Your code SUMMER20 is valid and can be applied to your cart"]
    assert chat.state()["promo_code_errors"]["status"] == "COMPLETED"
