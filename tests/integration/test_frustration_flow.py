"""Integration tests for frustration handling.

Run whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. The delivery backend is
the mock in ChatBotConversation, which reports every order as delayed by bad weather until 2026-12-20. Run with:
uv run pytest -m integration
"""
import pytest

pytestmark = pytest.mark.integration

ORDER_ID = "ORD-0012345"
ASK_ORDER_ID = "Could you please share the order id for the delivery you're asking about ? It looks like ORD-1234567."
DELAY_RESULT = ("Your order ORD-0012345 is delayed because of bad weather on the delivery route. "
                "It should now arrive by 2026-12-20.")


def test_complaint_about_a_delay_gets_an_apology_with_the_new_date(chat, delivery_lookups):
    # The conversation from the bug report
    replies = chat.send("Hi, I want to track the my last order which was expected to be delivered yesterday")
    assert replies == [ASK_ORDER_ID]
    replies = chat.send("Ok, it is %s" % ORDER_ID)
    assert replies == ["I'm checking the delivery details for order ORD-0012345 ...", DELAY_RESULT]
    state_before = chat.state()

    replies = chat.send("That's too late")

    assert replies == ["I'm really sorry for the delay with order ORD-0012345, and I understand how frustrating this "
                       "is. It has been held up because of bad weather on the delivery route, and it should now "
                       "arrive by 2026-12-20. Is there anything else I can help you with ?"]
    # The apology doesn't check the delivery again or change what was saved
    assert delivery_lookups == [ORDER_ID]
    assert chat.state() == state_before


def test_complaint_while_waiting_for_the_order_id_apologises_and_asks_again(chat, delivery_lookups):
    replies = chat.send("Hi, I want to track my order")
    assert replies == [ASK_ORDER_ID]

    replies = chat.send("This is taking too long")

    assert replies == ["I'm really sorry for the trouble.", ASK_ORDER_ID]
    assert delivery_lookups == []
    state = chat.state()
    assert state["primary_focus_intent"] == "TRACK_DELIVERY_DELAY"
    assert state["track_delivery_delay"]["status"] == "COLLECTING_SLOTS"

    replies = chat.send("It is %s" % ORDER_ID)

    assert replies == ["I'm checking the delivery details for order ORD-0012345 ...", DELAY_RESULT]
    assert delivery_lookups == [ORDER_ID]
