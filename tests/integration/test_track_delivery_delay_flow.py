"""Integration test for the delayed order flow.

Runs a whole conversation through the HTTP API with the real Ollama model and PostgreSQL database. The delivery
backend is the mock in ChatBotConversation.get_delivery_delay_details, which reports every order as delayed by bad
weather until 2026-12-20. Run with: uv run pytest -m integration
"""
import pytest

pytestmark = pytest.mark.integration

ORDER_ID = "ORD-0012345"


def test_delayed_order_is_tracked_after_the_order_id_is_given(chat):
    replies = chat.send("Hi, I want to track the my last order which was expected to be delivered yesterday")

    assert replies == ["Could you please share the order id for the delivery you're asking about ? "
                       "It looks like ORD-1234567."]
    state = chat.state()
    assert state["primary_focus_intent"] == "TRACK_DELIVERY_DELAY"
    assert state["track_delivery_delay"]["status"] == "COLLECTING_SLOTS"

    replies = chat.send("Ok, it is %s" % ORDER_ID)

    assert replies == [
        "I'm checking the delivery details for order ORD-0012345 ...",
        "Your order ORD-0012345 is delayed because of bad weather on the delivery route. It should now arrive by 2026-12-20.",
    ]
    state = chat.state()
    assert state["global_order_id"] == ORDER_ID
    assert state["track_delivery_delay"]["status"] == "COMPLETED"
    assert state["track_delivery_delay"]["order_id"] == ORDER_ID
    assert state["track_delivery_delay"]["delivery_status"] == "DELAYED"
    assert state["track_delivery_delay"]["revised_eta"] == "2026-12-20"
    assert "TRACK_DELIVERY_DELAY" not in state["active_intents"]
