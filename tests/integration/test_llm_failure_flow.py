"""Integration tests for when the LLM fails to process a message.

Run whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. The real model can't
be made to fail on demand, so the llm_failures fixture makes chosen turns raise the error the model gives for invalid
output, as when it returned the status "BLOCKED". Every other turn uses the real model. The promo code test sets its
own promo policy, as the mock's depends on today's date. Run with: uv run pytest -m integration
"""
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama

from chatbot.chatbot_conversation import normalize_address

pytestmark = pytest.mark.integration

SORRY = "Sorry, I couldn't process that just now. Please try again."
NEW_ADDRESS = "Satyam Park, Rajkot 360003"


@pytest.fixture
def llm_failures(monkeypatch):
    """Makes the LLM fail on the next message when called. Returns a function that arms the next failure."""
    armed = []
    real_with_structured_output = ChatOllama.with_structured_output

    class FailingOnce:
        def __init__(self, structured_llm):
            self.structured_llm = structured_llm

        def invoke(self, *args, **kwargs):
            if armed:
                armed.pop()
                raise OutputParserException("Failed to parse ChatBotState from completion. Got: 1 validation error "
                                            "for ChatBotState: promo_code_errors.status, input_value='BLOCKED'")
            return self.structured_llm.invoke(*args, **kwargs)

    def with_structured_output(self, *args, **kwargs):
        return FailingOnce(real_with_structured_output(self, *args, **kwargs))

    monkeypatch.setattr(ChatOllama, "with_structured_output", with_structured_output)

    def fail_next_message():
        armed.append(True)

    yield fail_next_message
    assert not armed, "A failure was armed but the LLM was never called"


def test_switch_to_an_address_change_still_works_when_the_llm_fails(chat, llm_failures, promo_backend):
    # The conversation from the bug report, where the LLM returned an invalid status for the second message
    promo_backend(expiry_date="2099-12-31")
    replies = chat.send("Hi, I'm getting promo code errors")
    assert replies == ["Could you please share the promo code ?"]

    llm_failures()
    replies = chat.send("But, before that, could you please update the address for my last order ?")

    assert replies == ["Could you please share order id and delivery address ?"]
    state = chat.state()
    assert state["primary_focus_intent"] == "CHANGE_DELIVERY_ADDRESS"
    assert "PROMO_CODE_ERRORS" in state["active_intents"]

    # The next turns use the real model again: the address changes and the promo code question picks up again
    replies = chat.send("Order id is ORD-1234567 and the address is %s" % NEW_ADDRESS)

    assert replies == [
        "I'm checking with the backend ...",
        "Your order is eligible for the address change.",
        "Updating the delivery address...",
        "Your address has been updated.",
        "Now, let's look at your promo code issue.",
        "Could you please share the promo code ?",
    ]
    address = chat.state()["change_delivery_address"]
    assert address["order_id"] == "ORD-1234567"
    assert normalize_address(address["new_address"]) == normalize_address(NEW_ADDRESS)


def test_message_that_cannot_be_placed_gets_an_apology_and_can_be_retried(chat, llm_failures, delivery_lookups):
    llm_failures()
    replies = chat.send("Okay, when will it come?")

    assert replies == [SORRY]
    # Nothing is saved for the failed turn, so the customer can simply try again
    assert chat.state() == {}
    assert delivery_lookups == []

    # Retrying with the real model works as usual
    replies = chat.send("Where is my order ORD-0012345?")

    assert replies == [
        "I'm checking the delivery details for order ORD-0012345 ...",
        "Your order ORD-0012345 is delayed because of bad weather on the delivery route. It should now arrive by "
        "2026-12-20.",
    ]
    assert delivery_lookups == ["ORD-0012345"]
