"""Integration tests for the change delivery address flow.

Run whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. Run with:
uv run pytest -m integration
"""
import re

import pytest

from chatbot.chatbot_conversation import ChatBotConversation, normalize_address

pytestmark = pytest.mark.integration

ORDER_ID = "ORD-5555567"
NEW_ADDRESS = "Satyam Park, Rajkot 360003"
CHECKING = "I'm checking with the backend ..."
ELIGIBLE = "Your order is eligible for the address change."
UPDATING = "Updating the delivery address..."


@pytest.fixture
def address_backend(monkeypatch):
    """Sets whether the backend finds the order eligible for an address change and whether the update succeeds.

    The mock backend in ChatBotConversation finds every order eligible and every update successful, so the other
    outcomes need their own data. Returns the list of updates the bot asked the backend for.
    """
    def set_backend(eligible=True, ineligibility_reason=None, update_succeeds=True):
        updates = []

        def update_delivery_address(self, order_id, new_address):
            updates.append((order_id, new_address))
            return update_succeeds

        monkeypatch.setattr(ChatBotConversation, "is_eligibile_for_address_change",
                            lambda self, order_id: (eligible, ineligibility_reason))
        monkeypatch.setattr(ChatBotConversation, "update_delivery_address", update_delivery_address)
        return updates

    return set_backend


def ask_to_change_the_address(chat):
    replies = chat.send("I want to change the delivery address of my order")

    assert replies == ["Could you please share order id and delivery address ?"]
    state = chat.state()
    assert state["primary_focus_intent"] == "CHANGE_DELIVERY_ADDRESS"
    assert state["change_delivery_address"]["status"] == "COLLECTING_SLOTS"


def give_the_order_id_and_address(chat):
    return chat.send("Order id is %s and address is %s" % (ORDER_ID, NEW_ADDRESS))


def assert_address_change_finished(state, status, eligible):
    assert state["global_order_id"] == ORDER_ID
    address = state["change_delivery_address"]
    assert address["status"] == status
    assert address["order_id"] == ORDER_ID
    # The LLM may format the address slightly differently, e.g. without the comma, which still counts as what the
    # customer typed
    assert normalize_address(address["new_address"]) == normalize_address(NEW_ADDRESS)
    assert address["is_address_eligible_for_change"] is eligible
    assert "CHANGE_DELIVERY_ADDRESS" not in state["active_intents"]
    assert ("CHANGE_DELIVERY_ADDRESS" in state["blocked_intents"]) is (status == "FAILED")


def test_address_is_updated_after_the_order_id_and_address_are_given(chat):
    # Uses the mock backend as it is: the order is eligible and the update succeeds
    ask_to_change_the_address(chat)

    replies = give_the_order_id_and_address(chat)

    assert replies == [CHECKING, ELIGIBLE, UPDATING, "Your address has been updated."]
    assert_address_change_finished(chat.state(), "COMPLETED", eligible=True)


def test_ineligible_order_gets_the_reason_and_is_not_updated(chat, address_backend):
    updates = address_backend(eligible=False, ineligibility_reason="it has already been shipped")
    ask_to_change_the_address(chat)

    replies = give_the_order_id_and_address(chat)

    assert replies == [CHECKING, "Your order is not eligible for the address change as it has already been shipped."]
    assert updates == []
    assert_address_change_finished(chat.state(), "FAILED", eligible=False)


def test_failed_update_is_reported(chat, address_backend):
    updates = address_backend(update_succeeds=False)
    ask_to_change_the_address(chat)

    replies = give_the_order_id_and_address(chat)

    assert replies == [CHECKING, ELIGIBLE, UPDATING,
                       "Your address update encountered an error. Backend team is looking into it..."]
    assert len(updates) == 1 and updates[0][0] == ORDER_ID
    assert_address_change_finished(chat.state(), "FAILED", eligible=True)


def test_address_without_a_pin_code_is_reported_and_the_complete_one_is_used(chat, address_backend):
    updates = address_backend()
    ask_to_change_the_address(chat)

    replies = chat.send("Order id is %s and address is 12 MG Road, Pune" % ORDER_ID)

    assert len(replies) == 1
    match = re.fullmatch(r'The address "(.+)" you provided doesn\'t look complete\. Could you please share the full '
                         r'delivery address, with the house number, street, city and PIN code \?', replies[0])
    assert match, replies[0]
    # The LLM may format the quoted address slightly differently from what the customer typed
    assert normalize_address(match.group(1)) == normalize_address("12 MG Road, Pune")
    assert updates == []
    address = chat.state()["change_delivery_address"]
    assert address["status"] == "COLLECTING_SLOTS"
    assert address["order_id"] == ORDER_ID
    assert address["new_address"] is None

    replies = chat.send("Sorry, it is %s" % NEW_ADDRESS)

    assert replies == [CHECKING, ELIGIBLE, UPDATING, "Your address has been updated."]
    assert len(updates) == 1 and updates[0][0] == ORDER_ID
    assert normalize_address(updates[0][1]) == normalize_address(NEW_ADDRESS)
    assert_address_change_finished(chat.state(), "COMPLETED", eligible=True)
