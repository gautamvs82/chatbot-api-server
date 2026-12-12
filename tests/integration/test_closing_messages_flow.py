"""Integration tests for closing words such as "Ok, thanks" and "Bye".

Run whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. The cashback backend
is the mock in ChatBotConversation, which reports every order's cashback of 150 rupees as pending until 2026-12-20. Run
with: uv run pytest -m integration
"""
import pytest

pytestmark = pytest.mark.integration

ORDER_ID = "ORD-0000123"
ASK_ORDER_ID = ("Could you please share the order id for which you haven't received the cashback ? "
                "It looks like ORD-1234567.")
ANYTHING_ELSE = "You're welcome! Is there anything else I can help you with ?"
GOODBYE = "Thank you for contacting us. Have a great day!"


def ask_about_missing_cashback(chat):
    replies = chat.send("I was promised a cashback on my last purchase but I haven't received it yet")
    assert replies == [ASK_ORDER_ID]


def test_thanks_after_the_check_asks_if_anything_else_is_needed_and_no_ends_the_chat(chat, cashback_lookups):
    # The conversation from the bug report
    ask_about_missing_cashback(chat)
    replies = chat.send("The order id is %s" % ORDER_ID)
    assert replies == [
        "I'm checking the cashback details for order ORD-0000123 ...",
        "Cashback of 150.00 rupees for order ORD-0000123 is being processed and will be credited to your wallet "
        "by 2026-12-20.",
    ]
    state_after_the_check = chat.state()

    replies = chat.send("Ok, thanks")

    assert replies == [ANYTHING_ELSE]

    replies = chat.send("No")

    assert replies == [GOODBYE]
    # Neither message checks the cashback again or changes what was saved
    assert cashback_lookups == [ORDER_ID]
    assert chat.state() == state_after_the_check


def test_ok_while_waiting_for_the_order_id_asks_for_it_again(chat, cashback_lookups):
    ask_about_missing_cashback(chat)

    replies = chat.send("Ok")

    assert replies == [ASK_ORDER_ID]
    state = chat.state()
    assert state["primary_focus_intent"] == "CASHBACK_NOT_RECEIVED"
    assert state["cashback_not_received"]["status"] == "COLLECTING_SLOTS"

    replies = chat.send("It is %s" % ORDER_ID)

    assert replies[0] == "I'm checking the cashback details for order ORD-0000123 ..."
    assert cashback_lookups == [ORDER_ID]


def test_bye_ends_the_chat_even_while_waiting_for_the_order_id(chat, cashback_lookups):
    ask_about_missing_cashback(chat)
    state_before = chat.state()

    replies = chat.send("Bye")

    assert replies == [GOODBYE]
    assert cashback_lookups == []
    # The unfinished cashback question is kept, so the customer can carry on if they come back
    assert chat.state() == state_before
