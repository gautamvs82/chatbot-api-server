import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import inspect, text

from chatbot.data_model import ChatBotState

from .conftest import USERNAME

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def database():
    from chatbot.relational_database import RelationalDatabase
    try:
        return RelationalDatabase.get_instance()
    except Exception as error:
        pytest.skip("PostgreSQL isn't reachable with the settings in .env: %s" % error)


@pytest.fixture
def conversation_id(database):
    conversation_id = "CONV#db-test-%s" % uuid.uuid4().hex
    assert database.insert_conversation(USERNAME, conversation_id, "2026-12-14T10:00:00Z") == conversation_id
    return conversation_id


def test_a_new_conversation_is_open(database, conversation_id):
    assert database.get_conversation_status(USERNAME, conversation_id) == \
        {"status": "open", "created_at": "2026-12-14T10:00:00Z"}


def test_closing_a_conversation_makes_closed_its_last_status(database, conversation_id):
    assert database.add_close_status(USERNAME, conversation_id, "customer", "Resolved", "2026-12-14T10:05:00Z")
    assert database.get_last_status(USERNAME, conversation_id) == \
        {"status": "closed", "closed_by": "customer", "close_reason": "Resolved", "closed_at": "2026-12-14T10:05:00Z"}


def test_an_unknown_conversation_has_no_status_and_takes_no_messages(database):
    assert database.get_last_status(USERNAME, "CONV#does-not-exist") is None
    assert not database.add_message(USERNAME, "CONV#does-not-exist", {"sender": "User", "message": "Hi"})


def test_messages_come_back_in_the_order_they_were_added(database, conversation_id):
    messages = [("User", "Hi"), ("System", "Hello, how can I help ?"), ("User", "Where is my order ?")]
    for index, (sender, message) in enumerate(messages):
        assert database.add_message(USERNAME, conversation_id, {"message_id": "msg-%d" % index, "sender": sender,
                                                                "message": message, "sent_at": "2026-12-14T10:00:00Z"})
    assert database.get_message_history(USERNAME, conversation_id) == messages


def test_the_state_is_inserted_and_then_replaced(database, conversation_id):
    assert database.get_chat_bot_state(USERNAME, conversation_id) == {}
    assert database.update_chat_bot_state(USERNAME, conversation_id, ChatBotState(primary_focus_intent="PROMO_CODE_ERRORS"))
    assert database.update_chat_bot_state(USERNAME, conversation_id, ChatBotState(global_order_id="ORD-1000001"))
    saved = ChatBotState.model_validate(database.get_chat_bot_state(USERNAME, conversation_id))
    assert saved == ChatBotState(global_order_id="ORD-1000001")


def test_the_turn_lock_is_held_until_released(database, conversation_id):
    token = database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=60)
    assert token is not None
    assert database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=60) is None
    # A release with another turn's token leaves the lock alone
    database.release_turn_lock(USERNAME, conversation_id, "someone-elses-token")
    assert database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=60) is None
    database.release_turn_lock(USERNAME, conversation_id, token)
    second_token = database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=60)
    assert second_token is not None
    database.release_turn_lock(USERNAME, conversation_id, second_token)


def test_an_expired_turn_lock_can_be_taken(database, conversation_id):
    stale_token = database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=0)
    time.sleep(0.05)
    token = database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=60)
    assert token is not None and token != stale_token
    # The turn whose lock expired can't release the new one
    database.release_turn_lock(USERNAME, conversation_id, stale_token)
    assert database.try_acquire_turn_lock(USERNAME, conversation_id, hold_seconds=60) is None
    database.release_turn_lock(USERNAME, conversation_id, token)


def test_the_migration_copies_the_json_columns_to_their_own_tables(database):
    from chatbot.migrate_json_columns import migrate
    if not {"messages", "status"} <= {column["name"] for column in inspect(database.engine).get_columns("conversation")}:
        pytest.skip("This database has no JSON messages and status columns to migrate")
    conversation_id = "CONV#migration-test-%s" % uuid.uuid4().hex
    messages = [{"message_id": "m1", "sender": "User", "message": "Hi", "sent_at": "2026-09-08T11:38:40Z"},
                {"message_id": "m2", "sender": "System", "message": "Hello", "sent_at": "2026-09-08T11:38:49Z"}]
    statuses = [{"status": "open", "created_at": "2026-09-08T11:38:00Z"},
                {"status": "closed", "closed_by": "customer", "close_reason": "Done", "closed_at": "2026-09-08T11:40:00Z"}]
    with database.engine.begin() as connection:
        connection.execute(text("INSERT INTO conversation (username, conversation_id, messages, status) "
                                "VALUES (:username, :conversation_id, CAST(:messages AS json), CAST(:status AS json))"),
                           {"username": USERNAME, "conversation_id": conversation_id,
                            "messages": json.dumps(messages), "status": json.dumps(statuses)})
    migrate(database.engine)
    assert database.get_message_history(USERNAME, conversation_id) == [("User", "Hi"), ("System", "Hello")]
    assert database.get_last_status(USERNAME, conversation_id)["status"] == "closed"
    # Running it again doesn't copy anything twice
    migrate(database.engine)
    assert len(database.get_message_history(USERNAME, conversation_id)) == 2


def test_two_messages_sent_at_once_are_processed_one_after_the_other(chat):
    # Without the turn lock both would start from the same saved state and history
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(chat.send, "My promo code SAVE10 is not working")
        time.sleep(0.2)
        second = pool.submit(chat.send, "Thanks")
        first_replies, second_replies = first.result(), second.result()
    from chatbot.relational_database import RelationalDatabase
    history = RelationalDatabase.get_instance().get_message_history(USERNAME, chat.conversation_id)
    expected = ([("User", "My promo code SAVE10 is not working")] + [("System", reply) for reply in first_replies] +
                [("User", "Thanks")] + [("System", reply) for reply in second_replies])
    assert history == expected


def test_server_processes_starting_together_can_all_create_the_tables(database):
    # Each server process creates any missing tables when it starts. The advisory lock makes them take turns.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in [pool.submit(database.create_tables) for _ in range(8)]:
            future.result()
    assert database.is_reachable()
