"""Copies the messages and statuses stored as JSON arrays on the conversation table into their own tables.

Run it once, from the project root, before starting a server version that reads the new tables:

    uv run python -m chatbot.migrate_json_columns

It skips conversations whose messages or statuses were already copied, so running it again is safe. The old
"messages" and "status" columns are left as they are; drop them once the new tables have been checked.
"""
from sqlalchemy import inspect, text
from sqlmodel import Session

from .relational_database import ConversationMessage, ConversationStatusChange, RelationalDatabase


def _has_rows(session, table, username, conversation_id):
    statement = text(f"SELECT 1 FROM {table} WHERE username = :username AND conversation_id = :conversation_id "
                     "LIMIT 1")
    return session.execute(statement, {"username": username, "conversation_id": conversation_id}).first() is not None


def migrate(engine):
    columns = {column["name"] for column in inspect(engine).get_columns("conversation")}
    if not {"messages", "status"} <= columns:
        print("The conversation table has no JSON messages and status columns, so there is nothing to migrate.")
        return
    counts = {"conversations": 0, "messages": 0, "statuses": 0, "skipped_messages": 0, "skipped_statuses": 0}
    with Session(engine) as session:
        rows = session.execute(text("SELECT username, conversation_id, messages, status FROM conversation "
                                    "ORDER BY username, conversation_id")).all()
        for username, conversation_id, messages, statuses in rows:
            counts["conversations"] += 1
            if _has_rows(session, ConversationMessage.__tablename__, username, conversation_id):
                counts["skipped_messages"] += 1
            else:
                for message in messages or []:
                    session.add(ConversationMessage(username=username, conversation_id=conversation_id,
                                                    message_id=message.get("message_id"), sender=message["sender"],
                                                    message=message["message"], sent_at=message.get("sent_at")))
                    counts["messages"] += 1
            if _has_rows(session, ConversationStatusChange.__tablename__, username, conversation_id):
                counts["skipped_statuses"] += 1
            else:
                for status in statuses or []:
                    session.add(ConversationStatusChange(username=username, conversation_id=conversation_id,
                                                         status=status["status"],
                                                         created_at=status.get("created_at"),
                                                         closed_by=status.get("closed_by"),
                                                         close_reason=status.get("close_reason"),
                                                         closed_at=status.get("closed_at")))
                    counts["statuses"] += 1
            # Inserted in order within the conversation, so the new ids keep the messages and statuses in order
            session.flush()
        # All or nothing: a failure part way through leaves the new tables as they were
        session.commit()
    print("Checked {conversations} conversations. Copied {messages} messages and {statuses} statuses. Skipped the "
          "messages of {skipped_messages} and the statuses of {skipped_statuses} conversations that were already "
          "copied.".format(**counts))


if __name__ == "__main__":
    migrate(RelationalDatabase.get_instance().engine)
