import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Optional, Annotated, Union, Literal

from sqlalchemy import Column, DateTime, ForeignKeyConstraint, Index, case, delete, func, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import URL
from sqlmodel import create_engine, SQLModel, Field, JSON, Session, select

from chatbot.data_model import ChatBotState
from .config import Settings

class ConversationStatusOpen(SQLModel):
    status: Literal["open"] = "open"
    created_at: str = Field(default=None)

class ConversationStatusClosed(SQLModel):
    status: Literal["closed"] = "closed"
    closed_by: str = Field(default=None)
    close_reason: str = Field(default=None)
    closed_at: str = Field(default=None)

ConversationStatus = Annotated[
    Union[ConversationStatusOpen, ConversationStatusClosed],
    Field(discriminator="status"),
]

class Conversation(SQLModel, table=True):
    # Databases created before messages and statuses got their own tables still have the old JSON columns "status"
    # and "messages" here. They are no longer read or written; migrate_json_columns copies them to the new tables.
    username: Optional[str] = Field(primary_key=True)
    conversation_id: Optional[str] = Field(primary_key=True)

def _conversation_foreign_key():
    return ForeignKeyConstraint(["username", "conversation_id"],
                                ["conversation.username", "conversation.conversation_id"])

class ConversationMessage(SQLModel, table=True):
    # One row per message, so adding a message is an insert instead of rewriting the whole conversation
    __tablename__ = "conversation_message"
    __table_args__ = (
        _conversation_foreign_key(),
        Index("ix_conversation_message_conversation", "username", "conversation_id", "id"),
    )
    # Increases with each insert, so it orders the messages within a conversation
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str
    conversation_id: str
    message_id: Optional[str] = None
    sender: str
    message: str
    sent_at: Optional[str] = None

class ConversationStatusChange(SQLModel, table=True):
    # One row per status change. The latest row is the conversation's current status.
    __tablename__ = "conversation_status"
    __table_args__ = (
        _conversation_foreign_key(),
        Index("ix_conversation_status_conversation", "username", "conversation_id", "id"),
    )
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str
    conversation_id: str
    status: str
    created_at: Optional[str] = None
    closed_by: Optional[str] = None
    close_reason: Optional[str] = None
    closed_at: Optional[str] = None

    def as_dict(self):
        if self.status == "open":
            return ConversationStatusOpen(created_at=self.created_at).model_dump()
        return ConversationStatusClosed(closed_by=self.closed_by, close_reason=self.close_reason,
                                        closed_at=self.closed_at).model_dump()

class ConversationState(SQLModel, table=True):
    username: Optional[str] = Field(primary_key=True)
    conversation_id: Optional[str] = Field(primary_key=True)
    chat_bot_state: Optional[ChatBotState] = Field(default={}, sa_type=JSON)

class User(SQLModel, table=True):
    # Someone who can log in. Created with `python -m chatbot.users`, never through the API.
    username: str = Field(primary_key=True)
    # "scrypt$n$r$p$salt$hash", see chatbot.auth.hash_password
    password_hash: str
    # Wrong passwords since the last good login, and until when the user is locked out after too many
    failed_logins: int = 0
    locked_until: Optional[datetime] = Field(default=None, sa_column=Column(DateTime(timezone=True), nullable=True))

class LoginEvent(SQLModel, table=True):
    # One row per successful login, with the database's clock. A customer is someone who logged in, so the daily unique
    # customers are the distinct usernames per day (see the observability views).
    __tablename__ = "login_event"
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str
    logged_in_at: Optional[datetime] = Field(default=None, sa_column=Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True))

class TurnMetric(SQLModel, table=True):
    # One row per message the customer sent that got a reply stream: how it was handled and how long the customer
    # waited, from the request arriving until the reply was complete. No username: nothing here identifies anyone.
    __tablename__ = "turn_metric"
    id: Optional[int] = Field(default=None, primary_key=True)
    at: Optional[datetime] = Field(default=None, sa_column=Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True))
    # "answered", "keyword-fallback", "failed" or "not-needed", as in the X-Chatbot-LLM header
    llm_outcome: str
    # Milliseconds to the first reply message, and to the whole reply. Empty when the stream was cut off.
    first_reply_ms: Optional[int] = None
    full_reply_ms: Optional[int] = None
    completed: bool = True

# What Grafana reads, through a database user that can only see this schema. Views, so it never needs access to the
# tables themselves: users' password hashes stay out of reach. Days are in India Standard Time.
OBSERVABILITY_SQL = """
CREATE SCHEMA IF NOT EXISTS observability;

CREATE OR REPLACE VIEW observability.daily_unique_customers AS
SELECT (logged_in_at AT TIME ZONE 'Asia/Kolkata')::date AS day_ist,
       count(DISTINCT username) AS customers,
       count(*) AS logins
FROM public.login_event
GROUP BY 1;

CREATE OR REPLACE VIEW observability.turns AS
SELECT at, llm_outcome, first_reply_ms, full_reply_ms, completed
FROM public.turn_metric;
"""

class ConversationTurnLock(SQLModel, table=True):
    # Held while a message in the conversation is being processed, so two messages can't both load the same state and
    # then overwrite each other's changes. It works across server processes, and expires in case one dies mid-turn.
    __tablename__ = "conversation_turn_lock"
    username: str = Field(primary_key=True)
    conversation_id: str = Field(primary_key=True)
    token: str
    locked_until: datetime = Field(sa_column=Column(DateTime(timezone=True), nullable=False))

class RelationalDatabase:
    _instance = None
    _lock = threading.Lock()

    # How often to retry while waiting for another message in the conversation to finish
    TURN_LOCK_POLL_SECONDS = 0.2

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = RelationalDatabase()
        return cls._instance

    def __init__(self):
        self.settings = settings = Settings()
        database_url = URL.create("postgresql+psycopg", username=settings.user_name, password=settings.password,
                                  host=settings.database_host, port=settings.database_port,
                                  database=settings.database_name)
        # None turns psycopg's prepared statements off, see Settings.database_prepared_statements
        connect_args = {} if settings.database_prepared_statements else {"prepare_threshold": None}
        self.engine = create_engine(database_url, echo=settings.database_echo, pool_size=settings.database_pool_size,
                                    max_overflow=settings.database_max_overflow, pool_pre_ping=True,
                                    connect_args=connect_args)
        self.create_tables()

    # Any number, as long as nothing else uses it as an advisory lock key on this database
    CREATE_TABLES_LOCK_KEY = 7_315_006_421

    def create_tables(self):
        # Every server process does this when it starts. Without the lock, processes starting together can both try
        # to create a missing table, and one of them fails. The lock lasts until the transaction ends, so it also
        # works through PgBouncer in transaction mode.
        with self.engine.begin() as connection:
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": self.CREATE_TABLES_LOCK_KEY})
            SQLModel.metadata.create_all(connection)
            connection.execute(text(OBSERVABILITY_SQL))

    def is_reachable(self):
        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True

    def insert_conversation(self, username, conversation_id, created_at):
        try:
            with Session(self.engine) as session:
                session.add(Conversation(username=username, conversation_id=conversation_id))
                session.flush()
                session.add(ConversationStatusChange(username=username, conversation_id=conversation_id,
                                                     status="open", created_at=created_at))
                session.commit()
                print(f"Created Chatbot Conversation with id: {conversation_id} with username: {username}")
                return conversation_id
        except Exception as e:
            print("Failed to insert chatbot conversation:", e)
            return None

    def get_conversation_status(self, username, conversation_id):
        return self.get_last_status(username, conversation_id)

    def get_chat_bot_state(self, username, conversation_id):
        with Session(self.engine) as session:
            statement = select(ConversationState.chat_bot_state).where(
                ConversationState.username == username, ConversationState.conversation_id == conversation_id)
            chat_bot_state = session.exec(statement).first()
            return chat_bot_state or {}

    def update_chat_bot_state(self, username, conversation_id, chat_bot_state):
        # A single upsert instead of reading the row and then updating or inserting it
        state = chat_bot_state.model_dump(mode="json")
        statement = insert(ConversationState).values(username=username, conversation_id=conversation_id,
                                                     chat_bot_state=state)
        statement = statement.on_conflict_do_update(index_elements=["username", "conversation_id"],
                                                    set_={"chat_bot_state": statement.excluded.chat_bot_state})
        try:
            with Session(self.engine) as session:
                session.exec(statement)
                session.commit()
                print(f"\nSaved {username},{conversation_id}'s state")
                return True
        except Exception as e:
            print("Failed to save chatbot state:", e)
            return False

    def add_message(self, username, conversation_id, message_data):
        message = ConversationMessage(username=username, conversation_id=conversation_id,
                                      message_id=message_data.get("message_id"), sender=message_data["sender"],
                                      message=message_data["message"], sent_at=message_data.get("sent_at"))
        try:
            with Session(self.engine) as session:
                session.add(message)
                session.commit()
                print("\nAdded message to conversation:", conversation_id)
                return True
        except Exception as e:
            print("Failed to add message to conversation:", e)
            return False

    def add_close_status(self, username, conversation_id, closed_by, close_reason, closed_at):
        status = ConversationStatusChange(username=username, conversation_id=conversation_id, status="closed",
                                          closed_by=closed_by, close_reason=close_reason, closed_at=closed_at)
        try:
            with Session(self.engine) as session:
                session.add(status)
                session.commit()
                print("\nClosed the conversation:", conversation_id)
                return True
        except Exception as e:
            print("Failed to close conversation:", e)
            return False

    def get_last_status(self, username, conversation_id):
        with Session(self.engine) as session:
            statement = select(ConversationStatusChange).where(
                ConversationStatusChange.username == username,
                ConversationStatusChange.conversation_id == conversation_id,
            ).order_by(ConversationStatusChange.id.desc()).limit(1)
            status = session.exec(statement).first()
            return status.as_dict() if status else None

    def get_message_history(self, username, conversation_id):
        with Session(self.engine) as session:
            statement = select(ConversationMessage.sender, ConversationMessage.message).where(
                ConversationMessage.username == username,
                ConversationMessage.conversation_id == conversation_id,
            ).order_by(ConversationMessage.id)
            return [(sender, message) for sender, message in session.exec(statement).all()]

    def try_acquire_turn_lock(self, username, conversation_id, hold_seconds):
        """Takes the conversation's turn lock if it is free or has expired. Returns its token, or None if it's held."""
        token = uuid.uuid4().hex
        # The database's clock decides expiry, so servers with different clocks agree on it
        locked_until = func.now() + timedelta(seconds=hold_seconds)
        statement = insert(ConversationTurnLock).values(username=username, conversation_id=conversation_id,
                                                        token=token, locked_until=locked_until)
        statement = statement.on_conflict_do_update(
            index_elements=["username", "conversation_id"],
            set_={"token": statement.excluded.token, "locked_until": statement.excluded.locked_until},
            where=ConversationTurnLock.locked_until < func.now(),
        ).returning(ConversationTurnLock.token)
        with Session(self.engine) as session:
            acquired = session.exec(statement).first()
            session.commit()
        return token if acquired else None

    def acquire_turn_lock(self, username, conversation_id):
        """Waits up to turn_lock_wait_seconds for the conversation's turn lock. Returns its token, or None."""
        deadline = time.monotonic() + self.settings.turn_lock_wait_seconds
        while True:
            token = self.try_acquire_turn_lock(username, conversation_id, self.settings.turn_lock_seconds)
            if token is not None or time.monotonic() >= deadline:
                return token
            time.sleep(self.TURN_LOCK_POLL_SECONDS)

    def release_turn_lock(self, username, conversation_id, token):
        # Only deletes the lock this turn took, not one another turn took after this one's expired
        statement = delete(ConversationTurnLock).where(ConversationTurnLock.username == username,
                                                       ConversationTurnLock.conversation_id == conversation_id,
                                                       ConversationTurnLock.token == token)
        with Session(self.engine) as session:
            session.exec(statement)
            session.commit()

    # Users and logins

    def record_login(self, username):
        with Session(self.engine) as session:
            session.add(LoginEvent(username=username))
            session.commit()

    def record_turn(self, llm_outcome, first_reply_ms, full_reply_ms, completed):
        with Session(self.engine) as session:
            session.add(TurnMetric(llm_outcome=llm_outcome, first_reply_ms=first_reply_ms,
                                   full_reply_ms=full_reply_ms, completed=completed))
            session.commit()

    def create_user(self, username, password_hash):
        """Returns False if the user already exists."""
        statement = insert(User).values(username=username, password_hash=password_hash)
        statement = statement.on_conflict_do_nothing(index_elements=["username"]).returning(User.username)
        with Session(self.engine) as session:
            created = session.exec(statement).first()
            session.commit()
        return created is not None

    def set_user_password(self, username, password_hash):
        """Also lifts a lockout. Returns False if there is no such user."""
        statement = update(User).where(User.username == username).values(
            password_hash=password_hash, failed_logins=0, locked_until=None).returning(User.username)
        with Session(self.engine) as session:
            changed = session.exec(statement).first()
            session.commit()
        return changed is not None

    def delete_user(self, username):
        with Session(self.engine) as session:
            deleted = session.exec(delete(User).where(User.username == username).returning(User.username)).first()
            session.commit()
        return deleted is not None

    def list_users(self):
        with Session(self.engine) as session:
            return [(user.username, user.locked_until) for user in session.exec(select(User).order_by(User.username))]

    def get_user(self, username):
        with Session(self.engine) as session:
            return session.get(User, username)

    def is_user_locked(self, username):
        statement = select(User.username).where(User.username == username, User.locked_until > func.now())
        with Session(self.engine) as session:
            return session.exec(statement).first() is not None

    def record_failed_login(self, username, max_failures, lockout_minutes):
        """Counts a wrong password, and locks the user out at max_failures in a row. One statement, so processes
        counting at the same time can't lose an attempt."""
        # A lockout that has ended gives a fresh set of attempts
        failures = case((User.locked_until < func.now(), 1), else_=User.failed_logins + 1)
        statement = update(User).where(User.username == username).values(
            failed_logins=failures,
            locked_until=case((failures >= max_failures, func.now() + timedelta(minutes=lockout_minutes)),
                              else_=User.locked_until))
        with Session(self.engine) as session:
            session.exec(statement)
            session.commit()

    def record_successful_login(self, username):
        with Session(self.engine) as session:
            session.exec(update(User).where(User.username == username).values(failed_logins=0, locked_until=None))
            session.commit()

if __name__ == "__main2__":
    relational_database = RelationalDatabase.get_instance()
    conversation_status = relational_database.get_conversation_status(username="jerry.mouse", conversation_id="CONV#20260906172340")
    print("conversation_status", conversation_status)
    print("type(conversation_status):", type(conversation_status))
    initial_data = relational_database.get_chat_bot_state(username="jerry.mouse",
                                                            conversation_id="CONV#20260906172340")
    chat_bot_state = ChatBotState()
    current_chat_bot_state = chat_bot_state.model_copy(update=initial_data, deep=True)
    print("current_chat_bot_state", current_chat_bot_state)
    current_chat_bot_state.primary_focus_intent = "CHANGE_DELIVERY_ADDRESS"
    relational_database.update_chat_bot_state(username="jerry.mouse", conversation_id="CONV#20260906172340",
                                              chat_bot_state=current_chat_bot_state)
    current_data = relational_database.get_chat_bot_state(username="jerry.mouse", conversation_id="CONV#20260906172340")
    print("current_data", current_data)

if __name__ == "__main3__":
    relational_database = RelationalDatabase.get_instance()
    username = "jerry.mouse"
    conversation_id = "CONV#20260906172340"
    message_data = {
        "message_id": "sys-msg-1788855942-0",
        "message": "I'm checking with the backend ...",
        "sender": "System",
        "sent_at": "2026-09-08T11:38:49Z"
    }
    status = relational_database.add_message(username, conversation_id, message_data)
    print("status", status)

if __name__ == "__main__":
    relational_database = RelationalDatabase.get_instance()
    username = "jerry.mouse"
    conversation_id = "CONV#20260906172340"
    message_history = relational_database.get_message_history(username, conversation_id)
    print("message_history:", message_history)
