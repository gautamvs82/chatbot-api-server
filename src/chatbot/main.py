import json
import threading
import time
from contextlib import asynccontextmanager

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import anyio
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask
import uvicorn

from .auth import (create_access_token, decode_access_token, get_auth_settings, verify_password,
                   verify_unknown_user)
from .chatbot_conversation import ChatBotConversation, warm_up_llm
from .config import ServerSettings
from .llm import get_llm_settings
from .relational_database import RelationalDatabase


def _warm_up_llm_in_background():
    # In a thread, so the server takes requests while the model loads. A turn that arrives first just waits for it.
    def warm_up():
        try:
            warm_up_llm()
        except Exception as e:
            print("LLM warm-up failed, the first turn will load the model instead:", e)
    threading.Thread(target=warm_up, name="llm-warm-up", daemon=True).start()


@asynccontextmanager
async def lifespan(_app):
    # Refuses to start without a signing secret, instead of serving an API anyone can log in to
    get_auth_settings()
    if get_llm_settings().warm_up:
        _warm_up_llm_in_background()
    yield


app = FastAPI(title="Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ServerSettings().cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/healthz")
def health():
    # For a load balancer or Kubernetes liveness check: the process is up and serving requests
    return {"status": "ok"}


@app.get("/readyz")
def ready():
    # For a readiness check: the server can reach the database, so it can take conversations. The LLM isn't checked,
    # since a turn falls back to the message's keywords without it.
    try:
        RelationalDatabase.get_instance().is_reachable()
    except Exception as e:
        print("Readiness check failed:", e)
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            content={"status": "unavailable", "database": "unreachable"})
    return {"status": "ready", "database": "ok"}


class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    username: str
    access_token: str
    token_type: str = "bearer"
    expires_in: int

UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}

def authenticated_user(request: Request) -> str:
    """The user the request's bearer token was made for. Nothing in the request body is trusted for this."""
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated", headers=UNAUTHORIZED)
    try:
        return decode_access_token(token.strip(), get_auth_settings().secret)
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token",
                            headers=UNAUTHORIZED)

def require_own_username(user: str, username: str):
    # Users only reach their own conversations, whatever username a request names
    if username != user:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Forbidden (The request is for another user's conversation)")

@app.post("/api/login", response_model=LoginResponse)
# A plain def, so FastAPI runs it in the threadpool: hashing a password takes a while
def login(request_payload: LoginRequest) -> LoginResponse:
    settings = get_auth_settings()
    database = RelationalDatabase.get_instance()
    user = database.get_user(request_payload.username)
    # One answer for an unknown user, a wrong password and a lockout, so none of them can be told apart
    invalid = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Invalid username or password, or the user is temporarily locked out",
                            headers=UNAUTHORIZED)
    if user is None:
        verify_unknown_user()
        raise invalid
    if database.is_user_locked(user.username):
        # Takes as long as checking a password, so the time doesn't tell a locked user from the others
        verify_unknown_user()
        raise invalid
    if not verify_password(request_payload.password, user.password_hash):
        database.record_failed_login(user.username, settings.max_failed_logins, settings.lockout_minutes)
        raise invalid
    database.record_successful_login(user.username)
    try:
        database.record_login(user.username)
    except Exception as e:
        # The dashboard misses a login, which matters less than the customer being unable to log in
        print("Couldn't record the login:", e)
    token, expires_in = create_access_token(user.username, settings.secret, settings.token_minutes)
    return LoginResponse(username=user.username, access_token=token, expires_in=expires_in)


async def record_turn_metrics(stream, started, llm_outcome):
    """Passes the reply stream on, and then records how it was handled and how long the customer waited for it.
    `started` is when the request arrived, so the wait includes queueing on the conversation's turn and the LLM call."""
    first_reply = None
    completed = False
    try:
        async for event in stream:
            if first_reply is None and _is_reply_message(event):
                first_reply = time.perf_counter() - started
            yield event
        completed = True
    finally:
        finished = time.perf_counter() - started
        # Shielded, since a client that disconnects cancels the stream and would otherwise cancel this too
        with anyio.CancelScope(shield=True):
            try:
                await stream.aclose()
                await run_in_threadpool(
                    RelationalDatabase.get_instance().record_turn, llm_outcome,
                    None if first_reply is None else round(first_reply * 1000),
                    round(finished * 1000) if completed else None, completed)
            except Exception as e:
                print("Couldn't record the turn's metrics:", e)


def _is_reply_message(event):
    try:
        return json.loads(event).get("event") == "message-update"
    except (TypeError, ValueError, AttributeError):
        return False


class CreateConversationRequest(BaseModel):
    username: str
    channel: str

class CreateConversationResponse(BaseModel):
    username: str
    conversation_id: str
    status: str
    created_at: str

class UpdateConversationRequest(BaseModel):
    username: str
    conversation_id: str
    message_id: str
    message: str
    sent_at: str

class CloseConversationRequest(BaseModel):
    username: str
    conversation_id: str
    closed_by: str
    close_reason: str

class CloseConversationResponse(BaseModel):
    username: str
    conversation_id: str
    closed_by: str
    close_reason: str
    closed_at: str

@app.post("/api/create-conversation", response_model=CreateConversationResponse)
def create_conversation(request_payload: CreateConversationRequest,
                        user: str = Depends(authenticated_user)) -> CreateConversationResponse:
    if request_payload is None or request_payload.username is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Bad Request")
    require_own_username(user, request_payload.username)
    try:
        chatbot_conversation = ChatBotConversation()
        conversation_id = chatbot_conversation.create(request_payload.username)
        if conversation_id is None or conversation_id=="":
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="Internal server error while creating a new conversation")
        conversation_status = chatbot_conversation.get_status(request_payload.username, conversation_id)
        if conversation_status is None or conversation_status["status"] != "open":
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="Internal server error while getting conversation status")
        return CreateConversationResponse(
            username=request_payload.username,
            conversation_id=conversation_id,
            status=conversation_status["status"],
            created_at=conversation_status["created_at"],
        )
    except Exception as e:
        print("Exception while creating a new conversation: ", e)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error while creating a new conversation")

@app.post("/api/update-conversation")
# A plain def, so FastAPI runs it in the threadpool: the database and the LLM calls in it block
def update_conversation(request_payload: UpdateConversationRequest, user: str = Depends(authenticated_user)):
    started = time.perf_counter()
    require_own_username(user, request_payload.username)
    if request_payload is None or request_payload.username is None or request_payload.conversation_id is None \
            or request_payload.message_id is None or request_payload.message is None or request_payload.sent_at is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Bad Request (Missing parameters)")
    try:
        chatbot_conversation = ChatBotConversation()
        if not chatbot_conversation.lock_turn(request_payload.username, request_payload.conversation_id):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                                detail="Conflict (The previous message in this conversation is still being processed)")
        try:
            if chatbot_conversation.is_closed(request_payload.username, request_payload.conversation_id):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Bad Request (Attempting to update a closed conversation)")
            chatbot_conversation.update(request_payload.username, request_payload.conversation_id, request_payload.message,
                                        request_payload.message_id, request_payload.sent_at)
        except BaseException:
            chatbot_conversation.unlock_turn(request_payload.username, request_payload.conversation_id)
            raise
        # The stream releases the turn lock when it ends. The background task also releases it if the client
        # disconnects before the stream starts.
        llm_outcome = chatbot_conversation.llm_outcome or "unknown"
        return EventSourceResponse(
            record_turn_metrics(
                chatbot_conversation.generate_responses(request_payload.username, request_payload.conversation_id),
                started, llm_outcome),
            background=BackgroundTask(chatbot_conversation.unlock_turn, request_payload.username,
                                      request_payload.conversation_id),
            # How the message was handled, for monitoring and benchmarks. See ChatBotConversation.llm_outcome.
            headers={"X-Chatbot-LLM": llm_outcome})
    except HTTPException as e:
        print("Exception while updating conversation: ", e)
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    except Exception as e:
        print("Exception while updating conversation: ", e)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error while updating conversation")

@app.post("/api/close-conversation", response_model=CloseConversationResponse)
# A plain def, so FastAPI runs its database calls in the threadpool
def close_conversation(request_payload: CloseConversationRequest,
                       user: str = Depends(authenticated_user)) -> CloseConversationResponse:
    require_own_username(user, request_payload.username)
    if request_payload is None or request_payload.username is None or request_payload.conversation_id is None \
            or request_payload.closed_by is None or request_payload.close_reason is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Bad Request (Missing parameters)")
    try:
        chatbot_conversation = ChatBotConversation()
        if chatbot_conversation.is_closed(request_payload.username, request_payload.conversation_id):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Bad Request (Attempting to close a closed conversation)")
        closed_at = chatbot_conversation.close(request_payload.username, request_payload.conversation_id,
                                                request_payload.closed_by, request_payload.close_reason)
        if closed_at:
            return CloseConversationResponse(username=request_payload.username,
                                             conversation_id=request_payload.conversation_id,
                                             closed_by=request_payload.closed_by,
                                             close_reason=request_payload.close_reason,
                                             closed_at=closed_at)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error while closing conversation")
    except HTTPException as e:
        print("Exception while close conversation: ", e)
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    except Exception as e:
        print("Exception while closing conversation: ", e)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error while updating conversation")


if __name__ == "__main__":
    uvicorn.run("chatbot.main:app", host="0.0.0.0", port=5090, reload=False)