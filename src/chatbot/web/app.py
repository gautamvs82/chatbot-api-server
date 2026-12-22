"""A web page for chatting with the chatbot, served together with a proxy to the chatbot API.

The browser only talks to this app, so the API needs no CORS settings for it. Run it with:

    uv run python -m chatbot.web [--host HOST] [--port PORT] [--api-url URL] [--ssl-certfile F --ssl-keyfile F]
"""
import argparse
import secrets
import ssl
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9233

# Headers that describe one hop only, so they aren't passed on by the proxy
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host", "te",
              "trailer", "upgrade", "proxy-authenticate", "proxy-authorization"}


class WebSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="CHATBOT_WEB_")

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    # The chatbot API server this app passes the browser's requests on to
    api_url: str = "http://localhost:5090"
    # A certificate (or CA certificate) file to trust for an https API server, e.g. its self-signed certificate. Empty:
    # the system's trusted authorities. The API's certificate is always checked.
    api_ca_cert: str = ""
    # A certificate and its private key to serve this app over HTTPS. Both or neither; neither means plain HTTP.
    ssl_certfile: str = ""
    ssl_keyfile: str = ""
    # Whether the session cookie is only sent over HTTPS. Empty: when the page itself is served over HTTPS. Set it to
    # true when a TLS proxy in front of this app serves the page.
    cookie_secure: bool | None = None
    # A reply can wait for the previous message in its conversation and then for the LLM
    api_timeout_seconds: float = 300


def api_ssl_context(ca_cert: str | None) -> ssl.SSLContext:
    # Verifies the API's certificate and its host name. With ca_cert, only certificates it vouches for are trusted.
    return ssl.create_default_context(cafile=ca_cert) if ca_cert else ssl.create_default_context()


SESSION_COOKIE = "chatbot_session"
# Headers of the browser's request that the API must never get from it: the API only trusts the token added here
BROWSER_ONLY = {"cookie", "authorization", "origin", "referer"}


class Session:
    def __init__(self, username: str, token: str, expires_at: float):
        self.username, self.token, self.expires_at = username, token, expires_at


class SessionStore:
    """Logged-in users, in memory: a restart logs everyone out, and this app must run as one process. The API's token
    stays here. The browser only gets an unguessable session id in an HttpOnly cookie."""

    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, username: str, token: str, lifetime_seconds: float) -> str:
        session_id = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._sessions = {k: v for k, v in self._sessions.items() if v.expires_at > now}
            self._sessions[session_id] = Session(username, token, now + lifetime_seconds)
        return session_id

    def get(self, session_id: str | None) -> Session | None:
        with self._lock:
            session = self._sessions.get(session_id or "")
            if session and session.expires_at <= time.monotonic():
                del self._sessions[session_id]
                return None
            return session

    def delete(self, session_id: str | None):
        with self._lock:
            self._sessions.pop(session_id or "", None)


class LoginForm(BaseModel):
    username: str
    password: str


def create_app(api_url: str | None = None, timeout: float | None = None, transport=None,
               ca_cert: str | None = None) -> FastAPI:
    settings = WebSettings()
    base_url = (api_url or settings.api_url).rstrip("/")
    ca_cert = ca_cert if ca_cert is not None else settings.api_ca_cert
    if base_url.startswith("http://") and urlparse(base_url).hostname not in ("localhost", "127.0.0.1", "::1"):
        print("WARNING: %s is plain HTTP: messages travel unencrypted. Use an https:// URL." % base_url)
    api_timeout = timeout or settings.api_timeout_seconds

    @asynccontextmanager
    async def lifespan(_app):
        _app.state.sessions = SessionStore()
        async with httpx.AsyncClient(base_url=base_url, transport=transport, verify=api_ssl_context(ca_cert),
                                     timeout=httpx.Timeout(api_timeout, connect=5)) as client:
            _app.state.client = client
            yield

    app = FastAPI(title="Chatbot web app", lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    def same_origin(request: Request) -> bool:
        # A page on another site can make the browser send our cookie, but not forge these headers (CSRF)
        if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            return False
        origin = request.headers.get("origin")
        return origin is None or urlparse(origin).netloc == request.headers.get("host")

    def cookie_secure(request: Request) -> bool:
        if settings.cookie_secure is not None:
            return settings.cookie_secure
        return request.url.scheme == "https"

    def end_session(request: Request, response):
        request.app.state.sessions.delete(request.cookies.get(SESSION_COOKIE))
        response.delete_cookie(SESSION_COOKIE, path="/")

    @app.post("/auth/login")
    async def login(form: LoginForm, request: Request):
        if not same_origin(request):
            return JSONResponse(status_code=403, content={"detail": "Cross-site request refused"})
        client: httpx.AsyncClient = request.app.state.client
        try:
            upstream = await client.post("/api/login", json={"username": form.username, "password": form.password})
        except httpx.HTTPError as e:
            print("Chatbot API unreachable:", repr(e))
            return JSONResponse(status_code=502, content={"detail": "The chatbot server can't be reached"})
        if upstream.status_code in (401, 403, 429):
            return JSONResponse(status_code=401, content={"detail": "Invalid username or password"})
        if upstream.status_code != 200:
            print("Login failed upstream:", upstream.status_code)
            return JSONResponse(status_code=502, content={"detail": "The chatbot server couldn't log you in"})
        data = upstream.json()
        # Whatever session came with the request ends: a login never keeps an older session id
        request.app.state.sessions.delete(request.cookies.get(SESSION_COOKIE))
        session_id = request.app.state.sessions.create(data["username"], data["access_token"], data["expires_in"])
        response = JSONResponse({"username": data["username"]})
        response.set_cookie(SESSION_COOKIE, session_id, max_age=int(data["expires_in"]), httponly=True,
                            samesite="strict", secure=cookie_secure(request), path="/")
        return response

    @app.post("/auth/logout")
    async def logout(request: Request):
        if not same_origin(request):
            return JSONResponse(status_code=403, content={"detail": "Cross-site request refused"})
        response = JSONResponse({"detail": "Logged out"})
        end_session(request, response)
        return response

    @app.get("/auth/me")
    async def me(request: Request):
        session = request.app.state.sessions.get(request.cookies.get(SESSION_COOKIE))
        if session is None:
            return JSONResponse(status_code=401, content={"detail": "Not logged in"})
        return {"username": session.username}

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request):
        if path == "login":
            # Only /auth/login, so the API's token never goes to the browser
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        if request.method != "GET" and not same_origin(request):
            return JSONResponse(status_code=403, content={"detail": "Cross-site request refused"})
        session = request.app.state.sessions.get(request.cookies.get(SESSION_COOKIE))
        if session is None:
            response = JSONResponse(status_code=401, content={"detail": "Not logged in"})
            response.delete_cookie(SESSION_COOKIE, path="/")
            return response
        client: httpx.AsyncClient = request.app.state.client
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP | BROWSER_ONLY}
        headers["Authorization"] = "Bearer " + session.token
        upstream_request = client.build_request(
            request.method, "/api/" + path, params=request.query_params, content=await request.body(),
            headers=headers)
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as e:
            print("Chatbot API unreachable:", repr(e))
            return JSONResponse(status_code=502, content={"detail": "The chatbot server can't be reached"})
        response_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP}
        if upstream.status_code == 401:
            # The API no longer accepts the token (it expired, or the signing secret changed): log in again
            await upstream.aclose()
            response = JSONResponse(status_code=401, content={"detail": "Not logged in"})
            end_session(request, response)
            return response
        if upstream.headers.get("content-type", "").startswith("text/event-stream"):
            # Pass each event on as it arrives, instead of waiting for the whole reply
            response_headers["X-Accel-Buffering"] = "no"
            return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code,
                                     headers=response_headers, media_type="text/event-stream",
                                     background=_Close(upstream))
        try:
            body = await upstream.aread()
        finally:
            await upstream.aclose()
        return Response(body, status_code=upstream.status_code, headers=response_headers)

    return app


class _Close:
    # A background task, so the upstream connection closes when the browser's stream ends or disconnects
    def __init__(self, response: httpx.Response):
        self.response = response

    async def __call__(self):
        await self.response.aclose()


def main(argv=None):
    settings = WebSettings()
    parser = argparse.ArgumentParser(prog="chatbot.web", description="Web app for chatting with the chatbot.")
    parser.add_argument("--host", default=settings.host,
                        help="address to listen on (default: %(default)s, or CHATBOT_WEB_HOST)")
    parser.add_argument("--port", type=int, default=settings.port,
                        help="port to listen on (default: %(default)s, or CHATBOT_WEB_PORT)")
    parser.add_argument("--api-url", default=settings.api_url,
                        help="the chatbot API server (default: %(default)s, or CHATBOT_WEB_API_URL)")
    parser.add_argument("--api-ca-cert", default=settings.api_ca_cert,
                        help="certificate file to trust for an https API server, e.g. deploy/certs/server.crt "
                             "(default: the system's, or CHATBOT_WEB_API_CA_CERT)")
    parser.add_argument("--ssl-certfile", default=settings.ssl_certfile,
                        help="certificate to serve this app over HTTPS, with --ssl-keyfile "
                             "(default: plain HTTP, or CHATBOT_WEB_SSL_CERTFILE)")
    parser.add_argument("--ssl-keyfile", default=settings.ssl_keyfile,
                        help="the certificate's private key (or CHATBOT_WEB_SSL_KEYFILE)")
    args = parser.parse_args(argv)
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("--ssl-certfile and --ssl-keyfile must be given together")
    for name in ("ssl_certfile", "ssl_keyfile"):
        if getattr(args, name) and not Path(getattr(args, name)).is_file():
            parser.error("%s: no such file" % getattr(args, name))
    tls = {"ssl_certfile": args.ssl_certfile, "ssl_keyfile": args.ssl_keyfile} if args.ssl_certfile else {}
    # One process, whatever WEB_CONCURRENCY says (the API's image sets it): the sessions are kept in this process's memory
    uvicorn.run(create_app(api_url=args.api_url, ca_cert=args.api_ca_cert), host=args.host, port=args.port, workers=1,
                **tls)



if __name__ == "__main__":
    main()
