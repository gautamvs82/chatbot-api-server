"""A web page for chatting with the chatbot, served together with a proxy to the chatbot API.

The browser only talks to this app, so the API needs no CORS settings for it. Run it with:

    uv run python -m chatbot.web [--host HOST] [--port PORT] [--api-url URL] [--ssl-certfile F --ssl-keyfile F]
"""
import argparse
import ssl
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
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
    # A reply can wait for the previous message in its conversation and then for the LLM
    api_timeout_seconds: float = 300


def api_ssl_context(ca_cert: str | None) -> ssl.SSLContext:
    # Verifies the API's certificate and its host name. With ca_cert, only certificates it vouches for are trusted.
    return ssl.create_default_context(cafile=ca_cert) if ca_cert else ssl.create_default_context()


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

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request):
        client: httpx.AsyncClient = request.app.state.client
        upstream_request = client.build_request(
            request.method, "/api/" + path, params=request.query_params, content=await request.body(),
            headers={k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP})
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as e:
            print("Chatbot API unreachable:", repr(e))
            return JSONResponse(status_code=502, content={"detail": "The chatbot server can't be reached"})
        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP}
        if upstream.headers.get("content-type", "").startswith("text/event-stream"):
            # Pass each event on as it arrives, instead of waiting for the whole reply
            headers["X-Accel-Buffering"] = "no"
            return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code, headers=headers,
                                     media_type="text/event-stream", background=_Close(upstream))
        try:
            body = await upstream.aread()
        finally:
            await upstream.aclose()
        return Response(body, status_code=upstream.status_code, headers=headers)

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
    uvicorn.run(create_app(api_url=args.api_url, ca_cert=args.api_ca_cert), host=args.host, port=args.port, **tls)



if __name__ == "__main__":
    main()
