"""Passwords and access tokens for the API.

Users log in with a username and password (POST /api/login) and get a short-lived signed token (a JWT). Every other
endpoint of the API needs it in an "Authorization: Bearer <token>" header, and the token's subject is the user: a
username in a request body that differs from it is refused.
"""
import base64
import hashlib
import hmac
import secrets
import time

import jwt
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ALGORITHM = "HS256"
ISSUER = "chatbot-api"
MIN_PASSWORD_LENGTH = 8
MIN_SECRET_LENGTH = 32

# scrypt, as in the standard library: memory-hard, so guessing passwords on a GPU costs a lot
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_prefix="AUTH_")

    # Signs the access tokens, so anyone who has it can make a token for any user. Required, at least 32 characters:
    # make one with `openssl rand -hex 32`. Every API server process must have the same one.
    secret: str = Field(min_length=MIN_SECRET_LENGTH)
    # How long a token works after login. There is no way to take one back before it ends, so keep it short.
    token_minutes: int = Field(default=60, ge=1)
    # Wrong passwords in a row after which the user is locked out, and for how long
    max_failed_logins: int = Field(default=5, ge=1)
    lockout_minutes: int = Field(default=15, ge=1)


def get_auth_settings() -> AuthSettings:
    return AuthSettings()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    return "scrypt$%d$%d$%d$%s$%s" % (SCRYPT_N, SCRYPT_R, SCRYPT_P, base64.b64encode(salt).decode(),
                                       base64.b64encode(digest).decode())


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                                dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Checked against when the user doesn't exist, so a login takes as long for an unknown user as for a wrong password
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def verify_unknown_user():
    verify_password("x", _DUMMY_HASH)


def validate_new_password(password: str):
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError("The password must have at least %d characters" % MIN_PASSWORD_LENGTH)


def create_access_token(username: str, secret: str, minutes: int) -> tuple[str, int]:
    """Returns the token and the seconds it works for."""
    now = int(time.time())
    payload = {"sub": username, "iss": ISSUER, "iat": now, "exp": now + minutes * 60, "jti": secrets.token_hex(8)}
    return jwt.encode(payload, secret, algorithm=ALGORITHM), minutes * 60


def decode_access_token(token: str, secret: str) -> str:
    """Returns the username in a valid token. Raises jwt.InvalidTokenError for a forged, altered or expired one."""
    # Only HS256 is accepted, so a token that names another algorithm, such as "none", is refused
    claims = jwt.decode(token, secret, algorithms=[ALGORITHM], issuer=ISSUER,
                        options={"require": ["exp", "sub", "iss"]})
    username = claims["sub"]
    if not isinstance(username, str) or not username:
        raise jwt.InvalidTokenError("no subject")
    return username
