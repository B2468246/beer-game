"""Who may do what: the instructor access code, session owner tokens and player secrets.

- Instructor: when BEERGAME_ACCESS_CODE is set, every instructor request carries it in
  the X-Access-Code header. Creating a session returns an owner token; the browser
  keeps it and sends it in X-Owner-Token. Only its holder can see or change the session.
- Student: joining returns a player secret; the browser keeps it and sends it in
  X-Player-Secret. Every student action needs it.
- The WebSocket cannot send headers, so its first message carries the same values.

Only SHA-256 hashes of owner tokens and player secrets are stored.

The server's Anthropic key (ANTHROPIC_API_KEY) is used only if an access code is set or
BEERGAME_LOCAL=1 (a local run). Otherwise anyone who finds the site could spend it, so
the AI modes stay off. With BEERGAME_ALLOW_UI_KEY=1 an instructor may enter their own
key, which is kept in memory for their sessions only.
"""

import hashlib
import hmac
import os
import secrets
import time
from dataclasses import dataclass
from typing import Optional

from .config import env_flag

ACCESS_CODE_HEADER = "X-Access-Code"
OWNER_TOKEN_HEADER = "X-Owner-Token"
OWNER_TOKENS_HEADER = "X-Owner-Tokens"
PLAYER_SECRET_HEADER = "X-Player-Secret"

# Wrong access codes allowed per client address within the window.
MAX_FAILED_LOGINS = 10
FAILED_LOGIN_WINDOW_SECONDS = 600


@dataclass(frozen=True)
class Viewer:
    """Who is asking: the session's instructor (player_id None) or one of its players."""
    player_id: Optional[str] = None

    @property
    def is_instructor(self) -> bool:
        return self.player_id is None


INSTRUCTOR = Viewer()


@dataclass(frozen=True)
class AccessPolicy:
    access_code: Optional[str] = None
    local: bool = False
    allow_ui_key: bool = False
    server_key_set: bool = False

    @classmethod
    def from_env(cls) -> "AccessPolicy":
        return cls(access_code=os.environ.get("BEERGAME_ACCESS_CODE", "").strip() or None,
                   local=env_flag("BEERGAME_LOCAL"),
                   allow_ui_key=env_flag("BEERGAME_ALLOW_UI_KEY"),
                   server_key_set=bool(os.environ.get("ANTHROPIC_API_KEY", "").strip()))

    @property
    def code_required(self) -> bool:
        return self.access_code is not None

    @property
    def server_key_usable(self) -> bool:
        """The server key may be spent only behind an access code or on a local run."""
        return self.server_key_set and (self.code_required or self.local)

    def code_matches(self, given: Optional[str]) -> bool:
        if not self.code_required:
            return True
        return hmac.compare_digest((given or "").encode(), self.access_code.encode())

    def ai_unavailable_reason(self) -> str:
        """Why the AI modes are off, for the instructor."""
        own_key = " You can enter your own Anthropic API key on the sign-in screen."
        if self.server_key_set and not self.server_key_usable:
            reason = ("AI agents are switched off: this server has an Anthropic API key but no "
                      "instructor access code (BEERGAME_ACCESS_CODE), so the key is not used.")
            return reason + (own_key if self.allow_ui_key else "")
        if self.allow_ui_key:
            return "AI agents need an Anthropic API key." + own_key
        return "AI agents are not available: this server has no Anthropic API key. The human mode works."


_policy = AccessPolicy()


def configure(policy: AccessPolicy) -> None:
    """Set the policy at startup; wrong-code counts start from zero."""
    global _policy, _limiter
    _policy = policy
    _limiter = LoginLimiter()


def policy() -> AccessPolicy:
    return _policy


# ── Tokens and secrets ───────────────────────────────────────────────────────

def new_secret() -> str:
    return secrets.token_urlsafe(24)


def secret_hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def secret_matches(secret: Optional[str], stored_hash: Optional[str]) -> bool:
    if not secret or not stored_hash:
        return False
    return hmac.compare_digest(secret_hash(secret), stored_hash)


def owns(snapshot: dict, owner_token: Optional[str]) -> bool:
    return secret_matches(owner_token, snapshot.get("owner_token_hash"))


def player_for_secret(snapshot: dict, player_secret: Optional[str]) -> Optional[str]:
    """The id of the session's player holding `player_secret`, or None."""
    if not player_secret:
        return None
    wanted = secret_hash(player_secret)
    for player_id, player in snapshot.get("players", {}).items():
        if hmac.compare_digest(wanted, player.get("secret_hash") or ""):
            return player_id
    return None


# ── Wrong access codes ───────────────────────────────────────────────────────

class LoginLimiter:
    """Counts wrong access codes per client address and blocks after too many."""

    def __init__(self):
        self._failures: dict[str, list[float]] = {}

    def _recent(self, client: str) -> list[float]:
        cutoff = time.monotonic() - FAILED_LOGIN_WINDOW_SECONDS
        recent = [t for t in self._failures.get(client, []) if t > cutoff]
        if recent:
            self._failures[client] = recent
        else:
            self._failures.pop(client, None)
        return recent

    def blocked(self, client: str) -> bool:
        return len(self._recent(client)) >= MAX_FAILED_LOGINS

    def failed(self, client: str) -> None:
        self._recent(client)
        self._failures.setdefault(client, []).append(time.monotonic())


_limiter = LoginLimiter()


class AccessDenied(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def verify_access_code(given: Optional[str], client: str) -> None:
    """Raise AccessDenied unless the access code is right (or none is required)."""
    if _limiter.blocked(client):
        raise AccessDenied(429, "Too many wrong access codes. Try again in a few minutes.")
    if not _policy.code_matches(given):
        if given:
            _limiter.failed(client)
        raise AccessDenied(401, "The instructor access code is missing or wrong.")


def client_address(headers, peer: Optional[str]) -> str:
    """The caller's address. Behind a proxy (Render) the last X-Forwarded-For entry is
    the one the proxy added; earlier entries can be set by the client."""
    forwarded = headers.get("x-forwarded-for", "")
    hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
    return hops[-1] if hops else (peer or "unknown")
