"""Who may do what: the instructor access code, session owner tokens and player secrets.

- Instructor: when BEERGAME_ACCESS_CODE is set, every instructor request carries it in
  the X-Access-Code header. Creating a session returns an owner token; the browser
  keeps it and sends it in X-Owner-Token. Only its holder can see or change the session.
- Student: joining returns a player secret; the browser keeps it and sends it in
  X-Player-Secret. Every student action needs it.
- The WebSocket cannot send headers, so its first message carries the same values.

Only SHA-256 hashes of owner tokens and player secrets are stored.

Wrong access codes are counted per client: per address for anyone, but per owner token
for a request that carries a valid one, so guesses by others on the same network (a
classroom) cannot lock the session's instructor out. Sign-in, the sessions list and a
new session have no session of their own: there the browser sends the owner tokens it
keeps (X-Owner-Tokens, newest first, at most as many as the server reads) and the first
valid one counts. A browser without any session
behind a blocked address has to wait until the block ends. The address is the
connection's peer; X-Forwarded-For is used only behind a trusted proxy
(BEERGAME_TRUST_PROXY=1, or Render, which sets RENDER), because any client can send
that header.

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

# Owner tokens and player secrets are 32 characters (new_secret). Longer values are
# never valid, so they are not hashed.
MAX_SECRET_CHARS = 64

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
    trust_proxy: bool = False

    @classmethod
    def from_env(cls) -> "AccessPolicy":
        return cls(access_code=os.environ.get("BEERGAME_ACCESS_CODE", "").strip() or None,
                   local=env_flag("BEERGAME_LOCAL"),
                   allow_ui_key=env_flag("BEERGAME_ALLOW_UI_KEY"),
                   server_key_set=bool(os.environ.get("ANTHROPIC_API_KEY", "").strip()),
                   trust_proxy=env_flag("BEERGAME_TRUST_PROXY") or env_flag("RENDER"))

    @property
    def code_required(self) -> bool:
        return self.access_code is not None

    @property
    def server_key_usable(self) -> bool:
        """The server key may be spent only behind an access code or on a local run."""
        return self.server_key_set and (self.code_required or self.local)

    @property
    def key_open_to_network(self) -> bool:
        """A local run whose server key needs no access code: anyone who reaches the
        server could spend the key (server.py then listens on this computer only)."""
        return self.local and self.server_key_set and not self.code_required

    def code_matches(self, given: object) -> bool:
        if not self.code_required:
            return True
        text = given if isinstance(given, str) else ""
        return hmac.compare_digest(text.encode(), self.access_code.encode())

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


def secret_matches(secret: object, stored_hash: Optional[str]) -> bool:
    if not isinstance(secret, str) or not secret or not stored_hash \
            or len(secret) > MAX_SECRET_CHARS:
        return False
    return hmac.compare_digest(secret_hash(secret), stored_hash)


def owns(snapshot: dict, owner_token: object) -> bool:
    return secret_matches(owner_token, snapshot.get("owner_token_hash"))


def owner_client(owner_token: str) -> str:
    """The client under which a session's instructor's wrong codes are counted."""
    return "owner:" + secret_hash(owner_token)


def player_for_secret(snapshot: dict, player_secret: object) -> Optional[str]:
    """The id of the session's player holding `player_secret`, or None."""
    if not isinstance(player_secret, str) or not player_secret \
            or len(player_secret) > MAX_SECRET_CHARS:
        return None
    wanted = secret_hash(player_secret)
    for player_id, player in snapshot.get("players", {}).items():
        if hmac.compare_digest(wanted, player.get("secret_hash") or ""):
            return player_id
    return None


# ── Wrong access codes ───────────────────────────────────────────────────────

class LoginLimiter:
    """Counts wrong access codes per client and blocks after too many."""

    # Clients remembered at most; beyond that the ones without recent failures, then
    # the oldest, are forgotten, so made-up addresses cannot fill the memory.
    MAX_TRACKED_CLIENTS = 10_000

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
        if client not in self._failures and len(self._failures) >= self.MAX_TRACKED_CLIENTS:
            self._prune()
        self._failures.setdefault(client, []).append(time.monotonic())

    def _prune(self) -> None:
        cutoff = time.monotonic() - FAILED_LOGIN_WINDOW_SECONDS
        recent = {client: [t for t in times if t > cutoff]
                  for client, times in self._failures.items()}
        self._failures = {client: times for client, times in recent.items() if times}
        excess = len(self._failures) - self.MAX_TRACKED_CLIENTS // 2
        if excess > 0:
            oldest = sorted(self._failures, key=lambda client: self._failures[client][-1])
            for client in oldest[:excess]:
                del self._failures[client]


_limiter = LoginLimiter()


class AccessDenied(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def verify_access_code(given: object, client: str) -> None:
    """Raise AccessDenied unless the access code is right (or none is required).

    `client` is the address, or owner_client() for a request with a valid owner token.
    """
    if _limiter.blocked(client):
        raise AccessDenied(429, "Too many wrong access codes. Try again in a few minutes.")
    if not _policy.code_matches(given):
        if given:
            _limiter.failed(client)
        raise AccessDenied(401, "The instructor access code is missing or wrong.")


def client_address(headers, peer: Optional[str]) -> str:
    """The caller's address: the connection's peer. Behind a trusted proxy the last
    X-Forwarded-For entry, the one the proxy added; earlier entries can be set by the
    client, and without a trusted proxy the whole header can."""
    if _policy.trust_proxy:
        forwarded = headers.get("x-forwarded-for", "")
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        if hops:
            return hops[-1]
    return peer or "unknown"
