import copy
import json
import logging
import math
import os
import threading
import time
import uuid
from typing import Optional
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict
import redis
from redis.exceptions import WatchError

load_dotenv()

_logger = logging.getLogger("bankvoiceai.state")

REDIS_KEY_PREFIX = "nidhivani:"
CHAT_HISTORY_MAX_MESSAGES = 50
CHAT_HISTORY_TTL_SECONDS = 86400  # 24 hours
VOICE_LOGIN_WINDOW_SECONDS = 300  # 5 minutes
DEFAULT_PENDING_TTL_SECONDS = 180


def _normalize_username(username: str) -> str:
    return (username or "").lower().strip()


def _redact_redis_url(raw_url: str) -> str:
    try:
        parsed = urlparse(raw_url)
        if parsed.password:
            netloc = parsed.hostname or ""
            if parsed.port:
                netloc = f"{netloc}:{parsed.port}"
            if parsed.username:
                netloc = f"{parsed.username}:***@{netloc}"
            else:
                netloc = f":***@{netloc}"
            return urlunparse(parsed._replace(netloc=netloc))
    except Exception:
        pass
    return "<redacted>"


def _is_valid_pending_payload(data: object) -> bool:
    """Validate that a pending transfer stores exact integer paise (legacy float entries are rejected)."""
    if not isinstance(data, dict):
        return False
    amt = data.get("amount_paise")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt > 0


def _default_pending_ttl() -> int:
    raw = os.getenv("PENDING_TRANSFER_TTL_SECONDS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_PENDING_TTL_SECONDS


class StateStore:
    """Common interface for short-lived session state (pending transfers, chat history, voice attempts)."""

    backend_name: str = "base"

    # --- Pending transfers ---
    def get_pending_transfer(self, username: str) -> Optional[dict]:
        raise NotImplementedError

    def has_pending_transfer(self, username: str) -> bool:
        return self.get_pending_transfer(username) is not None

    def set_pending_transfer(
        self,
        username: str,
        data: dict,
        ttl_seconds: Optional[int] = None,
        preserve_ttl: bool = False,
    ) -> None:
        raise NotImplementedError

    def delete_pending_transfer(self, username: str) -> bool:
        raise NotImplementedError

    def claim_pending_transfer(self, username: str, pending_id: Optional[str] = None) -> Optional[dict]:
        raise NotImplementedError

    def increment_pending_face_failures(self, username: str, pending_id: Optional[str] = None) -> Optional[int]:
        raise NotImplementedError

    # --- Chat histories ---
    def get_chat_history(self, username: str) -> list[BaseMessage]:
        raise NotImplementedError

    def append_chat_messages(
        self,
        username: str,
        *messages: BaseMessage,
        max_messages: int = CHAT_HISTORY_MAX_MESSAGES,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> list[BaseMessage]:
        raise NotImplementedError

    def replace_chat_history(
        self,
        username: str,
        messages: list[BaseMessage],
        max_messages: int = CHAT_HISTORY_MAX_MESSAGES,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> list[BaseMessage]:
        raise NotImplementedError

    def clear_chat_history(self, username: str) -> None:
        raise NotImplementedError

    # --- Voice-login attempts ---
    def count_voice_attempts(
        self,
        username: str,
        now_ts: Optional[float] = None,
        window_seconds: int = VOICE_LOGIN_WINDOW_SECONDS,
    ) -> int:
        raise NotImplementedError

    def record_voice_attempt(
        self,
        username: str,
        now_ts: Optional[float] = None,
        window_seconds: int = VOICE_LOGIN_WINDOW_SECONDS,
    ) -> int:
        raise NotImplementedError

    def clear_voice_attempts(self, username: str) -> None:
        raise NotImplementedError

    # --- Token revocation ---
    def revoke(self, jti: str, ttl_seconds: int) -> None:
        raise NotImplementedError

    def is_revoked(self, jti: str) -> bool:
        raise NotImplementedError

    # --- Per-user rate-limit counters ---
    def hit_rate_limit(
        self,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Increment fixed-window counter and return (allowed, retry_after_seconds)."""
        raise NotImplementedError

    def clear_all(self) -> None:
        raise NotImplementedError


class InMemoryStateStore(StateStore):
    """Thread-safe in-memory state store used when REDIS_URL is unset or optional fallback is active."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: dict[str, tuple[dict, float]] = {}
        self._chats: dict[str, tuple[list[dict], float]] = {}
        self._voice_attempts: dict[str, list[float]] = {}
        self._revoked: dict[str, float] = {}
        self._rate_limits: dict[tuple[str, str], tuple[int, float]] = {}

    def _purge_expired_pending(self, uname: str, now_mono: Optional[float] = None) -> None:
        now_val = time.monotonic() if now_mono is None else now_mono
        entry = self._pending.get(uname)
        if entry is not None and entry[1] <= now_val:
            del self._pending[uname]

    def _purge_expired_chat(self, uname: str, now_mono: Optional[float] = None) -> None:
        now_val = time.monotonic() if now_mono is None else now_mono
        entry = self._chats.get(uname)
        if entry is not None and entry[1] <= now_val:
            del self._chats[uname]

    def get_pending_transfer(self, username: str) -> Optional[dict]:
        uname = _normalize_username(username)
        with self._lock:
            self._purge_expired_pending(uname)
            entry = self._pending.get(uname)
            if entry is None:
                return None
            if not _is_valid_pending_payload(entry[0]):
                del self._pending[uname]
                return None
            return copy.deepcopy(entry[0])

    def set_pending_transfer(
        self,
        username: str,
        data: dict,
        ttl_seconds: Optional[int] = None,
        preserve_ttl: bool = False,
    ) -> None:
        uname = _normalize_username(username)
        now_mono = time.monotonic()
        with self._lock:
            expires_at = None
            if preserve_ttl:
                self._purge_expired_pending(uname, now_mono)
                existing = self._pending.get(uname)
                if existing is not None:
                    expires_at = existing[1]
            if expires_at is None:
                ttl = int(ttl_seconds if ttl_seconds is not None else _default_pending_ttl())
                expires_at = now_mono + max(1, ttl)
            self._pending[uname] = (copy.deepcopy(data), expires_at)

    def delete_pending_transfer(self, username: str) -> bool:
        uname = _normalize_username(username)
        with self._lock:
            self._purge_expired_pending(uname)
            return self._pending.pop(uname, None) is not None

    def claim_pending_transfer(self, username: str, pending_id: Optional[str] = None) -> Optional[dict]:
        uname = _normalize_username(username)
        with self._lock:
            self._purge_expired_pending(uname)
            entry = self._pending.get(uname)
            if entry is None:
                return None
            data = entry[0]
            if not _is_valid_pending_payload(data):
                del self._pending[uname]
                return None
            if pending_id is not None and data.get("pending_id") != pending_id:
                return None
            del self._pending[uname]
            return copy.deepcopy(data)

    def increment_pending_face_failures(self, username: str, pending_id: Optional[str] = None) -> Optional[int]:
        uname = _normalize_username(username)
        with self._lock:
            self._purge_expired_pending(uname)
            entry = self._pending.get(uname)
            if entry is None:
                return None
            data, expires_at = entry
            if pending_id is not None and data.get("pending_id") != pending_id:
                return None
            new_val = int(data.get("face_failures", 0)) + 1
            data["face_failures"] = new_val
            self._pending[uname] = (data, expires_at)
            return new_val

    def get_chat_history(self, username: str) -> list[BaseMessage]:
        uname = _normalize_username(username)
        with self._lock:
            self._purge_expired_chat(uname)
            entry = self._chats.get(uname)
            if entry is None:
                return []
            return list(messages_from_dict(copy.deepcopy(entry[0])))

    def append_chat_messages(
        self,
        username: str,
        *messages: BaseMessage,
        max_messages: int = CHAT_HISTORY_MAX_MESSAGES,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> list[BaseMessage]:
        uname = _normalize_username(username)
        with self._lock:
            current = self.get_chat_history(uname)
            current.extend(messages)
            return self.replace_chat_history(
                uname,
                current,
                max_messages=max_messages,
                ttl_seconds=ttl_seconds,
            )

    def replace_chat_history(
        self,
        username: str,
        messages: list[BaseMessage],
        max_messages: int = CHAT_HISTORY_MAX_MESSAGES,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> list[BaseMessage]:
        uname = _normalize_username(username)
        trimmed = list(messages)[-max_messages:] if max_messages > 0 else []
        serialized = messages_to_dict(trimmed)
        ttl = max(1, int(ttl_seconds))
        with self._lock:
            self._chats[uname] = (serialized, time.monotonic() + ttl)
        return list(messages_from_dict(serialized))

    def clear_chat_history(self, username: str) -> None:
        uname = _normalize_username(username)
        with self._lock:
            self._chats.pop(uname, None)

    def count_voice_attempts(
        self,
        username: str,
        now_ts: Optional[float] = None,
        window_seconds: int = VOICE_LOGIN_WINDOW_SECONDS,
    ) -> int:
        uname = _normalize_username(username)
        now_val = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            recent = [t for t in self._voice_attempts.get(uname, []) if now_val - t < window_seconds]
            if recent:
                self._voice_attempts[uname] = recent
            else:
                self._voice_attempts.pop(uname, None)
            return len(recent)

    def record_voice_attempt(
        self,
        username: str,
        now_ts: Optional[float] = None,
        window_seconds: int = VOICE_LOGIN_WINDOW_SECONDS,
    ) -> int:
        uname = _normalize_username(username)
        now_val = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            recent = [t for t in self._voice_attempts.get(uname, []) if now_val - t < window_seconds]
            recent.append(now_val)
            self._voice_attempts[uname] = recent
            return len(recent)

    def clear_voice_attempts(self, username: str) -> None:
        uname = _normalize_username(username)
        with self._lock:
            self._voice_attempts.pop(uname, None)

    def revoke(self, jti: str, ttl_seconds: int) -> None:
        if not jti:
            return
        ttl = max(1, int(ttl_seconds))
        with self._lock:
            self._revoked[jti] = time.monotonic() + ttl

    def is_revoked(self, jti: str) -> bool:
        if not jti:
            return True
        now_mono = time.monotonic()
        with self._lock:
            expires_at = self._revoked.get(jti)
            if expires_at is None:
                return False
            if expires_at <= now_mono:
                del self._revoked[jti]
                return False
            return True

    def hit_rate_limit(
        self,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        subj = _normalize_username(subject) or "_empty"
        key = (bucket, subj)
        now_mono = time.monotonic()
        win = max(1, int(window_seconds))
        with self._lock:
            entry = self._rate_limits.get(key)
            if entry is None or entry[1] <= now_mono:
                expires_at = now_mono + win
                count = 1
            else:
                count = entry[0] + 1
                expires_at = entry[1]
            self._rate_limits[key] = (count, expires_at)
            retry_after = max(1, int(math.ceil(expires_at - now_mono)))
            return (count <= limit), retry_after

    def clear_all(self) -> None:
        with self._lock:
            self._pending.clear()
            self._chats.clear()
            self._voice_attempts.clear()
            self._revoked.clear()
            self._rate_limits.clear()


class RedisStateStore(StateStore):
    """Redis-backed state store with prefixed keys, TTL expiry, and atomic WATCH/MULTI claim & updates."""

    backend_name = "redis"

    def __init__(self, client: redis.Redis, key_prefix: str = REDIS_KEY_PREFIX) -> None:
        self.client = client
        self.key_prefix = key_prefix

    @classmethod
    def from_url(cls, redis_url: str, key_prefix: str = REDIS_KEY_PREFIX) -> "RedisStateStore":
        client = redis.Redis.from_url(redis_url, decode_responses=True)
        return cls(client, key_prefix=key_prefix)

    def _pending_key(self, username: str) -> str:
        return f"{self.key_prefix}pending:{_normalize_username(username)}"

    def _chat_key(self, username: str) -> str:
        return f"{self.key_prefix}chat:{_normalize_username(username)}"

    def _voice_key(self, username: str) -> str:
        return f"{self.key_prefix}voice_attempts:{_normalize_username(username)}"

    def get_pending_transfer(self, username: str) -> Optional[dict]:
        key = self._pending_key(username)
        raw = self.client.get(key)
        if not raw:
            return None
        data = json.loads(raw)
        if not _is_valid_pending_payload(data):
            self.client.delete(key)
            return None
        return data

    def set_pending_transfer(
        self,
        username: str,
        data: dict,
        ttl_seconds: Optional[int] = None,
        preserve_ttl: bool = False,
    ) -> None:
        key = self._pending_key(username)
        payload = json.dumps(data)
        if preserve_ttl:
            remaining_ms = self.client.pttl(key)
            if remaining_ms is not None and remaining_ms > 0:
                self.client.set(key, payload, px=remaining_ms)
                return
        ttl = max(1, int(ttl_seconds if ttl_seconds is not None else _default_pending_ttl()))
        self.client.set(key, payload, ex=ttl)

    def delete_pending_transfer(self, username: str) -> bool:
        return bool(self.client.delete(self._pending_key(username)))

    def claim_pending_transfer(self, username: str, pending_id: Optional[str] = None) -> Optional[dict]:
        key = self._pending_key(username)
        for _ in range(16):
            try:
                with self.client.pipeline() as pipe:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    if not raw:
                        return None
                    data = json.loads(raw)
                    if not _is_valid_pending_payload(data):
                        pipe.multi()
                        pipe.delete(key)
                        pipe.execute()
                        return None
                    if pending_id is not None and data.get("pending_id") != pending_id:
                        return None
                    pipe.multi()
                    pipe.delete(key)
                    pipe.execute()
                    return data
            except WatchError:
                continue
        raise RuntimeError("Failed to atomically claim pending transfer due to contention.")

    def increment_pending_face_failures(self, username: str, pending_id: Optional[str] = None) -> Optional[int]:
        key = self._pending_key(username)
        for _ in range(16):
            try:
                with self.client.pipeline() as pipe:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    if not raw:
                        return None
                    data = json.loads(raw)
                    if pending_id is not None and data.get("pending_id") != pending_id:
                        return None
                    remaining_ms = pipe.pttl(key)
                    new_val = int(data.get("face_failures", 0)) + 1
                    data["face_failures"] = new_val
                    payload = json.dumps(data)
                    pipe.multi()
                    if remaining_ms is not None and remaining_ms > 0:
                        pipe.set(key, payload, px=remaining_ms)
                    else:
                        pipe.set(key, payload, ex=max(1, _default_pending_ttl()))
                    pipe.execute()
                    return new_val
            except WatchError:
                continue
        raise RuntimeError("Failed to increment pending face_failures due to contention.")

    def get_chat_history(self, username: str) -> list[BaseMessage]:
        raw = self.client.get(self._chat_key(username))
        if not raw:
            return []
        return list(messages_from_dict(json.loads(raw)))

    def append_chat_messages(
        self,
        username: str,
        *messages: BaseMessage,
        max_messages: int = CHAT_HISTORY_MAX_MESSAGES,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> list[BaseMessage]:
        key = self._chat_key(username)
        extra_dicts = messages_to_dict(list(messages))
        ttl = max(1, int(ttl_seconds))
        for _ in range(16):
            try:
                with self.client.pipeline() as pipe:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    current = json.loads(raw) if raw else []
                    combined = (current + extra_dicts)[-max_messages:] if max_messages > 0 else []
                    pipe.multi()
                    pipe.set(key, json.dumps(combined), ex=ttl)
                    pipe.execute()
                    return list(messages_from_dict(combined))
            except WatchError:
                continue
        raise RuntimeError("Failed to append chat history due to contention.")

    def replace_chat_history(
        self,
        username: str,
        messages: list[BaseMessage],
        max_messages: int = CHAT_HISTORY_MAX_MESSAGES,
        ttl_seconds: int = CHAT_HISTORY_TTL_SECONDS,
    ) -> list[BaseMessage]:
        trimmed = list(messages)[-max_messages:] if max_messages > 0 else []
        serialized = messages_to_dict(trimmed)
        ttl = max(1, int(ttl_seconds))
        self.client.set(self._chat_key(username), json.dumps(serialized), ex=ttl)
        return list(messages_from_dict(serialized))

    def clear_chat_history(self, username: str) -> None:
        self.client.delete(self._chat_key(username))

    def count_voice_attempts(
        self,
        username: str,
        now_ts: Optional[float] = None,
        window_seconds: int = VOICE_LOGIN_WINDOW_SECONDS,
    ) -> int:
        key = self._voice_key(username)
        now_val = time.time() if now_ts is None else float(now_ts)
        cutoff = now_val - window_seconds
        with self.client.pipeline() as pipe:
            pipe.zremrangebyscore(key, "-inf", cutoff)
            pipe.zcard(key)
            _, count = pipe.execute()
        return int(count)

    def record_voice_attempt(
        self,
        username: str,
        now_ts: Optional[float] = None,
        window_seconds: int = VOICE_LOGIN_WINDOW_SECONDS,
    ) -> int:
        key = self._voice_key(username)
        now_val = time.time() if now_ts is None else float(now_ts)
        cutoff = now_val - window_seconds
        member = f"{now_val:.6f}:{uuid.uuid4().hex[:8]}"
        ttl = max(1, int(window_seconds))
        with self.client.pipeline() as pipe:
            pipe.zremrangebyscore(key, "-inf", cutoff)
            pipe.zadd(key, {member: now_val})
            pipe.expire(key, ttl)
            pipe.zcard(key)
            _, _, _, count = pipe.execute()
        return int(count)

    def clear_voice_attempts(self, username: str) -> None:
        self.client.delete(self._voice_key(username))

    def _revoked_key(self, jti: str) -> str:
        return f"{self.key_prefix}revoked:{jti}"

    def _rate_limit_key(self, bucket: str, subject: str) -> str:
        subj = _normalize_username(subject) or "_empty"
        return f"{self.key_prefix}ratelimit:{bucket}:{subj}"

    def revoke(self, jti: str, ttl_seconds: int) -> None:
        if not jti:
            return
        ttl = max(1, int(ttl_seconds))
        self.client.set(self._revoked_key(jti), "1", ex=ttl)

    def is_revoked(self, jti: str) -> bool:
        if not jti:
            return True
        return bool(self.client.exists(self._revoked_key(jti)))

    def hit_rate_limit(
        self,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        key = self._rate_limit_key(bucket, subject)
        win = max(1, int(window_seconds))
        count = int(self.client.incr(key))
        if count == 1:
            self.client.expire(key, win)
            ttl = win
        else:
            ttl = self.client.ttl(key)
            if ttl is None or ttl < 0:
                self.client.expire(key, win)
                ttl = win
        return (count <= limit), max(1, int(ttl))

    def clear_all(self) -> None:
        keys = list(self.client.scan_iter(match=f"{self.key_prefix}*"))
        if keys:
            self.client.delete(*keys)


def _is_truthy(val: Optional[str], default: bool = True) -> bool:
    if val is None or not val.strip():
        return default
    return val.strip().lower() not in {"0", "false", "no", "off"}


def create_state_store(
    redis_url: Optional[str] = None,
    redis_required: Optional[bool] = None,
) -> StateStore:
    """
    Create and validate the application's state store backend.
    - When REDIS_URL is non-empty: connects and runs PING. Raises RuntimeError if unreachable
      unless REDIS_REQUIRED is explicitly set to 'false'.
    - When REDIS_URL is unset/empty: uses InMemoryStateStore and logs a warning.
    """
    effective_url = (os.getenv("REDIS_URL", "") if redis_url is None else redis_url).strip()
    if not effective_url:
        _logger.warning(
            "REDIS_URL is not set; using InMemoryStateStore (pending transfers, chat history, and voice-login attempts will not survive restarts)."
        )
        return InMemoryStateStore()

    required = _is_truthy(os.getenv("REDIS_REQUIRED"), default=True) if redis_required is None else bool(redis_required)
    safe_url = _redact_redis_url(effective_url)
    try:
        store = RedisStateStore.from_url(effective_url)
        if not store.client.ping():
            raise RuntimeError("Redis PING returned False")
        _logger.info("Connected to Redis state store (%s).", safe_url)
        return store
    except Exception as exc:
        if required:
            raise RuntimeError(
                f"Failed to connect to required Redis store at {safe_url}: {exc}"
            ) from exc
        _logger.warning(
            "Redis unavailable at %s (%s) and REDIS_REQUIRED=false; falling back to InMemoryStateStore.",
            safe_url,
            exc,
        )
        return InMemoryStateStore()


_store_lock = threading.Lock()
_state_store: Optional[StateStore] = None


def init_state_store(
    redis_url: Optional[str] = None,
    redis_required: Optional[bool] = None,
) -> StateStore:
    global _state_store
    store = create_state_store(redis_url=redis_url, redis_required=redis_required)
    with _store_lock:
        _state_store = store
    return store


def get_state_store() -> StateStore:
    global _state_store
    with _store_lock:
        if _state_store is None:
            _state_store = create_state_store()
        return _state_store


def set_state_store(store: StateStore) -> None:
    global _state_store
    with _store_lock:
        _state_store = store
