"""Authentification légère par code d'accès et session signée (Option A sécurisée)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import defaultdict
from threading import Lock

SESSION_COOKIE_NAME = "griot_session"
DEFAULT_SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 jours


class AccessGuard:
    """Vérifie le code d'accès, signe les cookies de session et limite les tentatives."""

    def __init__(
        self,
        access_code: str | None,
        session_secret: str | None = None,
        session_ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        max_attempts: int = 5,
        lockout_seconds: int = 60,
    ) -> None:
        self.access_code = (access_code or "").strip()
        raw_secret = (session_secret or "").strip()
        if raw_secret:
            self._signing_key = raw_secret.encode("utf-8")
        elif self.access_code:
            # Dérive une clé stable liée au code d'accès si GRIOT_SESSION_SECRET n'est pas fourni
            self._signing_key = hashlib.sha256(
                f"griot-ia-session::{self.access_code}".encode("utf-8")
            ).digest()
        else:
            self._signing_key = secrets.token_bytes(32)

        self.session_ttl_seconds = session_ttl_seconds
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._failures: dict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.access_code)

    def is_rate_limited(self, client_key: str) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            recent = [ts for ts in self._failures[client_key] if now - ts < self.lockout_seconds]
            self._failures[client_key] = recent
            if len(recent) >= self.max_attempts:
                retry_after = max(1, int(self.lockout_seconds - (now - recent[0])))
                return True, retry_after
            return False, 0

    def record_failure(self, client_key: str) -> None:
        now = time.time()
        with self._lock:
            recent = [ts for ts in self._failures[client_key] if now - ts < self.lockout_seconds]
            recent.append(now)
            self._failures[client_key] = recent

    def clear_failures(self, client_key: str) -> None:
        with self._lock:
            self._failures.pop(client_key, None)

    def verify_code(self, candidate: str) -> bool:
        if not self.enabled:
            return True
        return hmac.compare_digest(
            candidate.strip().encode("utf-8"),
            self.access_code.encode("utf-8"),
        )

    def create_session_token(self) -> str:
        issued_at = str(int(time.time()))
        nonce = secrets.token_hex(12)
        payload = f"{issued_at}.{nonce}"
        sig = hmac.new(self._signing_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_session_token(self, token: str | None) -> bool:
        if not self.enabled:
            return True
        if not token or token.count(".") != 2:
            return False
        issued_str, nonce, sig = token.split(".", 2)
        if not issued_str.isdigit() or not nonce or not sig:
            return False
        issued_at = int(issued_str)
        if time.time() - issued_at > self.session_ttl_seconds:
            return False
        payload = f"{issued_str}.{nonce}"
        expected_sig = hmac.new(self._signing_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected_sig)
