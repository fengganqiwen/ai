"""Local SQLite authentication for the medical RAG app."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator
from pathlib import Path


SESSION_COOKIE_NAME = "medical_rag_session"
SESSION_TTL_SECONDS = 12 * 60 * 60
REMEMBER_SESSION_TTL_SECONDS = 30 * 24 * 60 * 60
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.@-]{3,32}$")


@dataclass(frozen=True)
class AuthUser:
    id: int
    username: str


@dataclass(frozen=True)
class LoginResult:
    user: AuthUser
    session_token: str
    max_age: int | None


class AuthError(Exception):
    """Expected authentication failure that can be shown to the user."""


class AuthStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def init_db(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    last_login_at INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at)")

    def register(self, username: str, password: str, remember: bool) -> LoginResult:
        username = self._clean_username(username)
        self._validate_password(password)
        salt = secrets.token_hex(16)
        password_hash = self._hash_password(password, salt)
        now = int(time.time())

        try:
            with self._connection() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO users (username, password_hash, salt, created_at, last_login_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, password_hash, salt, now, now),
                )
                user = AuthUser(id=int(cursor.lastrowid), username=username)
        except sqlite3.IntegrityError as exc:
            raise AuthError("用户名已存在，请换一个用户名。") from exc

        return self._create_session(user, remember)

    def login(self, username: str, password: str, remember: bool) -> LoginResult:
        username = username.strip()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, salt FROM users WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()

            if row is None or not self._verify_password(password, row["salt"], row["password_hash"]):
                raise AuthError("用户名或密码不正确。")

            now = int(time.time())
            conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, row["id"]))
            user = AuthUser(id=int(row["id"]), username=str(row["username"]))

        return self._create_session(user, remember)

    def get_user_by_token(self, token: str | None) -> AuthUser | None:
        if not token:
            return None

        token_hash = self._hash_token(token)
        now = int(time.time())
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT users.id, users.username, sessions.expires_at
                FROM sessions
                JOIN users ON users.id = sessions.user_id
                WHERE sessions.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if int(row["expires_at"]) <= now:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                return None
            return AuthUser(id=int(row["id"]), username=str(row["username"]))

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._connection() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (self._hash_token(token),))

    def cleanup_expired_sessions(self) -> int:
        now = int(time.time())
        with self._connection() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            return int(cursor.rowcount or 0)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _create_session(self, user: AuthUser, remember: bool) -> LoginResult:
        token = secrets.token_urlsafe(48)
        now = int(time.time())
        ttl = REMEMBER_SESSION_TTL_SECONDS if remember else SESSION_TTL_SECONDS
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (token_hash, user_id, expires_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (self._hash_token(token), user.id, now + ttl, now),
            )
        return LoginResult(user=user, session_token=token, max_age=ttl if remember else None)

    @staticmethod
    def _clean_username(username: str) -> str:
        username = username.strip()
        if not USERNAME_RE.match(username):
            raise AuthError("用户名需为 3-32 位，只能包含字母、数字、下划线、点、@ 或短横线。")
        return username

    @staticmethod
    def _validate_password(password: str) -> None:
        if len(password) < 6:
            raise AuthError("密码至少需要 6 位。")
        if len(password) > 128:
            raise AuthError("密码长度不能超过 128 位。")

    @staticmethod
    def _hash_password(password: str, salt: str) -> str:
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
        return digest.hex()

    @staticmethod
    def _verify_password(password: str, salt: str, expected_hash: str) -> bool:
        actual_hash = AuthStore._hash_password(password, salt)
        return hmac.compare_digest(actual_hash, expected_hash)

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
