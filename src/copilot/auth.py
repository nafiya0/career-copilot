import hashlib
import os
import random
import smtplib
import sqlite3
from email.message import EmailMessage
from pathlib import Path

DB_PATH = Path("data/users.db")
def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            email TEXT UNIQUE NOT NULL,
            salt TEXT,
            password_hash TEXT,
            is_verified INTEGER NOT NULL DEFAULT 0,
            otp_code TEXT,
            linkedin_url TEXT DEFAULT '',
            github_url TEXT DEFAULT ''
        )
        """
    )
    # Migrate existing DBs safely if columns are missing
    cols = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "linkedin_url" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN linkedin_url TEXT DEFAULT ''")
    if "github_url" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN github_url TEXT DEFAULT ''")
    conn.commit()
    return conn


def update_user_links(user_id: int, linkedin_url: str, github_url: str) -> None:
    with _get_conn() as conn:
        conn.execute(
            "UPDATE users SET linkedin_url = ?, github_url = ? WHERE id = ?",
            (linkedin_url.strip(), github_url.strip(), user_id),
        )
        conn.commit()


def _hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return digest.hex()


def _send_verification_email(to_email: str, code: str) -> bool:
    host = os.getenv("SMTP_HOST", "").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    if not host or not user or not password:
        return False

    msg = EmailMessage()
    msg["Subject"] = "Verify your Career Copilot email"
    msg["From"] = user
    msg["To"] = to_email
    msg.set_content(f"Your Career Copilot verification code is: {code}")

    with smtplib.SMTP(host, port, timeout=10) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)
    return True


def start_registration(name: str, age: int, email: str) -> tuple[bool, str, str | None]:
    """Step 1: Save name, age, email and generate OTP."""
    name = name.strip()
    email = email.strip().lower()
    if not name or not email or "@" not in email:
        return False, "Please enter a valid username and email address.", None
    if age < 13 or age > 120:
        return False, "Please enter a valid age.", None

    otp = f"{random.randint(100000, 999999)}"
    with _get_conn() as conn:
        existing = conn.execute(
            "SELECT is_verified, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if existing and existing[0] == 1 and existing[1]:
            return False, "An account with this email already exists. Please log in.", None

        if existing:
            conn.execute(
                "UPDATE users SET name = ?, age = ?, otp_code = ?, is_verified = 0 WHERE email = ?",
                (name, int(age), otp, email),
            )
        else:
            conn.execute(
                """
                INSERT INTO users (name, age, email, is_verified, otp_code)
                VALUES (?, ?, ?, 0, ?)
                """,
                (name, int(age), email, otp),
            )
        conn.commit()

    sent_via_smtp = _send_verification_email(email, otp)
    print(f"[Career Copilot] Verification OTP for {email}: {otp}")
    if sent_via_smtp:
        return True, f"We sent a 6-digit code to {email}.", None
    return True, "Enter the 6-digit verification code below.", otp


def verify_email_code(email: str, code: str) -> tuple[bool, str]:
    """Step 2: Verify the 6-digit OTP."""
    email = email.strip().lower()
    code = code.strip()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT otp_code FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if not row:
            return False, "No pending registration found for that email."
        if row[0] and code == row[0]:
            conn.execute(
                "UPDATE users SET is_verified = 1, otp_code = NULL WHERE email = ?",
                (email,),
            )
            conn.commit()
            return True, "Email verified! Now set your password."
    return False, "Invalid verification code. Please try again."


def resend_verification_code(email: str) -> tuple[bool, str, str | None]:
    email = email.strip().lower()
    otp = f"{random.randint(100000, 999999)}"
    with _get_conn() as conn:
        cur = conn.execute(
            "UPDATE users SET otp_code = ? WHERE email = ? AND is_verified = 0",
            (otp, email),
        )
        conn.commit()
        if cur.rowcount == 0:
            return False, "No unverified registration found for this email.", None

    sent_via_smtp = _send_verification_email(email, otp)
    print(f"[Career Copilot] Resent OTP for {email}: {otp}")
    if sent_via_smtp:
        return True, f"New code sent to {email}.", None
    return True, "New verification code generated.", otp


def set_user_password(email: str, password: str, confirm_password: str) -> tuple[bool, str]:
    """Step 3: Set password only after email is verified."""
    email = email.strip().lower()
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    if password != confirm_password:
        return False, "Passwords do not match."

    salt_hex = os.urandom(16).hex()
    pw_hash = _hash_password(password, salt_hex)

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT is_verified FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if not row or row[0] != 1:
            return False, "Please verify your email before setting a password."
        conn.execute(
            "UPDATE users SET salt = ?, password_hash = ? WHERE email = ?",
            (salt_hex, pw_hash, email),
        )
        conn.commit()
    return True, "Password set! You can now sign in."


def authenticate_user(email: str, password: str) -> tuple[dict | None, str]:
    email = email.strip().lower()
    with _get_conn() as conn:
        row = conn.execute(
        "SELECT id, name, age, email, salt, password_hash, is_verified, linkedin_url, github_url FROM users WHERE email = ?",
        (email,),
    ).fetchone()
    # ...
    user_id, name, age, user_email, salt_hex, stored_hash, is_verified, li_url, gh_url = row
    # ...
    return {
        "id": user_id,
        "name": name,
        "age": age,
        "email": user_email,
        "linkedin_url": li_url or "",
        "github_url": gh_url or "",
    }, "Signed in."
    