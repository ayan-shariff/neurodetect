"""
Authentication helpers: password hashing + login-required decorator.
Passwords are hashed with Werkzeug's PBKDF2; plain text is never stored.
"""
import functools
import re

from flask import session, redirect, url_for, flash, request, jsonify
from werkzeug.security import generate_password_hash, check_password_hash

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password):
    return generate_password_hash(password, method="pbkdf2:sha256")


def verify_password(password_hash, password):
    return check_password_hash(password_hash, password)


def valid_email(email):
    return bool(EMAIL_RE.match(email or ""))


def current_user_id():
    return session.get("user_id")


def login_required(view):
    """Protect a route. JSON endpoints get 401 JSON; pages redirect to login."""
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user_id():
            if request.path.startswith("/api/") or request.method == "POST":
                return jsonify({"ok": False, "error": "Authentication required."}), 401
            flash("Please log in to access the analysis workspace.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped
