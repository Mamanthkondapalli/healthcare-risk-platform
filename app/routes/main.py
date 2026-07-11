"""Root routes."""

from flask import Blueprint, redirect, url_for
from flask_login import current_user

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("patients.list_patients"))
    return redirect(url_for("auth.login"))


@main_bp.route("/health")
def health():
    """Liveness probe for containers and load balancers."""
    return {"status": "ok"}
