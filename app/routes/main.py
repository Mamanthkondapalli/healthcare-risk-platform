"""Root routes."""

from flask import Blueprint, redirect, url_for
from flask_login import current_user

from app.services.prediction_service import PredictionService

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


@main_bp.route("/ready")
def ready():
    """Unauthenticated structural model-bundle preflight, distinct from liveness."""
    if not PredictionService.models_ready():
        return {"status": "not_ready", "check": "artifact_bundle"}, 503
    return {"status": "ready", "check": "artifact_bundle"}
