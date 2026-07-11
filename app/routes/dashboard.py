"""Analytics and model-performance dashboards."""

from flask import Blueprint, render_template
from flask_login import login_required

from ml.inference.predictor import get_predictor
from ml.preprocessing import schema

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/analytics")
@login_required
def analytics():
    # Chart data is fetched client-side from /api/v1/analytics so the
    # dashboard and the API share one aggregation implementation.
    return render_template("dashboard/analytics.html")


@dashboard_bp.route("/models")
@login_required
def model_performance():
    predictor = get_predictor()
    metrics = {
        disease.value: predictor.metrics(disease) for disease in schema.Disease
    }
    return render_template("dashboard/model_performance.html", metrics=metrics)
