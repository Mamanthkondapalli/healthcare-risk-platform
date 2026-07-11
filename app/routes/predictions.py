"""Risk prediction pages."""

from flask import Blueprint, flash, redirect, render_template, url_for
from flask_login import login_required

from app.security import Role, role_required
from app.services.patient_service import PatientService
from app.services.prediction_service import PredictionService

predictions_bp = Blueprint("predictions", __name__)


@predictions_bp.route("/")
@login_required
def select_patient():
    patients = PatientService.list_all()
    return render_template("predictions/select.html", patients=patients)


@predictions_bp.route("/<int:patient_id>/run", methods=["POST"])
@login_required
@role_required(Role.PROVIDER)
def run(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    try:
        results = PredictionService.predict_and_store(patient)
    except RuntimeError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("patients.detail", patient_id=patient.id))
    return render_template(
        "predictions/result.html", patient=patient, results=results
    )
