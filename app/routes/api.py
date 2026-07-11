"""REST API (v1). Session-authenticated JSON endpoints.

POST   /api/v1/predict          — run predictions for a patient id
GET    /api/v1/patients         — list patients
POST   /api/v1/patients         — create patient
PUT    /api/v1/patients/<id>    — update patient
DELETE /api/v1/patients/<id>    — delete patient (admin only)
GET    /api/v1/analytics        — dashboard aggregates
"""

from __future__ import annotations

from flask import Blueprint, jsonify, request
from flask_login import login_required

from app.security import Role, role_required
from app.services.analytics_service import AnalyticsService
from app.services.patient_service import PATIENT_FIELDS, PatientService
from app.services.prediction_service import PredictionService

api_bp = Blueprint("api", __name__)


@api_bp.errorhandler(404)
def api_not_found(error):  # noqa: ANN001
    return jsonify(error="Resource not found"), 404


@api_bp.errorhandler(400)
def api_bad_request(error):  # noqa: ANN001
    description = getattr(error, "description", "Bad request")
    return jsonify(error=description), 400


def _validated_payload(partial: bool = False) -> dict:
    """Extract and validate the patient fields from the JSON body."""
    payload = request.get_json(silent=True)
    if payload is None:
        from flask import abort

        abort(400, description="Request body must be JSON")
    if not partial:
        missing = [field for field in PATIENT_FIELDS if field not in payload]
        if missing:
            from flask import abort

            abort(400, description=f"Missing fields: {', '.join(missing)}")
    return {field: payload[field] for field in PATIENT_FIELDS if field in payload}


@api_bp.route("/patients", methods=["GET"])
@login_required
def list_patients():
    patients = PatientService.list_all(request.args.get("q"))
    return jsonify(patients=[patient.to_dict() for patient in patients])


@api_bp.route("/patients", methods=["POST"])
@login_required
@role_required(Role.PROVIDER)
def create_patient():
    patient = PatientService.create(_validated_payload())
    return jsonify(patient=patient.to_dict()), 201


@api_bp.route("/patients/<int:patient_id>", methods=["GET"])
@login_required
def get_patient(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    return jsonify(patient=patient.to_dict())


@api_bp.route("/patients/<int:patient_id>", methods=["PUT"])
@login_required
@role_required(Role.PROVIDER)
def update_patient(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    PatientService.update(patient, _validated_payload(partial=True))
    return jsonify(patient=patient.to_dict())


@api_bp.route("/patients/<int:patient_id>", methods=["DELETE"])
@login_required
@role_required(Role.ADMIN)
def delete_patient(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    PatientService.delete(patient)
    return "", 204


@api_bp.route("/predict", methods=["POST"])
@login_required
@role_required(Role.PROVIDER)
def predict():
    payload = request.get_json(silent=True) or {}
    patient_id = payload.get("patient_id")
    if not isinstance(patient_id, int):
        return jsonify(error="patient_id (integer) is required"), 400
    patient = PatientService.get_or_404(patient_id)
    try:
        results = PredictionService.predict_and_store(patient)
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 503
    return jsonify(patient_id=patient.id, predictions=results)


@api_bp.route("/analytics", methods=["GET"])
@login_required
def analytics():
    return jsonify(AnalyticsService.summary())
