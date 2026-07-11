"""Patient management pages."""

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import login_required

from app.forms.patient_forms import PatientForm
from app.security import Role, role_required
from app.services.patient_service import PatientService
from app.services.prediction_service import PredictionService

patients_bp = Blueprint("patients", __name__)


@patients_bp.route("/")
@login_required
def list_patients():
    search = request.args.get("q", "").strip() or None
    patients = PatientService.list_all(search)
    return render_template("patients/list.html", patients=patients, search=search or "")


@patients_bp.route("/new", methods=["GET", "POST"])
@login_required
@role_required(Role.PROVIDER)
def add_patient():
    form = PatientForm()
    if form.validate_on_submit():
        patient = PatientService.create(form.to_data())
        flash(f"Patient {patient.name} added", "success")
        return redirect(url_for("patients.detail", patient_id=patient.id))
    return render_template("patients/form.html", form=form, title="Add Patient")


@patients_bp.route("/<int:patient_id>/edit", methods=["GET", "POST"])
@login_required
@role_required(Role.PROVIDER)
def edit_patient(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    form = PatientForm(obj=patient)
    if form.validate_on_submit():
        PatientService.update(patient, form.to_data())
        flash(f"Patient {patient.name} updated", "success")
        return redirect(url_for("patients.detail", patient_id=patient.id))
    return render_template(
        "patients/form.html", form=form, title=f"Edit {patient.name}"
    )


@patients_bp.route("/<int:patient_id>")
@login_required
def detail(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    history = PredictionService.history_for(patient)
    return render_template("patients/detail.html", patient=patient, history=history)


@patients_bp.route("/<int:patient_id>/delete", methods=["POST"])
@login_required
@role_required(Role.ADMIN)
def delete_patient(patient_id: int):
    patient = PatientService.get_or_404(patient_id)
    PatientService.delete(patient)
    flash(f"Patient {patient.name} deleted", "info")
    return redirect(url_for("patients.list_patients"))
