"""Patient create/edit form with clinical validation ranges."""

from flask_wtf import FlaskForm
from wtforms import (
    BooleanField,
    FloatField,
    IntegerField,
    SelectField,
    StringField,
    SubmitField,
)
from wtforms.validators import DataRequired, Length, NumberRange


class PatientForm(FlaskForm):
    name = StringField("Full name", validators=[DataRequired(), Length(max=120)])
    age = IntegerField("Age (years)", validators=[DataRequired(), NumberRange(18, 110)])
    gender = SelectField("Gender", choices=[("Male", "Male"), ("Female", "Female")])
    height_cm = FloatField(
        "Height (cm)", validators=[DataRequired(), NumberRange(100, 250)]
    )
    weight_kg = FloatField(
        "Weight (kg)", validators=[DataRequired(), NumberRange(30, 300)]
    )
    systolic_bp = IntegerField(
        "Systolic BP (mmHg)", validators=[DataRequired(), NumberRange(70, 260)]
    )
    diastolic_bp = IntegerField(
        "Diastolic BP (mmHg)", validators=[DataRequired(), NumberRange(40, 160)]
    )
    glucose = FloatField(
        "Fasting glucose (mg/dL)", validators=[DataRequired(), NumberRange(40, 500)]
    )
    cholesterol = FloatField(
        "Total cholesterol (mg/dL)", validators=[DataRequired(), NumberRange(80, 500)]
    )
    smoking = BooleanField("Current smoker")
    physical_activity = BooleanField("Physically active (150+ min/week)")
    family_history = BooleanField("Family history of diabetes or heart disease")
    submit = SubmitField("Save patient")

    def to_data(self) -> dict:
        """Form values keyed by the service-layer field names."""
        return {
            "name": self.name.data,
            "age": self.age.data,
            "gender": self.gender.data,
            "height_cm": self.height_cm.data,
            "weight_kg": self.weight_kg.data,
            "systolic_bp": self.systolic_bp.data,
            "diastolic_bp": self.diastolic_bp.data,
            "glucose": self.glucose.data,
            "cholesterol": self.cholesterol.data,
            "smoking": self.smoking.data,
            "physical_activity": self.physical_activity.data,
            "family_history": self.family_history.data,
        }
