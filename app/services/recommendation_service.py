"""Rule-based lifestyle and screening recommendations.

Each rule fires on the patient's clinical values and the prediction
outcome. Recommendations are informational guidance, not medical
advice — the UI carries a disclaimer to that effect.
"""

from __future__ import annotations

from app.models.patient import Patient
from ml.inference.predictor import PredictionResult
from ml.preprocessing import schema


class RecommendationService:
    @staticmethod
    def for_prediction(patient: Patient, result: PredictionResult) -> list[str]:
        recommendations: list[str] = []

        if not patient.physical_activity:
            recommendations.append(
                "Increase physical activity — aim for at least 150 minutes of "
                "moderate exercise per week"
            )
        if patient.bmi >= 30:
            recommendations.append(
                f"Weight management — BMI of {patient.bmi:.1f} is in the obese "
                "range; a 5-10% weight reduction significantly lowers risk"
            )
        elif patient.bmi >= 25:
            recommendations.append(
                f"Weight management — BMI of {patient.bmi:.1f} is in the "
                "overweight range"
            )

        if patient.glucose >= schema.GLUCOSE_PREDIABETES:
            recommendations.append(
                "Blood glucose monitoring — fasting glucose of "
                f"{patient.glucose:.0f} mg/dL warrants regular monitoring and "
                "an HbA1c test"
            )
        if patient.systolic_bp >= 130 or patient.diastolic_bp >= 80:
            recommendations.append(
                f"Blood pressure monitoring — {patient.blood_pressure} mmHg is "
                f"{patient.bp_category}; monitor regularly and discuss "
                "management with a physician"
            )
        if patient.cholesterol >= schema.HIGH_CHOLESTEROL_MGDL:
            recommendations.append(
                "Diet improvement — total cholesterol of "
                f"{patient.cholesterol:.0f} mg/dL is high; reduce saturated "
                "fats and increase fibre intake"
            )
        if patient.smoking:
            recommendations.append(
                "Smoking cessation — quitting is the single most effective "
                "risk reduction available"
            )

        if result.risk_level == schema.RiskLevel.HIGH.value:
            recommendations.append(
                f"Routine screening — high predicted {result.disease.replace('_', ' ')} "
                "risk; schedule a clinical evaluation promptly"
            )
        elif result.risk_level == schema.RiskLevel.MEDIUM.value:
            recommendations.append(
                "Routine screening — schedule a preventative check-up within "
                "the next 6 months"
            )

        if patient.family_history:
            recommendations.append(
                "Family history present — inform your physician so screening "
                "intervals can be shortened appropriately"
            )

        return recommendations
