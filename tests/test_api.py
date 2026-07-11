"""REST API integration tests."""

from tests.conftest import PATIENT_PAYLOAD


def test_api_requires_authentication(client):
    assert client.get("/api/v1/patients").status_code in (302, 401)


def test_list_patients(provider_client, patient):
    response = provider_client.get("/api/v1/patients")
    assert response.status_code == 200
    names = [p["name"] for p in response.get_json()["patients"]]
    assert patient.name in names


def test_create_patient(provider_client):
    response = provider_client.post("/api/v1/patients", json=PATIENT_PAYLOAD)
    assert response.status_code == 201
    created = response.get_json()["patient"]
    assert created["name"] == PATIENT_PAYLOAD["name"]
    assert created["bmi"] > 0  # derived server-side


def test_create_patient_missing_fields_rejected(provider_client):
    response = provider_client.post("/api/v1/patients", json={"name": "X"})
    assert response.status_code == 400
    assert "Missing fields" in response.get_json()["error"]


def test_create_patient_non_json_rejected(provider_client):
    response = provider_client.post("/api/v1/patients", data="not json")
    assert response.status_code == 400


def test_update_patient(provider_client, patient):
    response = provider_client.put(
        f"/api/v1/patients/{patient.id}", json={"weight_kg": 80.0}
    )
    assert response.status_code == 200
    updated = response.get_json()["patient"]
    assert updated["weight_kg"] == 80.0
    assert updated["bmi"] != PATIENT_PAYLOAD["weight_kg"]  # BMI recomputed


def test_delete_requires_admin(provider_client, patient):
    assert provider_client.delete(f"/api/v1/patients/{patient.id}").status_code == 403


def test_delete_as_admin(admin_client, patient):
    assert admin_client.delete(f"/api/v1/patients/{patient.id}").status_code == 204
    assert admin_client.get(f"/api/v1/patients/{patient.id}").status_code == 404


def test_predict_endpoint(app_with_models, provider_client, patient):
    response = provider_client.post("/api/v1/predict", json={"patient_id": patient.id})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["patient_id"] == patient.id
    assert len(payload["predictions"]) == 2
    for prediction in payload["predictions"]:
        assert 0.0 <= prediction["risk_probability"] <= 1.0
        assert prediction["risk_level"] in {"Low", "Medium", "High"}
        assert prediction["top_features"]
        assert prediction["recommendations"]


def test_predict_requires_patient_id(app_with_models, provider_client):
    assert provider_client.post("/api/v1/predict", json={}).status_code == 400


def test_predict_unknown_patient_404(app_with_models, provider_client):
    response = provider_client.post("/api/v1/predict", json={"patient_id": 99999})
    assert response.status_code == 404


def test_analytics_endpoint(app_with_models, provider_client, patient):
    provider_client.post("/api/v1/predict", json={"patient_id": patient.id})
    response = provider_client.get("/api/v1/analytics")
    assert response.status_code == 200
    data = response.get_json()
    assert data["totals"]["patients"] == 1
    assert data["totals"]["predictions"] == 2
    assert "diabetes" in data["risk_distribution"]
    assert data["prediction_trends"]
    assert sum(data["age_distribution"]["counts"]) == 1
