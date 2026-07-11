"""Authentication and role-based access tests."""

from tests.conftest import login


def test_login_page_renders(client):
    response = client.get("/login")
    assert response.status_code == 200
    assert b"Sign in" in response.data


def test_login_with_valid_credentials(client, users):
    response = login(client, "provider", "providerpass")
    assert response.status_code == 200
    assert b"Patients" in response.data


def test_login_with_wrong_password_rejected(client, users):
    response = login(client, "provider", "wrong")
    assert b"Invalid username or password" in response.data


def test_password_is_hashed(users):
    provider = users["provider"]
    assert provider.password_hash != "providerpass"
    assert provider.check_password("providerpass")
    assert not provider.check_password("other")


def test_unauthenticated_user_redirected_to_login(client):
    response = client.get("/patients/")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_provider_cannot_delete_patient(provider_client, patient):
    response = provider_client.post(f"/patients/{patient.id}/delete")
    assert response.status_code == 403


def test_admin_can_delete_patient(admin_client, patient):
    response = admin_client.post(
        f"/patients/{patient.id}/delete", follow_redirects=True
    )
    assert response.status_code == 200
    assert b"deleted" in response.data


def test_logout(provider_client):
    response = provider_client.get("/logout", follow_redirects=True)
    assert b"signed out" in response.data


def test_duplicate_username_rejected(app, users):
    import pytest

    from app.security import Role
    from app.services.auth_service import AuthService

    with pytest.raises(ValueError):
        AuthService.create_user("provider", "x", Role.PROVIDER)
