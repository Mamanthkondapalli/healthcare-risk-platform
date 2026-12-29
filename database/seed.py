"""Database seeding: initial users and a demo patient cohort.

Idempotent — safe to run repeatedly; existing usernames and patients
are left untouched.

Run:  python -m database.seed [--patients 12] [--with-predictions]
"""

from __future__ import annotations

import argparse
import logging
import os
import random

from app import create_app
from app.extensions import db
from app.models.patient import Patient
from app.repositories.user_repository import UserRepository
from app.security import Role
from app.services.auth_service import AuthService
from app.services.patient_service import PatientService
from database.schema import prepare_schema

logger = logging.getLogger(__name__)

FIRST_NAMES = ["Aarav", "Maria", "James", "Priya", "Wei", "Fatima", "Liam",
               "Ananya", "Noah", "Sofia", "Ravi", "Emma"]
LAST_NAMES = ["Sharma", "Garcia", "Smith", "Patel", "Chen", "Khan", "Brown",
              "Iyer", "Wilson", "Rossi", "Kumar", "Davis"]


def seed_users() -> None:
    """Create the initial admin and provider accounts from env vars."""
    accounts = [
        (os.environ.get("SEED_ADMIN_USERNAME", "admin"),
         os.environ.get("SEED_ADMIN_PASSWORD", "admin123"),
         Role.ADMIN),
        (os.environ.get("SEED_PROVIDER_USERNAME", "provider"),
         os.environ.get("SEED_PROVIDER_PASSWORD", "provider123"),
         Role.PROVIDER),
    ]
    for username, password, role in accounts:
        if UserRepository.by_username(username) is None:
            AuthService.create_user(username, password, role)
            logger.info("Created %s user %r", role.value, username)
        else:
            logger.info("User %r already exists — skipped", username)


def seed_patients(count: int, seed: int = 7) -> list[Patient]:
    """Create a demo cohort with clinically plausible values."""
    if db.session.query(Patient).count() > 0:
        logger.info("Patients already present — skipping cohort seed")
        return []

    rng = random.Random(seed)
    patients = []
    for i in range(count):
        height = rng.uniform(150, 190)
        weight = rng.uniform(50, 120)
        patients.append(
            PatientService.create(
                {
                    "name": f"{FIRST_NAMES[i % 12]} {LAST_NAMES[(i * 5) % 12]}",
                    "age": rng.randint(25, 80),
                    "gender": rng.choice(["Male", "Female"]),
                    "height_cm": round(height, 1),
                    "weight_kg": round(weight, 1),
                    "systolic_bp": rng.randint(100, 175),
                    "diastolic_bp": rng.randint(65, 105),
                    "glucose": round(rng.uniform(75, 190), 1),
                    "cholesterol": round(rng.uniform(150, 290), 1),
                    "smoking": rng.random() < 0.35,
                    "physical_activity": rng.random() < 0.6,
                    "family_history": rng.random() < 0.3,
                }
            )
        )
    logger.info("Created %d demo patients", len(patients))
    return patients


def seed_predictions(patients: list[Patient]) -> None:
    """Run real model predictions for the seeded cohort."""
    from app.services.prediction_service import PredictionService

    for patient in patients:
        PredictionService.predict_and_store(patient)
    logger.info("Stored predictions for %d patients", len(patients))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Seed the database")
    parser.add_argument("--patients", type=int, default=12)
    parser.add_argument("--with-predictions", action="store_true",
                        help="also run model predictions for the cohort")
    args = parser.parse_args()

    app = create_app()
    with app.app_context():
        prepare_schema()
        seed_users()
        patients = seed_patients(args.patients)
        if args.with_predictions and patients:
            seed_predictions(patients)


if __name__ == "__main__":
    main()
