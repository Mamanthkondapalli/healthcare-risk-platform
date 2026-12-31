# Healthcare Risk Platform

A production-style predictive healthcare analytics platform that estimates a patient's
risk of **diabetes** and **heart disease** from routine clinical and lifestyle data,
explains every prediction, and gives healthcare providers a full patient-management
and analytics workflow.

Built with Flask, PostgreSQL, scikit-learn and XGBoost; trained on the
[CDC BRFSS Diabetes Health Indicators dataset](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
(253,680 survey respondents, UCI ML Repository dataset 891).

> **Disclaimer** — predictions are decision support for licensed providers,
> not a medical diagnosis.

---

## Screenshots

**Risk prediction** — calibrated probabilities, clinical adjustments with explicit reasons,
SHAP contributing factors, and generated recommendations:

![Risk prediction result](docs/screenshots/prediction_result.png)

**Analytics dashboard** — live Chart.js aggregates over the patient cohort:

![Analytics dashboard](docs/screenshots/analytics_dashboard.png)

| Patient management | Model performance |
| --- | --- |
| ![Patients list](docs/screenshots/patients_list.png) | ![Model performance](docs/screenshots/model_performance.png) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Client
        B[Browser · Bootstrap 5 + Chart.js]
    end

    subgraph Flask Application
        R[Routes / Blueprints<br/>auth · patients · predictions · dashboard · api]
        S[Service Layer<br/>PatientService · PredictionService<br/>AnalyticsService · RecommendationService · AuthService]
        REPO[Repositories<br/>SQLAlchemy queries]
    end

    subgraph ML Package
        P[RiskPredictor<br/>calibrated models + clinical rules]
        X[PredictionExplainer<br/>SHAP attributions]
        T[Training Pipeline<br/>clean → engineer → tune → calibrate → persist]
    end

    D[(PostgreSQL)]
    A[(Model Artifacts<br/>joblib + metrics.json)]
    U[UCI / CDC BRFSS dataset]

    B <--> R
    R --> S
    S --> REPO --> D
    S --> P --> X
    P --- A
    T --> A
    U --> T
```

**Key design decisions**

| Decision | Rationale |
| --- | --- |
| App factory + blueprints + service layer + repositories | Thin routes, testable business logic, all SQL in one layer |
| `ml/` package fully independent of `app/` | Same code serves training scripts, notebooks and the web service |
| One canonical feature schema (`ml/preprocessing/schema.py`) | Training and inference import identical feature definitions — prevents train/serve skew |
| Rule-based **clinical adjustment layer** | Fasting glucose, family history and exact BP readings are absent from BRFSS; they escalate the risk band with explicit reasons instead of being fed silently into the model |
| **Prevalence-relative risk bands** (Medium = 1.5×, High = 3× baseline prevalence) | Calibrated probabilities for a 9%-prevalence disease rarely exceed 0.5; bands as relative risk mirror clinical practice |
| Probability calibration (isotonic) | The UI shows probabilities to clinicians — they must mean what they say |
| Systolic/diastolic stored as separate integers | A composite `"120/80"` string would violate 1NF and block range queries |
| Explicit survey or synthetic data selection | Missing survey data stops training; offline CI uses isolated synthetic fixtures |
| `DATABASE_URL` env-driven engine | PostgreSQL in Docker/production, SQLite for zero-setup local dev |

## Entity–Relationship Diagram

```mermaid
erDiagram
    USERS {
        int id PK
        string username UK
        string password_hash
        string role "admin | provider"
        datetime created_at
    }
    PATIENTS {
        int id PK
        string name
        int age
        string gender
        float height_cm
        float weight_kg
        float bmi
        int systolic_bp
        int diastolic_bp
        float glucose
        float cholesterol
        bool smoking
        bool physical_activity
        bool family_history
        datetime created_at
        datetime updated_at
    }
    PREDICTIONS {
        int id PK
        int patient_id FK
        datetime prediction_date
        string disease
        float risk_probability
        string risk_level
        json top_features
        json clinical_adjustments
        string model_release_id "nullable; legacy unknown"
    }
    PATIENTS ||--o{ PREDICTIONS : "has"
```

## ML Pipeline

1. **Load** — valid cached CSV → UCI download (30 s timeout); missing survey data stops training. Explicit synthetic mode is separate.
2. **Clean** — fixed measurement validity bounds and known binary labels; no pooled IQR filter or imputation. Missing predictors remain missing.
3. **Engineer** — BMI category, blood-pressure category, age groups, lifestyle risk score,
   smoking risk (age-compounded), exercise score, metabolic risk index
4. **Preprocess** — median imputation + standard scaling (numeric), mode imputation
   (binary), explicit Unknown category for missing categorical inputs, and one-hot
   encoding. Imputation and scaling are fitted inside each CV/calibration fold.
5. **Tune** — `RandomizedSearchCV` (3-fold stratified, ROC AUC) over four model families:
   Logistic Regression, Random Forest, Gradient Boosting, XGBoost
6. **Select** — best cross-validated ROC AUC (the test set plays no part in selection)
7. **Calibrate** — isotonic `CalibratedClassifierCV` on the winner
8. **Persist** — calibrated model, uncalibrated explainer model, SHAP background sample,
   full metrics JSON, and five diagnostic plots per disease

### Results (253,680 BRFSS respondents, 20% held-out test set)

These are previously recorded benchmark results. The checked-in metrics predate the new dataset-source field; these artifacts also predate the holdout-isolation fix. Historical results have not been rerun under the new preprocessing protocol.

**Model comparison (cross-validated ROC AUC → held-out test ROC AUC)**

| Model | Diabetes | Heart Disease |
| --- | --- | --- |
| Logistic Regression | 0.7885 → 0.7895 | 0.8027 → 0.8029 |
| Random Forest | 0.7886 → 0.7913 | 0.8000 → 0.8002 |
| Gradient Boosting | 0.7904 → 0.7915 | 0.8040 → 0.8042 |
| **XGBoost (selected)** | **0.7906 → 0.7925** | **0.8043 → 0.8049** |

**Final calibrated model on the held-out test set** (operating threshold = population
prevalence — 13.8% diabetes, 9.4% heart disease — the clinically meaningful cut-point
for a screening model):

| Metric | Diabetes | Heart Disease |
| --- | --- | --- |
| ROC AUC | 0.793 | 0.805 |
| Recall (sensitivity) | 0.749 | 0.783 |
| Precision | 0.278 | 0.206 |
| F1 | 0.406 | 0.326 |
| Accuracy | 0.697 | 0.695 |

These AUCs match published benchmarks for this dataset with these features. Screening
models at prevalence thresholds trade precision for sensitivity by design — missing a
true case costs more than a follow-up test.

Diagnostics per disease (served on the Model Performance dashboard):
ROC curve, precision–recall curve, calibration curve, confusion matrix at the
prevalence operating threshold, and global feature importances.

| | |
| --- | --- |
| ![Diabetes ROC](app/static/img/model_plots/diabetes_roc.png) | ![Diabetes calibration](app/static/img/model_plots/diabetes_calibration.png) |
| ![Heart ROC](app/static/img/model_plots/heart_disease_roc.png) | ![Heart importance](app/static/img/model_plots/heart_disease_importance.png) |

## Application Features

- **Authentication** — Flask-Login sessions, salted password hashing (Werkzeug),
  role-based access: *providers* manage patients and run predictions, *admins* can
  additionally delete records
- **Patients** — searchable list, add/edit forms with clinical validation ranges,
  detail page with prediction history
- **Risk prediction** — both diseases per run; calibrated probability, risk band,
  SHAP top contributing features, clinical adjustments applied (with reasons), model
  release provenance, and automatically generated recommendations (activity,
  weight, glucose/BP monitoring, diet, smoking cessation, screening)
- **Analytics dashboard** — Chart.js: risk distributions, disease counts, prediction
  trend, age/gender/BMI distributions, predicted-probability histograms
- **Model performance dashboard** — model comparison table, calibrated metrics at the
  clinical operating threshold, and all diagnostic plots

## REST API

All `/api/v1` endpoints require an authenticated session. Mutating endpoints require the
`provider` role; deletion requires `admin`.

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/predict` | `{"patient_id": 1}` → calibrated probabilities, risk levels, top features, recommendations and model release ID for both diseases |
| `GET` | `/api/v1/patients` | List patients (`?q=` name search) |
| `POST` | `/api/v1/patients` | Create patient (full field set required) |
| `GET` | `/api/v1/patients/<id>` | Fetch one patient |
| `PUT` | `/api/v1/patients/<id>` | Partial update (BMI recomputed server-side) |
| `DELETE` | `/api/v1/patients/<id>` | Delete patient + predictions (admin) |
| `GET` | `/api/v1/analytics` | All dashboard aggregates |
| `GET` | `/health` | Unauthenticated liveness probe (independent of model files) |
| `GET` | `/ready` | Unauthenticated structural serving-artifact preflight (200 ready / 503 not ready) |

<details>
<summary>Illustrative POST /api/v1/predict response (placeholder release ID)</summary>

```json
{
  "patient_id": 1,
  "predictions": [
    {
      "disease": "diabetes",
      "risk_probability": 0.4132,
      "risk_level": "High",
      "model_risk_level": "High",
      "model_release_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "clinical_adjustments": [
        "Fasting glucose 160 mg/dL is in the diabetic range (≥126) — risk escalated to High"
      ],
      "top_features": [
        {"feature": "Metabolic risk index", "contribution": 0.82, "direction": "increases"}
      ],
      "recommendations": [
        "Weight management — BMI of 31.0 is in the obese range; a 5-10% weight reduction significantly lowers risk"
      ]
    }
  ]
}
```
</details>

### Serving artifact readiness

The model service needs four files **per disease**: the calibrated model,
explainer model, background sample (joblib files), and metrics JSON. A file
presence check for the two calibrated models alone could accept a half-copied
release and fail later when building explanations. The shared structural
preflight now requires all eight regular, nonempty, readable files and checks
that each UTF-8 metrics JSON object names the expected disease and contains a
finite numeric `positive_rate` strictly between zero and one. Older metrics
without new provenance fields are still supported.

```bash
python -m ml.inference.artifact_check
# For an independently generated synthetic training bundle:
python -m ml.inference.artifact_check --artifact-dir data/synthetic_runs/artifacts
```

The structural command emits deterministic JSON with component/reason codes
(no paths or raw file contents); exit 0 means structurally complete and exit 2
means blocked. It remains useful for diagnosing legacy bundles, even though it
does not establish that the files belong to the same trained release.

### Model release identity and compatibility

Training now publishes `release_manifest.json` only after both diseases'
models, explainers, background samples, metrics and plots are generated
successfully. The manifest binds an exact allowlist of eight artifact filenames
to their SHA-256 hashes and byte counts, the ordered model-feature contract,
and the training Python major/minor and six ML distribution versions. Its
release ID is the SHA-256 of the canonical manifest payload (excluding the ID
itself). Identical artifact bytes and compatibility metadata give the same ID;
this is not a promise that two training runs generate identical bytes.

```bash
# Re-train legacy artifacts; do not manufacture a marker for unknown files.
python -m ml.training.train --no-download
python -m ml.inference.release_manifest
# Or inspect a separately trained, offline synthetic release:
python -m ml.training.train --synthetic --sample-size 3000
python -m ml.inference.release_manifest --artifact-dir data/synthetic_runs/artifacts
```

The strict check returns a release ID and deterministic reason codes with exit
0 (verified) or 2 (blocked). Replacing even a same-length, valid JSON metric
file from another release can pass the structural check but fails the strict
digest check. Missing, malformed, extra/unknown manifest entries and feature or
runtime-version mismatches also block. Neither verifier deserializes joblib.

The prediction service now requires the strict manifest, and pins its verified
release ID for the life of the serving process. A changed but otherwise valid
manifest requires a worker restart rather than silently mixing cached models
with new metadata. A missing or invalid release makes `GET /ready` and
authenticated predictions return 503 without writing prediction rows;
`GET /health` stays a liveness-only 200. The readiness endpoint reports only
aggregate status; use the CLI for reason codes. Successful prediction responses
retain previous fields and add `model_release_id`. For legacy on-disk artifacts
without a manifest, stop serving and retrain before restart; Docker startup verifies the release and fails rather
than blessing an unknown bundle.

This is local, read-only consistency checking against a **trusted manifest**,
not a signature, proof of training-data lineage, safe-pickle validation, full
runtime compatibility guarantee, clinical validity or database readiness.
Hashes cover the eight serving files, not diagnostic plots or the source
dataset. The training process removes the previous completion marker before
in-place fitting and publishes the new marker with an atomic file rename; an
interrupted run is therefore blocked, not automatically rolled back. Stop
serving before retraining, use a single writer, keep the directory immutable
while serving, and restart workers for any replacement. The checker reads the
whole artifact set on each readiness/inference call, so this small local demo
trades IO for explicit verification; a production serving system should use
immutable versioned directories and verified promotion rather than hot-reload
or rely on this as a TOCTOU-safe publication protocol.

### Persisted prediction release provenance

Each successful run attaches the exact process-pinned, verified 64-character
model release ID to both disease results. The prediction service refuses a
missing, malformed or inconsistent ID before writing either row. It persists
the ID from the result (never the client's input or a new manifest lookup),
returns it as the additive `model_release_id` field in the authenticated
prediction JSON, and shows it on the result page and expandable patient
prediction history. A changed verified release is still blocked on the
old predictor; after a restart, new rows have the new release ID while
older rows preserve their original ID. A failed release check leaves history
unchanged.

The new database column is nullable, with no default or backfill: predictions
made before this feature are shown as **Unknown (legacy)**, not assigned the
latest model. The ID hashes the trusted serving artifact manifest; it does not
identify individual training records, app source/clinical adjustment code,
or prove a clinical validation, signed artifact, model-registry lineage,
immutable audit log or concurrent-write safety. The immutable artifact
directory and stopped single-writer deployment assumptions above still apply.

Reproduce the offline synthetic inference, authenticated API/browser and
migration tests (no survey download, no external model or patient data):

```bash
pytest -v tests/test_prediction_provenance.py tests/test_release_manifest.py
```

## Getting Started

### Docker (PostgreSQL, production-like)

```bash
cp .env.example .env          # set SECRET_KEY and seed passwords
docker compose up --build
```

The web container waits for Postgres, applies the schema, seeds an admin
(`admin`/`admin123` by default — change in `.env`), a provider and a demo cohort,
trains models if artifacts are missing, then serves on <http://localhost:5000>.

### Local development (SQLite, no Docker needed)

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt

python -m ml.training.train                        # downloads BRFSS, trains, ~8 min
python -m database.seed --with-predictions        # users + demo cohort + predictions
flask --app wsgi run                               # http://localhost:5000
```

Survey training requires a schema-valid cached CSV from BRFSS or a successful
UCI download. To require the cache, run `python -m ml.training.train --no-download`.
A missing or invalid cache with no valid download fails before model training.

For offline experiments, run `python -m ml.training.train --synthetic --sample-size 3000`.
This uses generated data and saves models, metrics, and plots under
`data/synthetic_runs/`, separate from the dashboard benchmark artifacts.
It does not install a synthetic model in the dashboard. New metrics record
`dataset_source` as `brfss_cache`, `brfss_uci_download`, or `synthetic`;
a cache label records the acquisition path, not independent verification
of its origin. Newly trained reports also record `preprocessing_version` as
`fixed_bounds_fold_local_v1`. Older reports remain unchanged.

Stop serving, back up the database and run a single schema writer before
upgrading an existing installation. The original seed command used
`create_all()` without Alembic revision tracking, so there are two supported
paths:

- Existing seed-created (unversioned) databases: rerun
  `python -m database.seed --patients 0` before serving. It adds the nullable
  release column if absent, leaves existing rows unchanged and does not guess
  or stamp an Alembic history. Existing users/patients are not overwritten.
- Fresh databases managed with Alembic, or existing databases already tracked
  by Alembic: use `flask --app wsgi db upgrade`, then seed as usual.
  The seeding command also applies the normal upgrade for revision-tracked
  databases; repeated runs do not duplicate the column. Do not apply an
  initial revision directly over an already-populated unversioned schema.

The upgrade is additive, without a row rewrite or provenance backfill.
Unexpected column schemas fail instead of being silently accepted. A schema
downgrade intentionally removes saved release IDs and is not part of startup.
This is a SQLite-tested migration path compatible with standard PostgreSQL
ADD COLUMN, not a live PostgreSQL migration or full schema-validation audit.

### Tests

```bash
pytest        # unit, integration, ML pipeline, inference, API, auth
```

The ML fixtures train small real models on a deterministic synthetic cohort, so the
suite passes offline and in CI without touching the production artifacts.

## Project Structure

```
healthcare-risk-platform/
├── app/                    # Flask application
│   ├── routes/             # Blueprints (thin views)
│   ├── services/           # Business logic
│   ├── repositories/       # All SQLAlchemy queries
│   ├── models/             # ORM models
│   ├── forms/              # WTForms with clinical validation
│   ├── templates/          # Jinja2 + Bootstrap 5
│   └── static/             # CSS, Chart.js dashboard code, model plots
├── ml/
│   ├── preprocessing/      # Canonical schema, cleaning, feature engineering
│   ├── training/           # Data loading, training, evaluation
│   ├── inference/          # RiskPredictor (+ clinical adjustment layer)
│   ├── explainability/     # SHAP explainer with graceful fallback
│   └── models/artifacts/   # Persisted models + metrics (gitignored binaries)
├── database/
│   ├── migrations/         # Alembic
│   └── seed.py             # Idempotent users + demo cohort
├── notebooks/              # EDA & model comparison
├── tests/                  # pytest suite (offline, deterministic)
├── docker/                 # Dockerfile + entrypoint
├── docker-compose.yml      # web + PostgreSQL 16
└── .github/workflows/      # CI
```

## Future Improvements

- **Model registry & versioning** — MLflow or a models table keyed by training run,
  for immutable promotion and artifact retention (release-ID stamping is implemented)
- **Batch re-scoring** — nightly job re-scoring the cohort when a new model is promoted
- **Monitoring** — feature-drift detection (PSI) between live inputs and training data
- **FHIR integration** — ingest patients from EHR systems instead of manual entry
- **Additional diseases** — stroke and kidney disease share the same BRFSS features
- **Audit log** — immutable record of who viewed/edited each patient (HIPAA posture)
- **Token-based API auth** — JWT for non-browser API consumers

### Offline synthetic feature-drift diagnostics

The synthetic training path now stores an optional, disease-specific reference
in each existing metrics JSON, derived from the **exact post-cap training
partition before imputation**. Test rows never contribute to the reference.
The eight-file manifest remains unchanged in structure and hashes those
metrics; older releases without the reference still serve exactly as before.
Survey-mode training does not emit these optional summaries.

After explicit offline synthetic training, run the read-only diagnostic:

```sh
python -m ml.training.train --synthetic --sample-size 3000
python -m ml.monitoring --disease diabetes --scenario baseline
python -m ml.monitoring --disease diabetes --scenario shifted
python -m ml.monitoring --disease diabetes --scenario small
```

Use `--artifact-dir PATH` to inspect a different trusted, immutable synthetic
bundle, and `--disease heart_disease` for that model's distinct training
reference. A legacy, missing, malformed or mismatched release/reference is
reported as unavailable rather than assuming stability. The diagnostic
verifies the release and reads its metrics only, never deserializing models
or writing reports/artifacts. This assumes a stopped writer, not atomic
snapshotting or a signed/trusted provenance service.

Each run creates a deterministic *independent* synthetic window (seed 43;
2,000 observations for baseline/shifted, 20 for small), without labels in
the monitoring inputs. The shifted scenario adds 8 BMI units, overwrites
240 BMI values with 80 and removes the first 250 age values. It is a
deliberate numerical stress fixture, not a patient scenario or a clinical
recommendation. The generated data is never cleaned or imputed before scoring.

* Numeric reference bins use training-only deciles with duplicate edges
  collapsed. Underflow and overflow have explicit buckets; constants retain
  a single body bucket. The final body bin includes the observed maximum.
  Binary/categorical bins use the canonical known values, never candidate
  categories. All-missing numeric references have no bins; valid candidate
  counts are then explicitly unbinned.
* PSI uses valid observations only, with 1e-6 added to each normalized
  frequency and a second normalization before the log ratio. Missing and
  invalid (including non-finite numeric values and unknown categories)
  observations are counted separately on the original row denominator;
  numeric strings that convert to finite numbers are accepted. Reported
  numeric outside-reference rates are measured against the training min/max,
  **not** clinical validity bounds.
* At least 50 total rows in each sample are required for quality signals and
  at least 50 valid rows in each sample for PSI. Unavailable PSI is JSON
  null, not zero. PSI >= 0.10 or a missing/invalid rate increase or
  outside-support rate >= 5 percentage points gives a watch; PSI >= 0.25
  or a quality signal >= 10 points gives an alert. A quality alert can
  still fire when PSI is unavailable. The overall status uses precedence
  alert / insufficient / watch / stable.
* Exit codes: 0 stable (only these aggregate checks found no threshold
  crossing), 1 watch or alert, 2 insufficient or unavailable. The JSON
  includes release identity, rows, counts, per-feature PSI and quality
  rates. These are deliberately illustrative operational thresholds, not
  statistically validated cutoffs, model-performance or outcome monitoring.
  No live patient data, production monitoring, automatic retraining, clinical
  safety or drift-to-accuracy inference is claimed. A human would investigate
  a real shift with appropriate population, labels and governance.

### Offline synthetic model release gate

A structurally verified release can still regress on predictions. The
read-only challenger gate compares the **actual calibrated probability
models** from two trusted local synthetic bundles on the same independent
synthetic labeled cohort. It never modifies artifacts, the serving process,
the patient database, or the active model.

First reproduce a no-change control with a fresh generated release:

```sh
python -m ml.training.train --synthetic --sample-size 3000
python -m ml.release_gate --baseline data/synthetic_runs/artifacts --candidate data/synthetic_runs/artifacts --trust-local-artifacts
```

For a new training experiment, retain the first complete artifact directory
at a new, unused location before retraining (the synthetic training command
replaces files under `data/synthetic_runs/artifacts`). Then compare the two
complete directories:

```sh
python -m ml.release_gate --baseline path/to/retained-baseline --candidate data/synthetic_runs/artifacts --trust-local-artifacts
```

Use only immutable, **trusted locally trained** bundles with the writer
stopped; both the CLI flag and programmatic call assume that you trust the
joblib files. Never run on downloaded or untrusted pickle/joblib data: a
hash is not a signature or safe deserialization guarantee. Both eight-file
manifests and both diseases' synthetic-source/preprocessing metadata must
verify before any model deserialization. Rechecking identities around
scoring detects ordinary replacement but is not an atomic filesystem
snapshot or TOCTOU protection.

* The evaluator generates 2,000 labeled rows using the existing synthetic
  generator with seed 20261231, different from the standard training seed
  42. Both bundles see the same canonical features and labels; each disease
  requires at least 50 positive and 50 negative labels. It is a public
  reproducible fixture, not proof that an arbitrary bundle excluded those
  observations from training. No survey file or patient data is read.
* Per disease, compare ROC AUC (higher is better), Brier loss (lower is
  better), and recall (higher is better). The saved baseline training
  prevalence is the **same fixed recall threshold** for both models; the
  candidate's prevalence is reported but cannot move that threshold.
  Scores come from statistical model probabilities, not the app's clinical
  rule layer or SHAP.
* The v1 illustrative limits block a ROC AUC drop over 0.01, Brier
  increase over 0.01, or recall drop over 0.05 in either disease. Positive
  deltas are regressions. Decisions use unrounded metric values, with
  a 1e-12 numerical allowance at the boundary. The deterministic JSON
  includes both release IDs, cohort counts, raw aggregate scores, threshold,
  adverse deltas, limits, flags and sanitized issue codes. There are no
  per-row predictions, raw records or directory names in the report.
* Exit 0 means neither disease exceeded those relative regression limits,
  including the identical-release no-change control; exit 1 means at least
  one disease exceeded a limit; exit 2 means comparison unavailable, for
  example an invalid/changed release, non-synthetic metadata, an insufficient
  cohort or malformed probability outputs. An unavailable report never
  exposes partial disease results as successful evidence.
* This is an offline engineering demonstration of a **relative** gate: two
  equally poor releases can pass. It does not establish statistical
  significance, absolute model quality, clinical validity, production
  readiness, a model registry, or an automatic promotion/rollback mechanism.
  The limits are not medical thresholds or deployment approval.

A deliberately weak challenger test trains a real calibrated constant-prior
diabetes model through the same training pipeline, retains the heart model
from the baseline, and runs the actual CLI. This verifies a single-disease
regression blocks the release even while the other disease is unchanged.
The test suite also verifies the clean control, the shared threshold,
corrupt/mixed releases, insufficient or malformed inputs, stable failure
codes and artifact immutability:

```sh
pytest -v tests/test_release_gate.py
```
