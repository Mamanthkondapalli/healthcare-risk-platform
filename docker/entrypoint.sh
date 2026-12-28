#!/usr/bin/env bash
# Container startup: wait for the database, prepare schema + models, serve.
set -euo pipefail

echo "Waiting for database..."
python - <<'PY'
import os, sys, time
import sqlalchemy

url = os.environ["DATABASE_URL"]
for attempt in range(30):
    try:
        sqlalchemy.create_engine(url).connect().close()
        sys.exit(0)
    except Exception:
        time.sleep(2)
print("Database never became reachable", file=sys.stderr)
sys.exit(1)
PY

echo "Applying schema and seeding initial data..."
python -m database.seed --patients 12

if [ ! -e ml/models/artifacts/release_manifest.json ] && \
   ! compgen -G "ml/models/artifacts/*.joblib" > /dev/null; then
  echo "No model artifacts found — training from the BRFSS survey..."
  python -m ml.training.train --sample-size 40000
fi

echo "Verifying model release (retrain legacy bundles before serving)..."
python -m ml.inference.release_manifest

echo "Starting gunicorn..."
exec gunicorn --bind 0.0.0.0:5000 --workers 2 --timeout 120 wsgi:app
