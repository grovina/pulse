#!/usr/bin/env bash
# Build + push Pulse images (`trainer` for Cloud Batch Spot VMs, `engine` for
# Cloud Run). Source-upload build (no GitHub connection required).
#
# Run from the repo root, authenticated as pulse-dev@ (the gents box is).
# Images are tagged with both the immutable short git SHA and :latest so
# deploy/launch.sh can run either an explicit --image-tag or :latest.
#
# The engine inference service is updated LAST and best-effort: it currently
# fails to start on PORT=8080, so set DEPLOY_ENGINE=0 to skip it.
#
# Config via env (defaults match the reference grovina deployment):
#   PROJECT       (default: grovina-pulse)
#   REGION        (default: europe-west1)
#   BUCKET        (default: grovina-pulse-data)
#   REPO          (default: pulse)
#   DEPLOY_ENGINE 1 to deploy the engine service, 0 to skip (default: 1)
set -euo pipefail

PROJECT="${PROJECT:-grovina-pulse}"
REGION="${REGION:-europe-west1}"
BUCKET="${BUCKET:-grovina-pulse-data}"
REPO="${REPO:-pulse}"
DEPLOY_ENGINE="${DEPLOY_ENGINE:-1}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AR="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}"

echo "==> Building images (gcloud builds submit)"
# Immutable per-build tag for traceability. The built-in $SHORT_SHA is empty for
# source-upload builds, so we pass the short git SHA explicitly (falls back to
# 'latest' outside a git tree). '-dirty' flags an uncommitted working tree.
TAG="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo latest)"
if [ "$TAG" != latest ] && ! git -C "$ROOT" diff --quiet 2>/dev/null; then
  TAG="${TAG}-dirty"
fi
echo "    image tag: ${TAG}"
# Run the build AS pulse-dev@ (a user-managed SA). Without this, `gcloud builds
# submit` uses the Compute Engine default SA, which dev@ cannot actAs.
BUILD_SA="pulse-dev@${PROJECT}.iam.gserviceaccount.com"
gcloud builds submit "$ROOT" \
  --project "$PROJECT" \
  --config "$ROOT/deploy/cloudbuild.yaml" \
  --service-account "projects/${PROJECT}/serviceAccounts/${BUILD_SA}" \
  --substitutions "_REGION=${REGION},_REPO=${REPO},_TAG=${TAG}"

echo "==> Trainer image pushed: ${AR}/trainer:${TAG} (also tagged :latest)"

# Engine LAST and best-effort: a failed engine deploy must not mask a successful
# trainer image build.
if [ "$DEPLOY_ENGINE" = 1 ]; then
  echo "==> Deploying engine service (best-effort)"
  set +e
  gcloud run deploy engine \
    --project "$PROJECT" --region "$REGION" \
    --image "${AR}/engine:${TAG}" \
    --service-account "engine@${PROJECT}.iam.gserviceaccount.com" \
    --set-env-vars "MODEL_URI=gs://${BUCKET}/models/prod.pt" \
    --no-allow-unauthenticated \
    --quiet
  engine_rc=$?
  set -e
  if [ "$engine_rc" -ne 0 ]; then
    echo "    WARNING: engine deploy failed (rc=$engine_rc); trainer image is unaffected." >&2
  fi
else
  echo "==> Skipping engine service (DEPLOY_ENGINE=0)"
fi

echo "Done. Launch training on a Spot VM with:"
echo "  bash deploy/launch.sh --max-hours 4 --image-tag ${TAG} -- --spec=train/spec.json --gcs-bucket=${BUCKET} --gcs-object=training/jobs/<id>/model.pt"
