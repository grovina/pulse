#!/usr/bin/env bash
# Launch a Pulse trainer run on a Cloud Batch Spot VM with a hard ceiling on
# billed time.
#
#   deploy/launch.sh --max-hours 4 [--image-tag SHA] [--machine-type e2-standard-4] \
#     [--on-demand] [--dry-run] -- --gcs-bucket=... --gcs-object=... <train flags>
#
# --max-hours H is required. It does two things:
#   * train.py gets --deadline-hours=H: the whole job (training, then the final
#     validation, board, checkpoint and uploads) is planned to end by H hours
#     after process start, and training stops early enough to leave
#     --final-reserve-min for those steps.
#   * Cloud Batch gets maxRunDuration = H hours + MARGIN_S (10 min for VM boot,
#     image pull, and upload), so the platform kills and deletes the VM at the
#     ceiling even if the code misbehaves.
# Everything after `--` goes to the trainer as is (a --deadline-hours there is
# refused). --dry-run prints the command, Batch config, and cost bound and runs
# nothing.
#
# Spot VMs run the exact same trainer container image as before at ~10x lower
# cost than Cloud Run Jobs (~$0.04/h for e2-standard-4 Spot in europe-west1 vs
# $0.374/h on Cloud Run 4 vCPU / 16 GiB). maxRetryCount is 0 so a preemption
# cannot silently double-bill; last_good.pt is uploaded every epoch to GCS and
# can be resumed with --resume-from.
#
# Env: PROJECT (grovina-pulse), REGION (europe-west1), REPO (pulse),
# IMAGE_TAG (latest), MACHINE_TYPE (e2-standard-4), PROVISIONING_MODEL (SPOT),
# BOOT_DISK_GB (30), TRAINER_CPU_MILLI, TRAINER_MEMORY_MIB, JOB_NAME.
set -euo pipefail

PROJECT="${PROJECT:-grovina-pulse}"
REGION="${REGION:-europe-west1}"
REPO="${REPO:-pulse}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
MACHINE_TYPE="${MACHINE_TYPE:-e2-standard-4}"
PROVISIONING_MODEL="${PROVISIONING_MODEL:-SPOT}"
BOOT_DISK_GB="${BOOT_DISK_GB:-30}"
MARGIN_S=600

usage() {
  echo "usage: $0 --max-hours H [--image-tag TAG] [--machine-type TYPE] [--on-demand] [--dry-run] -- <trainer args>" >&2
  exit 2
}

MAX_HOURS=""
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --max-hours) MAX_HOURS="${2:-}"; shift 2 || usage ;;
    --max-hours=*) MAX_HOURS="${1#*=}"; shift ;;
    --image-tag) IMAGE_TAG="${2:-}"; shift 2 || usage ;;
    --image-tag=*) IMAGE_TAG="${1#*=}"; shift ;;
    --machine-type) MACHINE_TYPE="${2:-}"; shift 2 || usage ;;
    --machine-type=*) MACHINE_TYPE="${1#*=}"; shift ;;
    --on-demand) PROVISIONING_MODEL="STANDARD"; shift ;;
    --spot) PROVISIONING_MODEL="SPOT"; shift ;;
    --dry-run) DRY=1; shift ;;
    --) shift; break ;;
    *) echo "unknown option: $1 (trainer args go after --)" >&2; usage ;;
  esac
done
[ -n "$MAX_HOURS" ] || { echo "--max-hours is required: it is the ceiling on billed time" >&2; usage; }
[[ "$MAX_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk "BEGIN{exit !($MAX_HOURS > 0)}" \
  || { echo "--max-hours must be a positive number" >&2; usage; }
for a in "$@"; do
  case "$a" in
    --deadline-hours*) echo "do not pass --deadline-hours; --max-hours sets it" >&2; exit 2 ;;
  esac
done

TIMEOUT_S="$(awk "BEGIN{printf \"%d\", $MAX_HOURS*3600 + $MARGIN_S}")"

# Default per-task computeResource and approximate europe-west1 hourly USD rates
# (VM + 30 GB pd-balanced boot disk). Check https://cloud.google.com/compute/vm-instance-pricing
# before treating the quote as exact.
case "${MACHINE_TYPE}:${PROVISIONING_MODEL}" in
  e2-standard-4:SPOT)     DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=14336; RATE_HR="0.040" ;;
  e2-standard-4:STANDARD) DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=14336; RATE_HR="0.152" ;;
  e2-standard-8:SPOT)     DEFAULT_CPU_MILLI=8000; DEFAULT_MEM_MIB=28672; RATE_HR="0.076" ;;
  e2-standard-8:STANDARD) DEFAULT_CPU_MILLI=8000; DEFAULT_MEM_MIB=28672; RATE_HR="0.300" ;;
  e2-highmem-4:SPOT)      DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=28672; RATE_HR="0.056" ;;
  e2-highmem-4:STANDARD)  DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=28672; RATE_HR="0.204" ;;
  n2-standard-4:SPOT)     DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=14336; RATE_HR="0.054" ;;
  n2-standard-4:STANDARD) DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=14336; RATE_HR="0.218" ;;
  c3-standard-4:SPOT)     DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=14336; RATE_HR="0.062" ;;
  c3-standard-4:STANDARD) DEFAULT_CPU_MILLI=4000; DEFAULT_MEM_MIB=14336; RATE_HR="0.236" ;;
  *)
    DEFAULT_CPU_MILLI=4000
    DEFAULT_MEM_MIB=14336
    RATE_HR="0.050"
    ;;
esac
CPU_MILLI="${TRAINER_CPU_MILLI:-$DEFAULT_CPU_MILLI}"
MEM_MIB="${TRAINER_MEMORY_MIB:-$DEFAULT_MEM_MIB}"

COST="$(awk "BEGIN{printf \"%.2f\", ($TIMEOUT_S / 3600.0) * $RATE_HR}")"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/trainer:${IMAGE_TAG}"
JOB_NAME="${JOB_NAME:-pulse-trainer-$(date -u +%Y%m%d-%H%M%S)}"

CONFIG_JSON="$(python3 - "$IMAGE_URI" "$TIMEOUT_S" "$CPU_MILLI" "$MEM_MIB" "$MACHINE_TYPE" "$PROVISIONING_MODEL" "$BOOT_DISK_GB" "trainer@${PROJECT}.iam.gserviceaccount.com" "--deadline-hours=${MAX_HOURS}" "$@" <<'PY'
import json, sys
image_uri, timeout_s, cpu_milli, mem_mib, machine_type, prov, disk_gb, sa, *commands = sys.argv[1:]
cfg = {
    "taskGroups": [
        {
            "taskCount": 1,
            "taskSpec": {
                "runnables": [
                    {
                        "container": {
                            "imageUri": image_uri,
                            "commands": commands,
                        }
                    }
                ],
                "computeResource": {
                    "cpuMilli": int(cpu_milli),
                    "memoryMib": int(mem_mib),
                },
                "maxRunDuration": f"{timeout_s}s",
                "maxRetryCount": 0,
            },
        }
    ],
    "allocationPolicy": {
        "instances": [
            {
                "policy": {
                    "machineType": machine_type,
                    "provisioningModel": prov,
                    "bootDisk": {
                        "type": "pd-balanced",
                        "sizeGb": int(disk_gb),
                    },
                }
            }
        ],
        "serviceAccount": {
            "email": sa,
        },
    },
    "logsPolicy": {
        "destination": "CLOUD_LOGGING",
    },
}
print(json.dumps(cfg, indent=2))
PY
)"

echo "ceiling: ${MAX_HOURS} h of training job + ${MARGIN_S}s margin = ${TIMEOUT_S}s maxRunDuration"
echo "vm: ${MACHINE_TYPE} (${PROVISIONING_MODEL}, ${BOOT_DISK_GB} GB pd-balanced); image: ${IMAGE_URI}"
echo "max cost about \$${COST} (est. \$${RATE_HR}/h in ${REGION})"

if [ "$DRY" = 1 ]; then
  echo "dry run: gcloud batch jobs submit ${JOB_NAME} --project ${PROJECT} --location ${REGION} --config -"
  printf '%s\n' "$CONFIG_JSON"
  exit 0
fi

TMP_CFG="$(mktemp /tmp/pulse-batch-XXXXXX.json)"
trap 'rm -f "$TMP_CFG"' EXIT
printf '%s\n' "$CONFIG_JSON" > "$TMP_CFG"

gcloud batch jobs submit "$JOB_NAME" \
  --project "$PROJECT" \
  --location "$REGION" \
  --config "$TMP_CFG"

echo "status: gcloud batch jobs describe ${JOB_NAME} --project ${PROJECT} --location ${REGION}"
echo "logs:   gcloud logging read 'labels.job_uid=\"'\$(gcloud batch jobs describe ${JOB_NAME} --project ${PROJECT} --location ${REGION} --format='value(uid)')'\"' --project ${PROJECT} --order=asc --format='value(textPayload)'"
