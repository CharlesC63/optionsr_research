#!/usr/bin/env bash
# OptionsR — sync raw data and large feature matrices to S3.
#
# Why this script exists:
#   GitHub blocks files >100 MB and chokes on tens of thousands of small files.
#   The optionsr_research GitHub repo is code + reports only. Raw ORATS data
#   and the large feature matrices live in S3 instead.
#
# What it uploads:
#   1. orats_data/                                          (~4.3 GB, ~24K files)
#   2. The 3 large feature_matrix_v3 parquets               (~175 MB total)
#
# What it does NOT upload:
#   The contents of the GitHub repo (those are already versioned in git).
#
# Prereqs:
#   - AWS CLI v2 installed and configured (`aws configure` or env vars)
#   - The configured IAM identity has s3:CreateBucket + s3:PutObject in the
#     target region.
#
# Usage:
#   ./scripts/sync_to_s3.sh                       # defaults below
#   BUCKET=my-bucket REGION=us-west-2 ./scripts/sync_to_s3.sh
#   DRY_RUN=1 ./scripts/sync_to_s3.sh             # preview only

set -euo pipefail

BUCKET="${BUCKET:-optionsr-research-raw-2026}"
REGION="${REGION:-us-east-1}"
DRY_RUN="${DRY_RUN:-0}"

# Where this script expects to find data on disk.
# Override with env vars if your layout differs.
WORKSPACE_DIR="${WORKSPACE_DIR:-$HOME/workspace}"
ORATS_DIR="${ORATS_DIR:-$WORKSPACE_DIR/orats_data}"
RESEARCH_DIR="${RESEARCH_DIR:-$WORKSPACE_DIR/optionsr_research}"

DRY_FLAG=""
if [ "$DRY_RUN" = "1" ]; then
  DRY_FLAG="--dryrun"
  echo "[dry-run mode — no files will be uploaded]"
fi

echo "Target: s3://$BUCKET (region $REGION)"
echo

# --- Create bucket if needed ---
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  echo "Bucket s3://$BUCKET not found — creating in $REGION..."
  if [ "$REGION" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "$BUCKET" --region "$REGION"
  else
    aws s3api create-bucket \
      --bucket "$BUCKET" \
      --region "$REGION" \
      --create-bucket-configuration "LocationConstraint=$REGION"
  fi
  aws s3api put-bucket-versioning \
    --bucket "$BUCKET" \
    --versioning-configuration Status=Enabled
  aws s3api put-public-access-block \
    --bucket "$BUCKET" \
    --public-access-block-configuration \
    "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true"
  echo "Bucket created with versioning + public-access-block enabled."
else
  echo "Bucket s3://$BUCKET already exists — skipping create."
fi
echo

# --- 1. ORATS raw data ---
if [ -d "$ORATS_DIR" ]; then
  echo "Syncing $ORATS_DIR  ->  s3://$BUCKET/orats_data/"
  aws s3 sync "$ORATS_DIR" "s3://$BUCKET/orats_data/" $DRY_FLAG \
    --no-progress \
    --storage-class STANDARD_IA
  echo "ORATS sync done."
else
  echo "WARN: $ORATS_DIR does not exist — skipping ORATS sync."
fi
echo

# --- 2. Large feature matrices ---
echo "Uploading large feature matrices to s3://$BUCKET/feature_matrices/"
for f in \
  "$RESEARCH_DIR/feature_matrix_v3_regime_expanded.parquet" \
  "$RESEARCH_DIR/feature_matrix_v3_regime_expanded_leakfree.parquet" \
  "$RESEARCH_DIR/feature_matrix_v3_regime_expanded_leakfree_plus_volume.parquet"
do
  if [ -f "$f" ]; then
    aws s3 cp "$f" "s3://$BUCKET/feature_matrices/$(basename "$f")" $DRY_FLAG \
      --storage-class STANDARD_IA
  else
    echo "WARN: $f not found — skipping."
  fi
done
echo

# --- 3. Manifest ---
MANIFEST=$(mktemp)
{
  echo "OptionsR S3 sync manifest"
  echo "Generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Bucket: $BUCKET"
  echo "Region: $REGION"
  echo
  echo "--- top-level objects ---"
  aws s3 ls "s3://$BUCKET/" --recursive --summarize 2>/dev/null | tail -20
} > "$MANIFEST"

if [ "$DRY_RUN" != "1" ]; then
  aws s3 cp "$MANIFEST" "s3://$BUCKET/manifest_$(date -u +%Y%m%dT%H%M%SZ).txt"
fi
cat "$MANIFEST"
rm -f "$MANIFEST"

echo
echo "Done."
