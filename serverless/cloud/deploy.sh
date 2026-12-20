#!/usr/bin/env bash
# Deploy the serverless inference stack. See serverless/DEPLOYMENT_PLAN.md.
#
#   serverless/cloud/deploy.sh ecr     create/update the ECR repository stack
#   serverless/cloud/deploy.sh image   build the ARM64 image and push it (skipped if the tag exists)
#   serverless/cloud/deploy.sh api     create/update the Lambda + HTTP API stack for the pushed image
#   serverless/cloud/deploy.sh all     all three, in order
#
# Prerequisites: `aws login --profile football-serverless`, Docker running, and
# serverless/build/model.json from serverless/export_model.py. Re-running is safe:
# CloudFormation applies only changes, and an image tag that already exists is reused.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SERVERLESS="$(dirname "$HERE")"
# shellcheck source-path=SCRIPTDIR
source "$HERE/config.sh"
IMAGE_FILE="$SERVERLESS/build/image-uri.txt"

deploy_stack() { # name template [extra args...]
  local name="$1" template="$2"; shift 2
  local status; status="$(stack_status "$name")"
  if [ "$status" = ROLLBACK_COMPLETE ]; then
    die "$name is in ROLLBACK_COMPLETE (a failed first create). Inspect it, then delete it with destroy.sh before redeploying."
  fi
  if ! aws cloudformation deploy --stack-name "$name" --template-file "$template" \
      --tags "$PROJECT_TAG" --no-fail-on-empty-changeset "$@"; then
    show_failures "$name"
    die "deploying $name failed"
  fi
}

deploy_ecr() {
  step "ECR repository stack ($ECR_STACK)"
  deploy_stack "$ECR_STACK" "$SERVERLESS/infra/ecr.yaml" \
    --parameter-overrides "RepositoryName=$REPOSITORY" "FunctionNamePrefix=$FUNCTION_PREFIX"
  stack_output "$ECR_STACK" RepositoryUri
}

build_and_push() {
  step "Image ($PLATFORM)"
  [ -f "$SERVERLESS/build/model.json" ] || die "serverless/build/model.json missing; run serverless/export_model.py first"
  if ! docker info >/dev/null 2>&1; then die "Docker is not running"; fi
  local uri registry tag digest media
  uri="$(stack_output "$ECR_STACK" RepositoryUri)"; [ -n "$uri" ] || die "deploy the ECR stack first"
  registry="${uri%%/*}"
  tag="$(python3 "$HERE/context_tag.py")"
  echo "build context tag: $tag"

  if aws ecr describe-images --repository-name "$REPOSITORY" --image-ids "imageTag=$tag" >/dev/null 2>&1; then
    echo "image $tag already in ECR; not rebuilding (tags are immutable and content-addressed)"
  else
    # One platform, no attestations: Lambda needs a single image manifest, not an index.
    docker buildx build --platform "$PLATFORM" --provenance=false --sbom=false --load -t "$uri:$tag" "$SERVERLESS"
    aws ecr get-login-password | docker login --username AWS --password-stdin "$registry" >/dev/null
    trap 'docker logout "'"$registry"'" >/dev/null 2>&1 || true' EXIT
    docker push "$uri:$tag"
  fi

  read -r digest media < <(aws ecr describe-images --repository-name "$REPOSITORY" --image-ids "imageTag=$tag" \
    --query 'imageDetails[0].[imageDigest,imageManifestMediaType]' --output text)
  case "$media" in
    application/vnd.docker.distribution.manifest.v2+json|application/vnd.oci.image.manifest.v1+json) ;;
    *) die "pushed image has manifest type $media; Lambda needs a single-platform image manifest" ;;
  esac
  echo "$uri@$digest" >"$IMAGE_FILE"
  echo "image: $uri@$digest ($media)"
}

deploy_api() {
  step "Lambda + HTTP API stack ($API_STACK)"
  local image="${IMAGE_URI:-}"
  [ -n "$image" ] || { [ -f "$IMAGE_FILE" ] && image="$(cat "$IMAGE_FILE")"; }
  [ -n "$image" ] || die "no image; run '$0 image' or set IMAGE_URI=<repo>@sha256:<digest>"
  echo "image: $image"
  deploy_stack "$API_STACK" "$SERVERLESS/infra/api.yaml" --capabilities CAPABILITY_IAM \
    --parameter-overrides "ImageUri=$image" "FunctionNamePrefix=$FUNCTION_PREFIX" \
      "ThrottleRateLimit=$THROTTLE_RATE" "ThrottleBurstLimit=$THROTTLE_BURST" "LogRetentionDays=$LOG_RETENTION_DAYS"
  aws cloudformation describe-stacks --stack-name "$API_STACK" --query 'Stacks[0].Outputs' --output table
}

preflight
case "${1:-}" in
  ecr) deploy_ecr ;;
  image) build_and_push ;;
  api) deploy_api ;;
  all) deploy_ecr; build_and_push; deploy_api ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
