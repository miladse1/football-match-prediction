# Shared settings for deploy.sh and destroy.sh. Override any of them in the environment.
# shellcheck shell=bash
: "${AWS_PROFILE:=football-serverless}"
: "${EXPECTED_REGION:=us-east-2}"        # the region the account's organization policy allows
: "${ECR_STACK:=football-serverless-ecr}"
: "${API_STACK:=football-serverless-api}"
: "${REPOSITORY:=football-inference}"
: "${FUNCTION_PREFIX:=football-inference}"
: "${PLATFORM:=linux/arm64}"              # must match Architectures in infra/api.yaml
: "${THROTTLE_RATE:=10}"
: "${THROTTLE_BURST:=20}"
: "${LOG_RETENTION_DAYS:=7}"
# shellcheck disable=SC2034  # used by the scripts that source this file
PROJECT_TAG="Project=football-serverless"
export AWS_PROFILE AWS_PAGER=""

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

command -v aws >/dev/null || die "AWS CLI v2 not found"
REGION="$(aws configure get region --profile "$AWS_PROFILE" || true)"
[ "$REGION" = "$EXPECTED_REGION" ] || die "profile $AWS_PROFILE uses region '${REGION}', expected $EXPECTED_REGION"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"

preflight() {
  local identity
  identity="$(aws sts get-caller-identity --query '[Account,Arn]' --output text 2>&1)" \
    || die "not authenticated; run: aws login --profile $AWS_PROFILE ($identity)"
  ACCOUNT_ID="${identity%%$'\t'*}"
  printf 'account %s, region %s, caller %s\n' "$ACCOUNT_ID" "$REGION" "${identity#*$'\t'}"
  if [ -n "${EXPECTED_ACCOUNT:-}" ] && [ "$ACCOUNT_ID" != "$EXPECTED_ACCOUNT" ]; then
    die "account $ACCOUNT_ID is not EXPECTED_ACCOUNT=$EXPECTED_ACCOUNT"
  fi
}

stack_status() {
  aws cloudformation describe-stacks --stack-name "$1" --query 'Stacks[0].StackStatus' --output text 2>/dev/null || echo NONE
}

stack_output() {
  aws cloudformation describe-stacks --stack-name "$1" --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text
}

show_failures() {
  aws cloudformation describe-stack-events --stack-name "$1" \
    --query "StackEvents[?contains(ResourceStatus,'FAILED')].[LogicalResourceId,ResourceStatus,ResourceStatusReason]" \
    --output table >&2 || true
}
