#!/usr/bin/env bash
# Delete every AWS resource the serverless inference deployment created, then verify.
#
#   serverless/cloud/destroy.sh --yes
#
# Order: the API stack (functions, role, routes, log groups) first, then the ECR stack,
# which also deletes the images (EmptyOnDelete). Finally it lists anything still tagged
# Project=football-serverless and any leftover log groups; both should be empty.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SERVERLESS="$(dirname "$HERE")"
# shellcheck source-path=SCRIPTDIR
source "$HERE/config.sh"

[ "${1:-}" = "--yes" ] || { sed -n '2,8p' "$0"; die "refusing to delete without --yes"; }
preflight

delete_stack() {
  local name="$1"
  if [ "$(stack_status "$name")" = NONE ]; then
    echo "$name: not found (already deleted)"
    return
  fi
  step "Deleting $name"
  aws cloudformation delete-stack --stack-name "$name"
  if ! aws cloudformation wait stack-delete-complete --stack-name "$name"; then
    show_failures "$name"
    die "deleting $name did not complete; see the events above"
  fi
  echo "$name deleted"
}

delete_stack "$API_STACK"
delete_stack "$ECR_STACK"
rm -f "$SERVERLESS/build/image-uri.txt"

step "Verification (all lists should be empty)"
echo "resources tagged $PROJECT_TAG:"
aws resourcegroupstaggingapi get-resources --tag-filters "Key=${PROJECT_TAG%%=*},Values=${PROJECT_TAG#*=}" \
  --query 'ResourceTagMappingList[].ResourceARN' --output text
echo "log groups /aws/lambda/$FUNCTION_PREFIX*:"
aws logs describe-log-groups --log-group-name-prefix "/aws/lambda/$FUNCTION_PREFIX" --query 'logGroups[].logGroupName' --output text
echo "IAM roles under /football-serverless/ (IAM is not covered by the tagging API):"
aws iam list-roles --path-prefix /football-serverless/ --query 'Roles[].RoleName' --output text
echo "ECR repository $REPOSITORY:"
aws ecr describe-repositories --repository-names "$REPOSITORY" --query 'repositories[].repositoryUri' --output text 2>/dev/null || echo "(none)"
echo
echo "Local leftovers you may also remove: docker image rm \$(docker images -q '*/$REPOSITORY') ; aws logout --profile $AWS_PROFILE"
