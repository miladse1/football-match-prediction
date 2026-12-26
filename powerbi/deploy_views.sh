#!/usr/bin/env bash
# Create or update the Power BI views. Only touches the matchlab_bi schema.
# Usage: powerbi/deploy_views.sh <databricks-profile>
set -euo pipefail
profile="${1:?usage: deploy_views.sh <databricks-profile>}"
cd "$(dirname "$0")/sql"
for file in 0*.sql; do
  echo "Applying ${file}"
  databricks experimental aitools tools query --file "$file" --profile "$profile" >/dev/null
done
