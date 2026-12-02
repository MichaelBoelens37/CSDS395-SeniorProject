#!/usr/bin/env bash
# Copies the database password from backend/.env into the Azure container app's
# secret store (as "db-password") and points DB_PASSWORD at it. Run it yourself
# once, and again if the password changes:
#
#   bash backend/scripts/set_azure_db_password.sh
#
# The password is read the same way the backend reads it and goes straight to
# Azure; it isn't printed.
set -euo pipefail
cd "$(dirname "$0")/.."

RG="${RG:-capstone}"
APP="${APP:-capstone-backend}"
AZ="${AZ:-$(command -v az || echo "$HOME/azure-cli/bin/az")}"

PASSWORD="$(.venv/bin/python -c 'from app.config import get_settings; print(get_settings().db_password, end="")')"
if [ -z "$PASSWORD" ]; then
  echo "No db_password found in backend/.env" >&2
  exit 1
fi

"$AZ" containerapp secret set -g "$RG" -n "$APP" --secrets "db-password=$PASSWORD" -o none --only-show-errors
"$AZ" containerapp update -g "$RG" -n "$APP" --set-env-vars "DB_PASSWORD=secretref:db-password" -o none --only-show-errors
echo "Done: $APP now reads DB_PASSWORD from its db-password secret."
