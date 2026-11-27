#!/usr/bin/env bash
set -euo pipefail
directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
app=$(<"$directory/app-name")
# shellcheck source=config.sh
source "$directory/config.sh"
load_config "$1"
validate_app_config
ip=${2:-}
expected_ip=${3:-}
host=https://$APP_HOST
origin=()
if [[ -n $ip ]]; then origin=(--resolve "$APP_HOST:443:$ip" --resolve "$APP_HOST:80:$ip"); fi
response=$(mktemp)
trap 'rm -f -- "$response"' EXIT
curl_args=(--noproxy '*' --silent --show-error --connect-timeout 5 --max-time 12)
authenticated() {
    curl "${curl_args[@]}" "${origin[@]}" --config \
        <(printf 'user = "%s:%s"\n' "$OPERATOR_USER" "$OPERATOR_PASSWORD") "$@"
}
expect() {
    [[ $1 == "$2" ]] || fail "$3 returned HTTP $1 (expected $2)."
}

expect_dns() {
    [[ -n $expected_ip ]] || return 0
    python3 - "$1" "$expected_ip" <<'PYTHON'
import socket
import sys

try:
    addresses = {entry[4][0] for entry in socket.getaddrinfo(sys.argv[1], 443, socket.AF_INET)}
except OSError as error:
    sys.exit(str(error))
if addresses != {sys.argv[2]}:
    sys.exit(f"Waiting for {sys.argv[1]} to resolve to {sys.argv[2]}. Currently: {', '.join(sorted(addresses))}")
PYTHON
}
expect_dns "$APP_HOST"
expect "$(curl "${curl_args[@]}" "${origin[@]}" -o /dev/null -w '%{http_code}' "http://$APP_HOST/")" 301 'HTTP redirect'
expect "$(curl "${curl_args[@]}" "${origin[@]}" -D "$response" -o /dev/null -w '%{http_code}' "$host/")" 401 'Operator gate'
grep -iq '^www-authenticate: basic ' "$response" || fail 'Missing operator challenge.'
expect "$(authenticated -o /dev/null -w '%{http_code}' "$host/")" 200 'Operator UI'

authenticated --fail "$host/api/info" | python3 -c '
import json, sys
info = json.load(sys.stdin)
assert info["ready"] and info["calibrated"] and info["device"] == "cpu", info
print("Loaded calibrated CPU checkpoint", info["checkpoint"])
'
authenticated --fail -H 'Content-Type: application/json' \
    --data '{"case":"reviews","text":"A warm, thoughtful film with excellent acting."}' \
    "$host/api/predict" | python3 -c '
import json, sys
result = json.load(sys.stdin)
assert result["case"] == "reviews" and result["encoder_passes"] == 1 and result["calibrated"], result
'
printf '%s passed HTTPS, operator UI, checkpoint, and real inference checks (%s).\n' "$app" "${ip:-public DNS}"
