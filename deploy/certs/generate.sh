#!/usr/bin/env bash
# Makes a self-signed TLS certificate for the load balancer, in this directory: server.crt and server.key.
# The certificate is its own CA, so give server.crt to whatever calls the API, e.g.
#   uv run python -m chatbot.web --api-url https://localhost:8443 --api-ca-cert deploy/certs/server.crt
#
#   deploy/certs/generate.sh [extra host name or IP address ...]
#
# It is valid for localhost, 127.0.0.1 and ::1, and for nginx, the name the web app's container calls the API by in
# Docker Compose, plus the extra names you pass. It does nothing if a certificate is
# already there; delete the two files to make a new one. For a real deployment use a certificate from your own CA or
# Let's Encrypt instead, saved under the same two file names.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -f server.crt && -f server.key ]]; then
    echo "server.crt and server.key already exist, leaving them as they are"
    exit 0
fi

san="DNS:localhost,DNS:nginx,IP:127.0.0.1,IP:::1"
for name in "$@"; do
    if [[ "$name" =~ ^[0-9.]+$ || "$name" == *:* ]]; then san+=",IP:$name"; else san+=",DNS:$name"; fi
done

umask 077
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 365 \
    -keyout server.key -out server.crt -subj "/CN=localhost" \
    -addext "subjectAltName=$san" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,digitalSignature,keyEncipherment,keyCertSign" \
    -addext "extendedKeyUsage=serverAuth"
chmod 644 server.crt
echo "Made server.crt and server.key, valid for 365 days for: $san"
