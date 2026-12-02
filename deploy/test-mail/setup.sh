#!/bin/sh
set -eu

sandbox_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$sandbox_dir"

if [ ! -s benchmark.mbox ]; then
  echo "benchmark.mbox is missing or empty in $sandbox_dir" >&2
  exit 1
fi
if ! command -v openssl >/dev/null 2>&1; then
  echo "OpenSSL is required to create the local IMAPS certificate" >&2
  exit 1
fi

runtime="$sandbox_dir/.runtime"
mkdir -p "$runtime"
chmod 700 "$runtime"

# Rebuild only the disposable mailbox copy; Dovecot never mounts the fixture.
rm -rf "$runtime/mail"
mkdir -p "$runtime/mail/mail" "$runtime/mail/index"
cp benchmark.mbox "$runtime/mail/mail/INBOX"
chmod 0777 "$runtime/mail" "$runtime/mail/mail" "$runtime/mail/index"
chmod 0666 "$runtime/mail/mail/INBOX"

# The rootless image runs as vmail (UID 1000). The key is readable in the
# container, but its host-side parent directory remains private (mode 0700).
mkdir -p "$runtime/certs"
chmod 0755 "$runtime/certs"
umask 077
openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 365 \
  -keyout "$runtime/certs/tls.key" \
  -out "$runtime/certs/tls.crt" \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
chmod 0644 "$runtime/certs/tls.key" "$runtime/certs/tls.crt"

printf 'Prepared a fresh mbox copy and localhost TLS certificate in %s\n' "$runtime"
