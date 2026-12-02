# Local test IMAPS server

This standalone sandbox runs the official `dovecot/dovecot:2.4.3` image. It exposes only encrypted IMAP, bound to `127.0.0.1:993`; it does not provide SMTP, mail delivery, or inference. The only configured login is `benchmark` / `benchmark-test-only` (test-only credentials).

The setup script copies `benchmark.mbox` into ignored `.runtime/mail/` storage before startup. Dovecot writes its mbox metadata and indexes to this disposable copy; the checked-in fixture is never mounted into the container. A local self-signed certificate with `localhost` and `127.0.0.1` SANs is generated under the ignored `.runtime/` directory.

## Start and stop

From the repository root:

```sh
cd deploy/test-mail
./setup.sh
docker compose up -d
```

`./setup.sh` requires `benchmark.mbox` and OpenSSL, and should be run while the sandbox is stopped so it can create a fresh mailbox copy. To see the server log, run `docker compose logs -f imap` from this directory.

Stop and remove the container and disposable mailbox/certificate with:

```sh
./stop.sh
```

## Ingest and benchmark

Start the separately deployed inference API first; this sandbox does not start or stop it. If the local CPU API is available, use its OpenAI-compatible endpoint at `http://127.0.0.1:9293/v1`. From the repository root, export the IMAPS settings and point `MAIL_API_BASE` at the inference endpoint:

```sh
export IMAP_HOST=127.0.0.1
export IMAP_USER=benchmark
export IMAP_PASSWORD=benchmark-test-only
export IMAP_MAILBOX=INBOX
export MAIL_API_BASE=http://127.0.0.1:9293/v1

db="$(mktemp /tmp/mail-qa-imap.XXXXXX)"
time python3 mail_qa.py --db "$db" ingest --imap --limit 20
time python3 mail_qa.py --db "$db" ask 'At what local time was the fire drill scheduled for January 15, 2024?'
time python3 mail_qa.py --db "$db" ask 'Um wie viel Uhr beginnt die Nachtschicht laut dem neuen Raffinerie-Schichtplan?'
```

The two questions should return **10:00 AM local time** and **21:30 Uhr**, respectively, with IMAP source citations.

Use a new database path for each timing run. To ingest all 300 messages, use a fresh database and omit `--limit`:

```sh
db="$(mktemp /tmp/mail-qa-imap-full.XXXXXX)"
time python3 mail_qa.py --db "$db" ingest --imap
```

If the CPU API is unavailable, start the [standalone inference deployment](../llama-cpu/README.md) first. The corpus is fictional; see its [attribution and license](CORPUS-LICENSE).

The server requires TLS, but the local certificate is self-signed. Current `mail_qa.py` calls the standard-library `IMAP4_SSL` without an explicit SSL context, so it does not verify that server certificate. This server does not request client certificates. Keep the sandbox and test credentials local; do not expose it to untrusted networks.
