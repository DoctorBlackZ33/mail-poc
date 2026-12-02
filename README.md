# Minimal mail Q&A

Ask questions over a directory of `.eml` files or an IMAP mailbox. Python reads the mail, sends text chunks to an embedding endpoint, and stores the chunks and vectors in SQLite. A question goes through cosine search, optional reranking, then a chat model that answers from the selected mail and names its sources.

## Try it

Requires Python 3.10+ and an inference server. No Python packages, containers, or separate database. `MAIL_API_BASE` defaults to `http://127.0.0.1:9292/v1`; set it explicitly to use a server on another host.

```sh
(
  export MAIL_API_BASE=http://100.91.220.80:9292/v1  # fictional demo only
  python3 mail_qa.py --db demo.sqlite3 ingest examples/mail
  python3 mail_qa.py --db demo.sqlite3 ask 'What is the corrected departure time of the Cedar ferry?'
  python3 mail_qa.py --db demo.sqlite3 ask 'In welchem Raum ist der Reparaturtreff am Dienstag?'
  python3 mail_qa.py --db demo.sqlite3 chat  # independent questions; Ctrl-D to exit
)
```

The examples are fictional. Expected answers: **14:25** and **Raum B-17**. Asking for the ferry fare should produce no answer: the mail does not give one.

The server needs `/v1/embeddings`, `/v1/chat/completions`, and, when enabled, `/v1/rerank`. The default models are `mail-qwen3-embedding-0.6b`, `mail-gemma4-e4b`, and `mail-qwen3-reranker-0.6b`. Override via `MAIL_EMBED_MODEL`, `MAIL_CHAT_MODEL`, and `MAIL_RERANK_MODEL`. Set `MAIL_RERANK_MODEL=''` for cosine-only retrieval. Set `MAIL_API_KEY` for endpoints that require a bearer token. Use a new database after switching embedding models.

## Use your own mail

```sh
python3 mail_qa.py --db local.sqlite3 ingest /path/to/eml-directory
```

For IMAP over TLS, set `IMAP_HOST`, `IMAP_USER`, `IMAP_PASSWORD`, and optionally `IMAP_MAILBOX` (default `INBOX`). Start with a bounded read:

```sh
python3 mail_qa.py --db local.sqlite3 ingest --imap --limit 20
```

Ingest is read-only and skips already indexed messages. The SQLite file is a snapshot, not a mailbox sync; deleting a message from the mailbox does not remove it from the index. Attachments are not indexed. Search scans local vectors, so start small. Nothing sends or modifies mail. The database contains plaintext email, and your inference server receives the indexed text, queries, and selected evidence. Use a trusted endpoint and avoid sending private data to a shared test server.

Already normalized MailEx and OMQ `.eml` files from the earlier PoC can be ingested directly. MailEx is Enron-derived and may contain personal data; its dates were synthesized. OMQ is German support mail under CC BY-NC-SA 4.0. Neither supplies question/answer gold labels. For evaluation, [ConcurrentQA](https://github.com/facebookresearch/concurrentqa) has English email-only questions with evidence, [CodE Alltag S](https://github.com/codealltag/CodEAlltag_pS) is German email to label yourself, and [Sinabis](https://huggingface.co/datasets/sinabis-group/sinabis-1k-synthetic-emails) provides fictional bilingual `.eml` files suitable for testing a shared endpoint.

```sh
python3 -m unittest discover -s tests -v
```
