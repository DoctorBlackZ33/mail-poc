# CPU llama.cpp server

This standalone deployment uses the official `ghcr.io/ggml-org/llama.cpp:server-v1.1.0` image. It is CPU-only, configured for eight threads on an Intel i7-9700T, and binds to host loopback; it adds no proxy and is not an app dependency. The three GGUF weights total about 10 GB; allow at least 16 GB of RAM.

From this directory, download the pinned models and start the server:

```sh
sh ./download-models.sh
docker compose up -d
docker compose logs -f
```

The API base is `http://127.0.0.1:9293/v1`; `GET http://127.0.0.1:9293/v1/models` lists the model IDs. Existing mail clients can use `MAIL_API_BASE=http://127.0.0.1:9293/v1` to select this server.

- `mail-qwen3-embedding-0.6b` embeds mail chunks (`/v1/embeddings`).
- `mail-qwen3-reranker-0.6b` reranks search candidates (`/v1/rerank`).
- `mail-gemma4-e4b` generates chat answers (`/v1/chat/completions`).

Set `LLAMA_PORT` to change the host port. Set `LLAMA_MODELS_DIR` for both model download and Compose to use another model directory; it may be absolute or relative to this folder. For example:

```sh
LLAMA_PORT=9393 docker compose up -d
LLAMA_MODELS_DIR=/srv/llama-models sh ./download-models.sh
LLAMA_MODELS_DIR=/srv/llama-models docker compose up -d
```

Stop the server with `docker compose down`.
