#!/bin/sh
set -eu

sandbox_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$sandbox_dir"
docker compose down
rm -rf "$sandbox_dir/.runtime"
