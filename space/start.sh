#!/usr/bin/env bash
# The model server listens only inside the container; the web page talks to it.
llama-server -m /opt/model.gguf --jinja --host 127.0.0.1 --port 8088 -c 2048 --parallel 1 &
exec python app.py
