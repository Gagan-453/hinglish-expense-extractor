# Same serving stack as the evaluation: llama.cpp's llama-server + the project's own extractor code.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv git curl ca-certificates libgomp1 libcurl4t64 \
    && rm -rf /var/lib/apt/lists/*

# llama.cpp CPU build, pinned
ARG LLAMA=b13171
RUN curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA/llama-$LLAMA-bin-ubuntu-x64.tar.gz \
        | tar xz -C /opt && mv /opt/llama-$LLAMA /opt/llama
ENV LD_LIBRARY_PATH=/opt/llama PATH=/opt/llama:/opt/venv/bin:$PATH

# the fine-tuned model (2 GB)
RUN curl -fsSL -o /opt/model.gguf \
        https://huggingface.co/Gagan-453/Llama-3.2-3B-hinglish-expense-GGUF/resolve/main/model-Q4_0.gguf

# project code, pinned to a commit
ARG REPO_REF=main
RUN python3 -m venv /opt/venv && pip install --no-cache-dir gradio \
        "hinglish-expense @ git+https://github.com/Gagan-453/hinglish-expense-extractor@$REPO_REF"

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user app.py start.sh ./
EXPOSE 7860
CMD ["bash", "start.sh"]
