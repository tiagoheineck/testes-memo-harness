# Imagem do experimento: vLLM + repositório oficial do MEMO + código do projeto.
# Padrão: vLLM 0.10.2, a mesma versão do repositório oficial, que usa CUDA 12.8 e exige driver NVIDIA >= 570.
# Com driver mais antigo, troque VLLM_IMAGE no .env (ver README, seção "Driver NVIDIA").
ARG VLLM_IMAGE=vllm/vllm-openai:v0.10.2
FROM ${VLLM_IMAGE}

ARG MEMO_COMMIT=HEAD
ARG WITH_LLAMACPP=1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf_cache \
    MEMO_REPO=/opt/MeMo \
    MODELS_DIR=/models \
    GGUF_DIR=/models/gguf \
    LLAMACPP_BINARY=/opt/llama.cpp/build/bin/llama-server

RUN apt-get update && apt-get install -y --no-install-recommends git cmake build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# A imagem do vLLM só traz "python3"; os comandos do projeto usam "python"
RUN [ -x "$(command -v python)" ] || ln -s "$(command -v python3)" /usr/local/bin/python

# Repositório oficial do MEMO (prompts, carregadores, scripts de avaliação)
RUN git clone https://github.com/arunv3rma/MeMo /opt/MeMo \
    && git -C /opt/MeMo checkout ${MEMO_COMMIT} \
    && git -C /opt/MeMo rev-parse HEAD > /opt/MeMo/COMMIT_USADO.txt

# llama.cpp na CPU: só é usado pelo executivo de 32B, que não deixa VRAM para o MEMORY
RUN if [ "$WITH_LLAMACPP" = "1" ]; then \
      git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
      && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
      && cmake --build /opt/llama.cpp/build -j --target llama-server \
      && pip install --no-cache-dir -r /opt/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt; \
    fi

WORKDIR /workspace
COPY requirements-container.txt /tmp/requirements-container.txt
RUN pip install --no-cache-dir -r /tmp/requirements-container.txt

COPY . /workspace

# A imagem base inicia o servidor vLLM; aqui o ponto de entrada é um shell comum.
ENTRYPOINT []
CMD ["bash"]
