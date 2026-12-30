# Ember for CPUs (BUILD_LOG Steps 46 and 117).
#
#   scripts/build_wheel.sh                                 # makes dist/ember_llm-….whl
#   docker build -f docker/Dockerfile -t ember:cpu .
#   docker run --rm -p 8000:8000 -v ember-cache:/home/ember/.cache ember:cpu serve HuggingFaceTB/SmolLM2-135M-Instruct
#
# Then open http://localhost:8000, or use an OpenAI client with base_url="http://localhost:8000/v1".
# Any x86-64 CPU with AVX2 (Intel 2013+, AMD 2015+). No compiler inside: the wheel brings the kernels.
FROM docker.io/library/python:3.12-slim-bookworm
# PyTorch first: this layer is large and changes rarely. The CPU build is a tenth of the CUDA build.
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY dist/*.whl /tmp/
# (without the C compiler: it is for GPU kernels only)
RUN pip install --no-cache-dir /tmp/*.whl && pip uninstall -y -q ziglang && rm /tmp/*.whl
# The cache holds downloaded models: a volume there keeps them.
RUN useradd --create-home ember && install -d -o ember -g ember /home/ember/.cache
USER ember
WORKDIR /home/ember
# EMBER_HOST: listen beyond the container, whatever flags `serve` gets (Step 69)
ENV PYTHONUNBUFFERED=1 EMBER_HOST=0.0.0.0
EXPOSE 8000
LABEL org.opencontainers.image.source=https://github.com/ManyamSanjayKumarReddy/ember org.opencontainers.image.licenses=Apache-2.0
ENTRYPOINT ["ember"]
CMD ["--help"]
