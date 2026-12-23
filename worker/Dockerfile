# Inference-mining worker (CPU reference) on top of bombyx-pouw-node.
# Build: scripts/build-images.sh worker
ARG BASE=bombyx-pouw-node:m13
FROM ${BASE}

RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/worker \
 && /opt/worker/bin/pip install --no-cache-dir --only-binary=:all: \
      filelock typing-extensions sympy==1.14.0 networkx jinja2 fsspec setuptools \
      transformers==5.26.0 numpy==2.4.6 pytest==8.3.4
RUN /opt/worker/bin/pip install --no-cache-dir --no-deps --timeout 300 --retries 10 \
      --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && /opt/worker/bin/pip install --no-cache-dir --only-binary=:all: \
      xgrammar==0.2.9 apache-tvm-ffi==0.1.16 pydantic==2.14.4 pydantic-core==2.50.5 \
      annotated-types==0.8.0 typing-inspection==0.4.5 \
 && /opt/worker/bin/pip check
ENV PATH=/opt/worker/bin:$PATH

WORKDIR /bombyx/chain/pouw-node
RUN --network=none if [ "$(uname -m)" = x86_64 ]; then export RUSTFLAGS="-C target-cpu=x86-64-v3"; fi \
 && cargo build --release --locked -p bombyx-native \
 && cp target/release/libbombyx_native.so "$(python3 -c 'import site; print(site.getsitepackages()[0])')/bombyx_native.abi3.so" \
 && python3 -c "import bombyx_native; print('bombyx_native', bombyx_native.minable(128, 2048, 2048))"

COPY . /bombyx/worker
ENV PYTHONPATH=/bombyx/worker
WORKDIR /bombyx/worker
RUN --network=none python3 -m bombyx_worker --help >/dev/null
