# Reproducible CUDA Inference Container for Vesuvius Challenge 3D Ink Detection Prize
# Strictly zero-mesh, zero-umbilicus, <= 2.5 mm single-crop (256^3) OME-Zarr 3D ink inference.
# Supports Ampere / Hopper (H100/H200) and Blackwell (RTX 50xx / B200) GPUs via CUDA 12.8.
FROM docker.io/pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python package and locked runtime dependencies
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY agent_tools /app/agent_tools
COPY compliance /app/compliance
COPY scripts /app/scripts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[ml]"

# Default entrypoint invokes compliant zero-mesh 3D OME-Zarr inference CLI
ENTRYPOINT ["ink3d-predict"]
CMD ["--help"]
