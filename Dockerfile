FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY vendor/rknn-toolkit2/requirements_cp312-2.3.2.txt /tmp/
COPY vendor/rknn-toolkit2/rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl /tmp/

RUN pip install --no-cache-dir -r /tmp/requirements_cp312-2.3.2.txt \
 && pip install --no-cache-dir /tmp/rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

WORKDIR /work
