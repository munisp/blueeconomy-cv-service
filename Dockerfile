FROM python:3.12-slim AS base
WORKDIR /app

# opencv-python-headless needs libgl/libglib at runtime even though it's
# headless (cv2's shared libs still link against them).
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CV_MODEL_PATH "never bundled" per the repo's own config.py doc comment -
# read as: never committed to the source repo (a large binary has no
# business in git history), not "never present in the built image". The
# official pretrained YOLOX-s COCO ONNX export (Megvii-BaseDetection/YOLOX
# release 0.1.1rc0) is a real, publicly published model - class 8 (boat)
# matches BOAT_CLASS_ID in detector.py, and the raw [batch,proposals,85]
# output (no baked-in NMS/decode) matches _postprocess()'s expected shape
# exactly.
RUN curl -sL -o /app/model/yolox_s.onnx --create-dirs \
      https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx \
    && chmod 755 /app/model && chmod 644 /app/model/yolox_s.onnx

COPY pyproject.toml ./
COPY src ./src
# setuptools<81: python:3.12-slim doesn't ship it, and pip's build isolation
# doesn't leave it in the final site-packages - but
# opentelemetry-instrumentation's dependency-conflict checker still imports
# pkg_resources at runtime. Confirmed live even with a bare "setuptools"
# installed (84.0.0 by default) - setuptools itself dropped pkg_resources;
# upstream's own deprecation warning says to pin <81
# (https://setuptools.pypa.io/en/latest/pkg_resources.html).
RUN pip install --no-cache-dir . "setuptools<81"

RUN useradd --system --uid 1001 cvservice
USER cvservice

EXPOSE 8080
ENTRYPOINT ["cvservice"]
