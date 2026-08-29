#!/usr/bin/env bash
# Fetch model weights with pinned URLs + SHA256. Weights are NEVER committed
# to git (see .gitignore). Every download is verified; a mismatch deletes the
# file and fails the script (fail closed).
#
# Models (all Apache-2.0; see MODEL_CARDS.md for provenance + caveats):
#   yolox_s.onnx        — YOLOX-s official ONNX export (Megvii release 0.1.1rc0),
#                         vessel-detector backbone; fine-tune on SeaShips +
#                         local Lagos/Onne/Tin Can annotation before production.
#   (gate code-region model is a fine-tune of YOLOX-s on open container-number
#    data — train per MODEL_CARDS.md §2 and place at weights/gate-code-yolox-s.onnx)
#
# RapidOCR's PP-OCRv4 EN models are downloaded by the rapidocr-onnxruntime
# package itself on first use (Apache-2.0); they are not fetched here.
set -euo pipefail

WEIGHTS_DIR="${1:-weights}"
mkdir -p "${WEIGHTS_DIR}"

fetch() {
    local url="$1" sha256="$2" dest="$3"
    echo ">> fetching ${dest}"
    for attempt in 1 2 3 4 5; do
        # Resume-capable: partial downloads continue rather than restart.
        if curl -fSL -C - --retry 3 --connect-timeout 30 -o "${dest}.part" "${url}"; then
            break
        fi
        echo "   attempt ${attempt} failed; retrying" >&2
        sleep 3
    done
    local actual
    actual="$(sha256sum "${dest}.part" | awk '{print $1}')"
    if [[ "${actual}" != "${sha256}" ]]; then
        echo "SHA256 MISMATCH for ${dest}: expected ${sha256}, got ${actual}" >&2
        rm -f "${dest}.part"
        exit 1
    fi
    mv "${dest}.part" "${dest}"
    # Sidecar consumed by cvservice.detectors.onnx_backend.verify_weights.
    echo "${sha256}  ${dest}" > "${dest}.sha256"
    echo "   ok ${dest} (${sha256:0:12}...)"
}

# YOLOX-s official ONNX export, Megvii-BaseDetection/YOLOX release 0.1.1rc0
# (Apache-2.0). SHA256 pinned below; update ONLY with a reviewed change.
fetch \
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx" \
    "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063" \
    "${WEIGHTS_DIR}/yolox_s.onnx"

echo "All weights fetched and verified into ${WEIGHTS_DIR}/"
echo "NOTE: production vessel weights are a SeaShips+local fine-tune of this base"
echo "      model; the gate code-region model must be trained (MODEL_CARDS.md §2)."
