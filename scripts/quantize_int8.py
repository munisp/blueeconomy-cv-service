#!/usr/bin/env python3
"""INT8 dynamic quantization for x86 CPU inference (ONNX Runtime).

Dynamic quantization (weights quantized, activations at runtime) needs no
calibration data and typically costs ~2pp mAP while giving ~4x smaller
models and meaningfully faster CPU inference (CV_STACK_BRIEF §6).

WARNING (ARM): on ARM builds of ONNX Runtime, MatMulInteger has no
S8S8 kernel — quantize MatMul weights only (``--arm-matmul-weights-only``)
or you will get *slower* inference. Prefer NCNN (BSD-3) on ARM/Pi targets.
"""

from __future__ import annotations

import argparse
import os
import sys


def quantize(src: str, dst: str, arm_matmul_weights_only: bool = False) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    op_types = ["Conv"]
    if arm_matmul_weights_only:
        # ARM caveat: include MatMul with weights-only quantization, which is
        # safe; do NOT add Gemm/MatMulInteger activation quantization.
        kwargs = {"weight_type": QuantType.QInt8, "op_types_to_quantize": ["Conv"]}
        kwargs["extra_options"] = {"MatMulConstBOnly": True}
        op_types = ["Conv", "MatMul"]
        kwargs["op_types_to_quantize"] = op_types
    else:
        kwargs = {"weight_type": QuantType.QInt8}
    quantize_dynamic(src, dst, **kwargs)
    src_mb = os.path.getsize(src) / 1e6
    dst_mb = os.path.getsize(dst) / 1e6
    print(f"quantized {src} ({src_mb:.1f} MB) -> {dst} ({dst_mb:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="input FP32 .onnx")
    parser.add_argument("dst", help="output INT8 .onnx")
    parser.add_argument(
        "--arm-matmul-weights-only",
        action="store_true",
        help="ARM-safe mode: MatMul weights only (see module docstring)",
    )
    args = parser.parse_args()
    if not os.path.isfile(args.src):
        print(f"missing input model: {args.src}", file=sys.stderr)
        return 2
    quantize(args.src, args.dst, args.arm_matmul_weights_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
