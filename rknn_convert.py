#!/usr/bin/env python3
"""ONNX -> RKNN converter (внутри docker-образа с rknn-toolkit2)."""

import argparse
import sys

from rknn.api import RKNN


def parse_vec(value):
    return [float(x) for x in value.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--platform", default="rk3588")
    parser.add_argument("--dtype", choices=["i8", "fp"], default="i8")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--mean", default="0,0,0")
    parser.add_argument("--std", default="255,255,255")
    args = parser.parse_args()

    rknn = RKNN(verbose=False)
    ret = rknn.config(
        mean_values=[parse_vec(args.mean)],
        std_values=[parse_vec(args.std)],
        target_platform=args.platform,
    )
    if ret != 0:
        sys.exit(f"config failed: {ret}")

    ret = rknn.load_onnx(model=args.onnx)
    if ret != 0:
        sys.exit(f"load_onnx failed: {ret}")

    if args.dtype == "i8":
        if not args.dataset:
            sys.exit("i8 requires calibration dataset")
        ret = rknn.build(do_quantization=True, dataset=args.dataset)
    else:
        ret = rknn.build(do_quantization=False)
    if ret != 0:
        sys.exit(f"build failed: {ret}")

    ret = rknn.export_rknn(args.output)
    if ret != 0:
        sys.exit(f"export_rknn failed: {ret}")

    rknn.release()


if __name__ == "__main__":
    main()
