#!/usr/bin/env python3
"""Developer-time helper for exporting pose models to ONNX and computing SHA-256 hashes.

This script is NOT required at runtime by KoreaBoxingAnalysis.exe. The Rust app loads
pre-exported ONNX files via `ort` (`load-dynamic`) and verifies downloads using real
SHA-256 digests pinned in `manifest/manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

HASH_CHUNK_SIZE = 64 * 1024

YOLO_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "yolo26n-pose": {
        "weights_default": "yolo26n-pose.pt",
        "dest_rel_path": "models/pose/yolo26n-pose.onnx",
        "output_format": "(1, N, 57) end-to-end",
        "license_note": (
            "Ultralytics AGPL-3.0 (Phase 1 personal evaluation only; "
            "weights are NOT committed to this Apache-2.0 repository)."
        ),
    },
    "yolo26s-pose": {
        "weights_default": "yolo26s-pose.pt",
        "dest_rel_path": "models/pose/yolo26s-pose.onnx",
        "output_format": "(1, N, 57) end-to-end",
        "license_note": (
            "Ultralytics AGPL-3.0 (Phase 1 personal evaluation only; "
            "weights are NOT committed to this Apache-2.0 repository)."
        ),
    },
    "yolo26m-pose": {
        "weights_default": "yolo26m-pose.pt",
        "dest_rel_path": "models/pose/yolo26m-pose.onnx",
        "output_format": "(1, N, 57) end-to-end",
        "license_note": (
            "Ultralytics AGPL-3.0 (Phase 1 personal evaluation only; "
            "weights are NOT committed to this Apache-2.0 repository)."
        ),
    },
    "yolo11n-pose": {
        "weights_default": "yolo11n-pose.pt",
        "dest_rel_path": "models/pose/yolo11n-pose.onnx",
        "output_format": "(1, 56, 8400) requiring NMS",
        "license_note": (
            "Ultralytics AGPL-3.0 (Phase 1 personal evaluation only; "
            "weights are NOT committed to this Apache-2.0 repository)."
        ),
    },
}


def compute_sha256(path: Path) -> tuple[str, int]:
    """Stream-compute lowercase SHA-256 hex digest and file size in bytes."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def build_manifest_snippet(
    model_id: str,
    onnx_path: Path,
    version: str,
    url: str,
    license_note: str,
    dest_rel_path: str,
) -> dict[str, Any]:
    digest, size_bytes = compute_sha256(onnx_path)
    return {
        "id": model_id,
        "kind": "pose_model",
        "version": version,
        "url": url,
        "sha256": digest,
        "size_bytes": size_bytes,
        "dest_rel_path": dest_rel_path,
        "license_note": license_note,
        "status": "pinned" if url else "placeholder",
        "notes": (
            "Exported via tools/export_onnx.py. "
            + ("Set 'url' to the pinned release URL before marking status='pinned'." if not url else "")
        ).strip(),
    }


def print_rtmpose_guidance() -> None:
    print(
        "RTMPose-M (Apache-2.0) export uses MMPose / MMDeploy rather than Ultralytics:\n"
        "  1. Install mmpose, mmengine, mmcv, and mmdeploy in an isolated Python venv.\n"
        "  2. Download the official OpenMMLab RTMPose-M SimCC checkpoint + config.\n"
        "  3. Export with mmdeploy/tools/deploy.py targeting onnxruntime_static (256x192).\n"
        "  4. Run this script with `--model rtmpose-m --hash-only /path/to/rtmpose-m.onnx`\n"
        "     to generate the exact SHA-256 and size_bytes snippet for manifest/manifest.json.",
        file=sys.stdout,
    )


def export_yolo_model(args: argparse.Namespace) -> int:
    spec = YOLO_MODEL_SPECS[args.model]
    output_dir = Path(args.output_dir)
    output_path = output_dir / f"{args.model}.onnx"
    weights = args.weights or spec["weights_default"]

    if output_path.exists() and not args.overwrite and not args.dry_run:
        print(
            f"Refusing to overwrite existing file: {output_path} (pass --overwrite to replace)",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        print(
            json.dumps(
                {
                    "action": "export_onnx",
                    "model": args.model,
                    "weights": weights,
                    "output_path": str(output_path),
                    "imgsz": args.imgsz,
                    "opset": args.opset,
                    "dynamic": args.dynamic,
                    "simplify": args.simplify,
                    "output_format": spec["output_format"],
                },
                indent=2,
            )
        )
        return 0

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError:
        print(
            "Missing optional dev dependency 'ultralytics'. Install in a dev venv:\n"
            "  pip install ultralytics onnx onnxslim",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
    )
    exported_path = Path(str(exported))
    if not exported_path.is_file():
        print(f"Expected exported ONNX file was not found: {exported_path}", file=sys.stderr)
        return 1

    if exported_path.resolve() != output_path.resolve():
        shutil.move(str(exported_path), str(output_path))

    snippet = build_manifest_snippet(
        model_id=args.model,
        onnx_path=output_path,
        version=args.version,
        url=args.url,
        license_note=spec["license_note"],
        dest_rel_path=spec["dest_rel_path"],
    )
    print(f"Exported: {output_path}")
    print(f"SHA-256 : {snippet['sha256']}")
    print(f"Bytes   : {snippet['size_bytes']}")
    if args.manifest:
        print("\nManifest snippet:")
        print(json.dumps(snippet, indent=2, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export pose estimation models to ONNX and compute manifest SHA-256 digests."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List supported model IDs and exit.",
    )
    parser.add_argument(
        "--model",
        choices=[*YOLO_MODEL_SPECS.keys(), "rtmpose-m"],
        help="Target pose model ID.",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional path to local PyTorch weights (.pt).",
    )
    parser.add_argument(
        "--output-dir",
        default="dist/onnx",
        help="Directory to write exported .onnx file (default: dist/onnx).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square input resolution (default: 640).")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch/image axes.")
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim/onnxslim graph simplification.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file.")
    parser.add_argument("--dry-run", action="store_true", help="Print export plan without running export.")
    parser.add_argument(
        "--hash-only",
        default=None,
        help="Compute real SHA-256 and print a manifest snippet for an already-exported ONNX file.",
    )
    parser.add_argument("--version", default="custom-export", help="Version label for --manifest output.")
    parser.add_argument("--url", default="", help="Optional pinned download URL for --manifest output.")
    parser.add_argument("--manifest", action="store_true", help="Print manifest JSON entry after export.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for model_id, spec in YOLO_MODEL_SPECS.items():
            print(f"{model_id:14s}  {spec['dest_rel_path']:32s}  {spec['output_format']}")
        print("rtmpose-m       models/pose/rtmpose-m.onnx        Apache-2.0 SimCC (MMDeploy)")
        return 0

    if not args.model:
        print("Error: --model is required (or pass --list).", file=sys.stderr)
        return 2

    if args.hash_only:
        target = Path(args.hash_only)
        if not target.is_file():
            print(f"Error: file not found: {target}", file=sys.stderr)
            return 1
        if args.model == "rtmpose-m":
            dest_rel = "models/pose/rtmpose-m.onnx"
            license_note = (
                "Apache-2.0 (OpenMMLab RTMPose-M; commercial-friendly Phase 2 replacement option)."
            )
        else:
            dest_rel = YOLO_MODEL_SPECS[args.model]["dest_rel_path"]
            license_note = YOLO_MODEL_SPECS[args.model]["license_note"]
        snippet = build_manifest_snippet(
            model_id=args.model,
            onnx_path=target,
            version=args.version,
            url=args.url,
            license_note=license_note,
            dest_rel_path=dest_rel,
        )
        print(json.dumps(snippet, indent=2, ensure_ascii=False))
        return 0

    if args.model == "rtmpose-m":
        print_rtmpose_guidance()
        return 0

    return export_yolo_model(args)


if __name__ == "__main__":
    raise SystemExit(main())
