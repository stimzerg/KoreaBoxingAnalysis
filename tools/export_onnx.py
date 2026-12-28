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


APACHE_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "rtmpose-m": {
        "dest_rel_path": "models/pose/rtmpose-m.onnx",
        "output_format": "Apache-2.0 SimCC [1,17,384],[1,17,512] (MMDeploy)",
        "license_note": (
            "Apache-2.0 (OpenMMLab RTMPose-M; commercial-friendly Phase 2 replacement option)."
        ),
    },
    "rtmdet-m-person": {
        "dest_rel_path": "models/pose/rtmdet-m-person.onnx",
        "output_format": "Apache-2.0 RTMDet-M person detector (640x640, MMDeploy)",
        "license_note": (
            "Apache-2.0 (OpenMMLab RTMDet-M person detector paired with RTMPose-M for commercial-friendly top-down pose estimation)."
        ),
    },
    "yolox-s-person": {
        "dest_rel_path": "models/pose/yolox-s-person.onnx",
        "output_format": "Apache-2.0 YOLOX-S person detector (640x640, raw 0..255)",
        "license_note": (
            "Apache-2.0 (Megvii YOLOX-S person detector alternative paired with RTMPose-M for commercial-friendly top-down pose estimation)."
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


def print_rtmpose_guidance(model_id: str = "rtmpose-m") -> None:
    print(
        f"{model_id} (Apache-2.0) two-stage top-down pose pipeline uses MMPose / MMDeploy:\n"
        "  1. Install mmpose, mmdet, mmengine, mmcv, and mmdeploy in an isolated Python venv.\n"
        "  2. Export RTMPose-M SimCC pose model (192x256 -> outputs simcc_x [1,17,384], simcc_y [1,17,512])\n"
        "     and place at: data/models/pose/rtmpose-m.onnx\n"
        "  3. Export a companion Apache-2.0 person detector and place alongside it:\n"
        "     - Preferred: RTMDet-M person detector (640x640, ImageNet norm) -> data/models/pose/rtmdet-m-person.onnx\n"
        "     - Alternative: YOLOX-S person detector (640x640, raw 0..255)  -> data/models/pose/yolox-s-person.onnx\n"
        "     (Also auto-detected: rtmdet-nano-person.onnx [320], yolox-m-person.onnx [640], yolox-tiny-person.onnx [416])\n"
        "  4. Generate real SHA-256 and size_bytes snippets for manifest/manifest.json:\n"
        "     python3 tools/export_onnx.py --model rtmpose-m --hash-only /path/to/rtmpose-m.onnx\n"
        "     python3 tools/export_onnx.py --model rtmdet-m-person --hash-only /path/to/rtmdet-m-person.onnx\n"
        "     python3 tools/export_onnx.py --model yolox-s-person --hash-only /path/to/yolox-s-person.onnx\n"
        "  5. Select 'rtmpose-m' in Upload & Calibrate or set it as default in AI/Runtime Settings.",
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
        choices=[*YOLO_MODEL_SPECS.keys(), *APACHE_MODEL_SPECS.keys()],
        help="Target pose or person detector model ID.",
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
            print(f"{model_id:16s}  {spec['dest_rel_path']:34s}  {spec['output_format']}")
        for model_id, spec in APACHE_MODEL_SPECS.items():
            print(f"{model_id:16s}  {spec['dest_rel_path']:34s}  {spec['output_format']}")
        return 0

    if not args.model:
        print("Error: --model is required (or pass --list).", file=sys.stderr)
        return 2

    if args.hash_only:
        target = Path(args.hash_only)
        if not target.is_file():
            print(f"Error: file not found: {target}", file=sys.stderr)
            return 1
        spec = APACHE_MODEL_SPECS.get(args.model) or YOLO_MODEL_SPECS[args.model]
        snippet = build_manifest_snippet(
            model_id=args.model,
            onnx_path=target,
            version=args.version,
            url=args.url,
            license_note=spec["license_note"],
            dest_rel_path=spec["dest_rel_path"],
        )
        print(json.dumps(snippet, indent=2, ensure_ascii=False))
        return 0

    if args.model in APACHE_MODEL_SPECS:
        print_rtmpose_guidance(args.model)
        return 0

    return export_yolo_model(args)


if __name__ == "__main__":
    raise SystemExit(main())
