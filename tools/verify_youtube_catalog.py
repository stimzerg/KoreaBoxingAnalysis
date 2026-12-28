#!/usr/bin/env python3
"""Offline validator for `catalog/role_models.seed.json` using public YouTube oEmbed.

This script never fabricates video IDs. Supply real candidate IDs either directly in
the catalog JSON or via `--candidates candidates.json` (mapping catalog `id` -> video ID).
By default it runs read-only; pass `--write` to atomically update the catalog file.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_OEMBED_ENDPOINT = "https://www.youtube.com/oembed"
DEFAULT_CATALOG_PATH = Path("catalog/role_models.seed.json")
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass
class CheckResult:
    entry_id: str
    video_id: str
    status: str  # "ok" | "missing_id" | "invalid_id" | "blocked_or_unavailable" | "error"
    embed_allowed: bool
    title: str | None
    detail: str


def validate_http_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"oEmbed endpoint must be an http(s) URL, got: {raw_url!r}")
    return raw_url


def is_valid_youtube_id(video_id: str) -> bool:
    return bool(VIDEO_ID_RE.fullmatch(video_id))


def check_oembed(
    oembed_endpoint: str,
    video_id: str,
    timeout_sec: float,
) -> tuple[bool, str | None, str]:
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    query = urllib.parse.urlencode({"url": watch_url, "format": "json"})
    full_url = f"{oembed_endpoint}?{query}"

    req = urllib.request.Request(
        full_url,
        headers={"User-Agent": "KoreaBoxingAnalysis-CatalogVerifier/0.1"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                return False, None, f"HTTP {status}"
            raw = resp.read(1_048_576 + 1)
            if len(raw) > 1_048_576:
                return False, None, "oEmbed response exceeded 1 MiB limit"
            body = raw.decode("utf-8", errors="replace")
            data = json.loads(body)
            if not isinstance(data, dict):
                return False, None, "oEmbed response JSON is not an object"
            title = data.get("title") if isinstance(data.get("title"), str) else None
            return True, title, "oEmbed ok"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False, None, f"HTTP {exc.code} (embedding disabled or restricted)"
        if exc.code == 404:
            return False, None, "HTTP 404 (video not found or private)"
        return False, None, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_candidates(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Candidates JSON must be an object mapping entry id -> youtube_video_id")
    out: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError(f"Candidate entry {key!r} must map string id -> string video_id")
        out[key.strip()] = val.strip()
    return out


def verify_catalog(
    entries: list[dict[str, Any]],
    candidates: dict[str, str],
    oembed_endpoint: str,
    timeout_sec: float,
    refresh_title: bool,
) -> tuple[list[dict[str, Any]], list[CheckResult]]:
    updated: list[dict[str, Any]] = []
    results: list[CheckResult] = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for entry in entries:
        item = dict(entry)
        entry_id = str(item.get("id", "")).strip()
        candidate_id = candidates.get(entry_id)
        video_id = (candidate_id if candidate_id is not None else str(item.get("youtube_video_id") or "")).strip()

        if not video_id:
            item["youtube_video_id"] = ""
            item["embed_allowed"] = False
            results.append(
                CheckResult(
                    entry_id=entry_id,
                    video_id="",
                    status="missing_id",
                    embed_allowed=False,
                    title=None,
                    detail="No youtube_video_id provided (kept empty; never fabricated)",
                )
            )
            updated.append(item)
            continue

        if not is_valid_youtube_id(video_id):
            item["embed_allowed"] = False
            results.append(
                CheckResult(
                    entry_id=entry_id,
                    video_id=video_id,
                    status="invalid_id",
                    embed_allowed=False,
                    title=None,
                    detail="Invalid YouTube video ID format (expected 11 chars [A-Za-z0-9_-])",
                )
            )
            updated.append(item)
            continue

        ok, title, detail = check_oembed(oembed_endpoint, video_id, timeout_sec)
        if ok:
            item["youtube_video_id"] = video_id
            item["embed_allowed"] = True
            item["last_verified_at"] = now_iso
            if title and (refresh_title or not str(item.get("title", "")).strip() or "[시드]" in str(item.get("title", ""))):
                item["title"] = title
            results.append(
                CheckResult(
                    entry_id=entry_id,
                    video_id=video_id,
                    status="ok",
                    embed_allowed=True,
                    title=title,
                    detail=detail,
                )
            )
        else:
            if candidate_id is None:
                # Existing entry failed verification; keep ID for manual inspection but disable embed.
                item["embed_allowed"] = False
            else:
                # Do not bake an unverified/blocked candidate ID into the seed file.
                item["embed_allowed"] = False
            results.append(
                CheckResult(
                    entry_id=entry_id,
                    video_id=video_id,
                    status="blocked_or_unavailable",
                    embed_allowed=False,
                    title=None,
                    detail=detail,
                )
            )
        updated.append(item)

    return updated, results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify role_models.seed.json YouTube IDs via public YouTube oEmbed."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG_PATH,
        help="Path to role_models.seed.json (default: catalog/role_models.seed.json).",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=None,
        help="Optional JSON file mapping catalog entry id -> candidate 11-char YouTube video ID.",
    )
    parser.add_argument(
        "--oembed-base-url",
        default=DEFAULT_OEMBED_ENDPOINT,
        help=f"oEmbed endpoint URL (default: {DEFAULT_OEMBED_ENDPOINT}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="HTTP timeout per check in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--refresh-title",
        action="store_true",
        help="Overwrite existing title with oEmbed title when verification succeeds.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Atomically write verified updates back to --catalog (default is dry-run).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any entry is missing, invalid, or fails oEmbed verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        endpoint = validate_http_url(args.oembed_base_url)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not args.catalog.is_file():
        print(f"Error: catalog file not found: {args.catalog}", file=sys.stderr)
        return 1

    try:
        entries = json.loads(args.catalog.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise ValueError("Catalog JSON must be a top-level array of role model objects")
        candidates = load_candidates(args.candidates)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error loading inputs: {exc}", file=sys.stderr)
        return 1

    updated, results = verify_catalog(
        entries=entries,
        candidates=candidates,
        oembed_endpoint=endpoint,
        timeout_sec=max(1.0, args.timeout),
        refresh_title=args.refresh_title,
    )

    ok_count = 0
    for res in results:
        if res.status == "ok":
            ok_count += 1
        title_suffix = f" title={res.title!r}" if res.title else ""
        print(f"[{res.status:22s}] {res.entry_id:18s} id={res.video_id or '-':12s} {res.detail}{title_suffix}")

    print(f"\nVerified {ok_count}/{len(results)} entries.")

    if args.write:
        atomic_write_json(args.catalog, updated)
        print(f"Updated catalog written atomically to: {args.catalog}")
    else:
        print("Dry-run only (pass --write to persist verified updates).")

    if args.strict and ok_count != len(results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
