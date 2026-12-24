"""Import the authorized Colab archive without modifying any original payload.

Existing targets are accepted only if byte-identical, making reruns safe. All ZIP
paths and file types are checked before writing; archive.read verifies each CRC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = Path(r"D:\ETUDES\EMSI\3 EME ANNEE IIR\vision ordinateur\SafeVision_Final.zip")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_member(name: str) -> PurePosixPath:
    if "\\" in name or "\x00" in name:
        raise ValueError(f"Unsafe ZIP path: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in {"..", "."} or ":" in p for p in path.parts):
        raise ValueError(f"Unsafe ZIP path: {name!r}")
    if path.parts[0] not in {"models", "results"}:
        raise ValueError(f"Unexpected archive root: {name!r}")
    return path


def checked_write(target: Path, payload: bytes) -> None:
    target.resolve().relative_to(ROOT.resolve())
    if target.exists():
        if not target.is_file() or target.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different contents: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as destination:
        destination.write(payload)


def import_archive(archive: Path) -> dict:
    prior = ROOT / "models/best.pt"
    backup = ROOT / "models/backups/best-before-final-import.pt"
    prior_hash = sha256(prior)
    checked_write(backup, prior.read_bytes())
    if sha256(backup) != prior_hash:
        raise RuntimeError("Original model backup verification failed")
    files = []
    with ZipFile(archive) as zipped:
        entries = zipped.infolist()
        seen = set()
        targets = []
        # Validate the complete namespace before extracting a single archive file.
        for info in entries:
            member = safe_member(info.filename)
            identity = str(member).casefold()
            if identity in seen:
                raise ValueError(f"Duplicate ZIP path: {info.filename}")
            seen.add(identity)
            kind = stat.S_IFMT(info.external_attr >> 16)
            if kind not in {0, stat.S_IFREG, stat.S_IFDIR}:
                raise ValueError(f"Unsupported ZIP file type: {info.filename}")
            if info.is_dir():
                continue
            if member.parts[0] == "models":
                if len(member.parts) != 2 or member.name not in {"best_v1.pt", "best_v2.pt", "best_v3.pt"}:
                    raise ValueError(f"Unexpected checkpoint: {info.filename}")
                target = ROOT.joinpath(*member.parts)
            else:
                target = ROOT / "models/experiments/final" / Path(*member.parts)
            target.resolve().relative_to(ROOT.resolve())
            targets.append((info, target))
        expected = {"models/best_v1.pt", "models/best_v2.pt", "models/best_v3.pt"}
        if not expected.issubset({i.filename for i, _ in targets}):
            raise ValueError("One or more requested checkpoints are absent")
        bad = zipped.testzip()
        if bad is not None:
            raise ValueError(f"ZIP CRC failed: {bad}")
        for info, target in targets:
            payload = zipped.read(info)  # ZipFile verifies uncompressed CRC32.
            checked_write(target, payload)
            digest = hashlib.sha256(payload).hexdigest()
            if sha256(target) != digest:
                raise RuntimeError(f"Imported file checksum mismatch: {target}")
            files.append({"archive_path": info.filename, "path": target.relative_to(ROOT).as_posix(),
                          "size_bytes": len(payload), "crc32": f"{info.CRC:08x}", "sha256": digest})
    if sha256(prior) != prior_hash:
        raise RuntimeError("Original best.pt changed during import")
    manifest = {"imported_at_utc": datetime.now(timezone.utc).isoformat(),
                "archive": {"path": str(archive), "size_bytes": archive.stat().st_size,
                            "sha256": sha256(archive), "crc_validation": "all entries passed"},
                "source_preservation": "Every extracted archive payload is byte-identical; derived artifacts are stored separately.",
                "original_model": {"path": "models/best.pt", "backup": backup.relative_to(ROOT).as_posix(),
                                   "sha256": prior_hash, "size_bytes": prior.stat().st_size, "unchanged": True},
                "files": files}
    manifest_path = ROOT / "docs/final_import_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    result = import_archive(parser.parse_args().archive)
    print(json.dumps({"imported_files": len(result["files"]), "archive_sha256": result["archive"]["sha256"],
                      "original_model_unchanged": result["original_model"]["unchanged"]}, indent=2))
