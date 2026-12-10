"""Stage datasets from the archive tier onto fast (NVMe / node-local) storage, within a quota."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from .config import require_expanded

log = logging.getLogger(__name__)


class StorageError(RuntimeError):
    pass


def tree_size(path: Path) -> int:
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def check_space(dst_root: Path, need_bytes: int, quota_gb: float, min_free_gb: float) -> None:
    """Raise if staging ``need_bytes`` into ``dst_root`` would break the quota or free-space floor."""
    dst_root.mkdir(parents=True, exist_ok=True)
    used = tree_size(dst_root)
    if used + need_bytes > quota_gb * 1e9:
        raise StorageError(
            f"staging {need_bytes / 1e9:.1f} GB into {dst_root} would exceed the quota "
            f"({used / 1e9:.1f} GB already used of {quota_gb} GB)"
        )
    free = shutil.disk_usage(dst_root).free
    if free - need_bytes < min_free_gb * 1e9:
        raise StorageError(
            f"staging {need_bytes / 1e9:.1f} GB into {dst_root} would leave less than "
            f"{min_free_gb} GB free ({free / 1e9:.1f} GB free now); the disk is shared"
        )


def drop_columns(ms: Path, columns) -> list[str]:
    """Remove ``columns`` from a Measurement Set (a private staged copy, never the
    archive), freeing their storage; returns those removed."""
    from casacore.tables import table

    with table(str(ms), readonly=False, ack=False) as t:
        cols = [c for c in columns if c in t.colnames()]
        if cols:
            before = tree_size(ms)
            t.removecols(cols)
    if cols:
        log.info("removed %s from %s: %.1f GB freed", ", ".join(cols), ms, (before - tree_size(ms)) / 1e9)
    return cols


class Stager:
    """Copy datasets archive -> fast for the duration of a run group."""

    def __init__(self, storage_cfg: dict, dry_run: bool = False):
        self.cfg = storage_cfg
        self.dry_run = dry_run
        self.archive = Path(require_expanded(storage_cfg["archive"], "storage.archive"))
        self.enabled = bool(storage_cfg.get("stage", True))
        self.fast = (
            Path(require_expanded(storage_cfg["fast"], "storage.fast")) / "staged" if self.enabled else None
        )

    def archive_path(self, dataset_name: str) -> Path:
        return self.archive / "datasets" / f"{dataset_name}.ms"

    def stage(self, dataset_name: str) -> Path:
        src = self.archive_path(dataset_name)
        if not self.enabled:
            return src
        dst = self.fast / f"{dataset_name}.ms"
        if self.dry_run:
            return dst
        if not src.exists():
            raise StorageError(f"dataset {src} not found; run `sksgpu sim` first")
        if dst.exists():
            return dst
        need = tree_size(src)
        check_space(
            self.fast,
            need,
            float(self.cfg.get("fast_quota_gb", 100)),
            float(self.cfg.get("fast_min_free_gb", 20)),
        )
        log.info("staging %s (%.2f GB) -> %s", src.name, need / 1e9, dst)
        tmp = dst.with_suffix(".ms.partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src, tmp)
        tmp.rename(dst)
        return dst

    def unstage(self, dataset_name: str) -> None:
        if not self.enabled or self.dry_run:
            return
        dst = self.fast / f"{dataset_name}.ms"
        if dst.exists():
            shutil.rmtree(dst)
            log.info("unstaged %s", dst)
