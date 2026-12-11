"""Stage datasets from the archive tier onto fast (NVMe / node-local) storage, within a quota."""

from __future__ import annotations

import logging
import os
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
        # Where a run goes when its dataset and working files won't fit on local disk:
        # a private copy on the shared scratch, in a directory unique to this attempt.
        from .config import unexpanded_vars

        spill = storage_cfg.get("spill")
        usable = spill and self.enabled and not unexpanded_vars(spill)  # unset: no spill
        self.spill = Path(spill) if usable else None
        self.where: dict[str, tuple[str, Path]] = {}  # dataset -> ("local" | "scratch", staged path)

    def archive_path(self, dataset_name: str) -> Path:
        return self.archive / "datasets" / f"{dataset_name}.ms"

    def stage(self, dataset_name: str, factor: float = 1.0) -> Path:
        """A private copy of a dataset for a run that needs ``factor`` x its size (the
        dataset plus its working files, e.g. WSClean's reordered copy and model): on the
        node's local disk if that fits, else on the spill directory (shared scratch)."""
        src = self.archive_path(dataset_name)
        if not self.enabled:
            return src
        dst = self.fast / f"{dataset_name}.ms"
        if self.dry_run:
            return dst
        if not src.exists():
            raise StorageError(f"dataset {src} not found; run `sksgpu sim` first")
        if dst.exists():
            self.where[dataset_name] = ("local", dst)
            return dst
        need = tree_size(src)
        floor = float(self.cfg.get("fast_min_free_gb", 20))
        try:
            check_space(self.fast, int(need * factor), float(self.cfg.get("fast_quota_gb", 100)), floor)
            where = "local"
        except StorageError as exc:
            if not self.spill:
                raise
            unique = os.environ.get("SLURM_JOB_ID") or f"{os.getpid()}"
            root = self.spill / f"{unique}-{dataset_name}"
            check_space(root, int(need * factor), float("inf"), floor)
            log.warning("%s; staging on the spill directory %s instead", exc, root)
            dst, where = root / f"{dataset_name}.ms", "scratch"
        log.info("staging %s (%.2f GB) -> %s", src.name, need / 1e9, dst)
        tmp = dst.with_suffix(".ms.partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(src, tmp)
        tmp.rename(dst)
        self.where[dataset_name] = (where, dst)
        return dst

    def unstage(self, dataset_name: str) -> None:
        if not self.enabled or self.dry_run:
            return
        where, dst = self.where.pop(dataset_name, ("local", self.fast / f"{dataset_name}.ms"))
        target = dst.parent if where == "scratch" else dst  # the whole private spill directory
        if target.exists():
            shutil.rmtree(target)
            log.info("unstaged %s", target)
