"""T-RECS: download the published catalogues and read them into a :class:`SkyModel`.

T-RECS (the Tiered Radio Extragalactic Continuum Simulation; Bonaldi et al.
2019, MNRAS 482, 2; https://github.com/abonaldi/TRECS) models the radio
source population (star-forming galaxies and AGN) down to sub-uJy fluxes. It
serves two roles here (see config/skymodel.yaml):

* ``source: trecs`` (the default): the whole simulated sky;
* ``faint.enabled``: the faint population under a bright catalogue, below
  that catalogue's completeness limit (:func:`sksgpu.skymodel.add_faint`).

Two catalogue formats are read:

* FITS written by the T-RECS code (``trecs -c -w``): flux columns
  ``I<freq in MHz>`` in mJy, positions ``x_coord``/``y_coord`` (offsets from
  the field centre, deg) or ``latitude``/``longitude`` (deg), shapes
  ``bmaj``/``bmin`` (arcsec) and ``PA`` (deg), or ``size`` (arcsec);
* the CDS (VizieR) release: fixed-width ASCII described by its ``ReadMe``,
  read with astropy's ``ascii.cds`` reader. Column names may differ from the
  FITS ones; ``trecs.columns`` in config/skymodel.yaml maps them.

``sksgpu trecs fetch`` downloads the CDS release (run it on a node with
internet access). It tries the CDS and its VizieR mirrors in order
(``trecs.mirrors``; ``--url``/``SKSGPU_TRECS_URL`` put others first), falling
back file by file, and also takes a local directory holding a copy.

The published catalogues cover a few to tens of square degrees, less than a
wide SKA-Low field, so :func:`place` tiles the patch over the field; or run the
T-RECS code for the area you need.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import logging
import math
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# The CDS catalogue of Bonaldi et al. (2019), and VizieR mirrors serving the same
# tree (https://vizier.cds.unistra.fr/mirrors.gml). Override with trecs.mirrors.
CDS_URL = "https://cdsarc.cds.unistra.fr/ftp/VII/282/"
MIRRORS = [
    CDS_URL,
    "https://cdsarc.cds.unistra.fr/VizieR/ftp/cats/VII/282/",
    "https://vizier.cfa.harvard.edu/VizieR/ftp/cats/VII/282/",
]
TRECS_CODE = "https://github.com/abonaldi/TRECS"
USER_AGENT = "sksgpu-trecs-fetch/1"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
@dataclass
class CdsFile:
    """One entry of a CDS ReadMe's file summary."""

    name: str
    lrecl: int | None
    records: int | None
    explanation: str

    @property
    def expected_bytes(self) -> int | None:
        """Size of a fixed-width ASCII file: (record length + newline) x records."""
        if self.lrecl and self.records:
            return (self.lrecl + 1) * self.records
        return None


def parse_file_summary(readme: str) -> list[CdsFile]:
    """The data files listed in a CDS ReadMe's "File Summary" (not the ReadMe itself)."""
    lines = readme.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower().startswith("file summary"))
    except StopIteration:
        return []
    files, dashes = [], 0
    for line in lines[start + 1 :]:
        if line.startswith("----"):
            dashes += 1
            if dashes == 3:  # header rule, column-title rule, closing rule
                break
            continue
        if dashes < 2 or not line.strip():
            continue
        parts = line.split(None, 3)
        if not parts or parts[0].lower() == "filename":
            continue
        name = parts[0]
        if name.lower() == "readme" or name.endswith("/"):
            continue

        def as_int(s):
            try:
                return int(s)
            except (TypeError, ValueError):
                return None

        lrecl = as_int(parts[1]) if len(parts) > 1 else None
        records = as_int(parts[2]) if len(parts) > 2 else None
        files.append(CdsFile(name, lrecl, records, parts[3].strip() if len(parts) > 3 else ""))
    return files


def readme_columns(readme: str, filename: str) -> list[str]:
    """Column labels from the ReadMe's byte-by-byte description of ``filename``."""
    lines = readme.splitlines()
    cols, inside = [], False
    for line in lines:
        if line.lower().startswith("byte-by-byte description of file"):
            inside = filename.split(".gz")[0] in line
            cols_rule = 0
            continue
        if not inside:
            continue
        if line.startswith("----"):
            cols_rule += 1
            if cols_rule == 3:
                inside = False
            continue
        m = re.match(r"\s*\d+(?:-\s*\d+)?\s+\S+\s+\S+\s+(\S+)", line)
        if cols_rule == 2 and m:
            cols.append(m.group(1))
    return cols


def normalise_base(base: str) -> str:
    """A mirror's base URL with a trailing slash; a local directory becomes a file:// URL."""
    if "://" not in base:
        base = Path(base).expanduser().resolve().as_uri()
    return base if base.endswith("/") else base + "/"


def _request(url: str, start: int = 0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if start:
        req.add_header("Range", f"bytes={start}-")
    return urllib.request.urlopen(req, timeout=60)  # noqa: S310 (https/http URLs from config)


def download(url: str, dest: Path, retries: int = 5, chunk: int = 1 << 20) -> Path:
    """Download ``url`` to ``dest``, resuming a partial file, with retries."""
    part = dest.with_name(dest.name + ".partial")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            with _request(url, have) as resp:
                resumed = have and getattr(resp, "status", 200) == 206
                with open(part, "ab" if resumed else "wb") as f:
                    while block := resp.read(chunk):
                        f.write(block)
            part.replace(dest)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have:  # already complete
                part.replace(dest)
                return dest
            if exc.code in (403, 404, 410):
                raise
            err = exc
        except FileNotFoundError:  # a file:// mirror without this file: not worth retrying
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            err = exc
        log.warning("download of %s failed (attempt %d/%d): %s", url, attempt, retries, err)
        if attempt < retries:
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"could not download {url}: {err}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def choose_files(files: list[CdsFile], wanted: list[str] | None) -> list[CdsFile]:
    """Files named in ``wanted`` (glob patterns), else the AGN and SFG catalogues, else all."""
    import fnmatch

    if wanted:
        out = [f for f in files if any(fnmatch.fnmatch(f.name, w) for w in wanted)]
        missing = [w for w in wanted if not any(fnmatch.fnmatch(f.name, w) for f in files)]
        if missing:
            raise ValueError(f"not in the catalogue's file list: {', '.join(missing)}")
        return out
    pops = [f for f in files if re.search(r"\b(agn|sfg|star.?forming)", f"{f.name} {f.explanation}", re.I)]
    return pops or files


def first_readme(mirrors: list[str], dest: Path, retries: int = 2) -> tuple[str, Path]:
    """The ReadMe from the first mirror that serves it (a few quick tries each)."""
    errors = []
    for base in mirrors:
        try:
            path = download(base + "ReadMe", dest / "ReadMe", retries=retries)
            if parse_file_summary(path.read_text(errors="replace")):
                return base, path
            errors.append(f"{base}: ReadMe lists no data files")
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            errors.append(f"{base}: {exc}")
            log.warning("mirror %s unavailable: %s", base, exc)
    raise RuntimeError(
        "no mirror served the T-RECS ReadMe:\n  "
        + "\n  ".join(errors)
        + "\nTry another mirror (--url, or trecs.mirrors), a local copy (--url /path/to/dir), "
        f"or run the T-RECS code: {TRECS_CODE}"
    )


def fetch(
    dest: Path,
    mirrors: str | list[str] | None = None,
    wanted: list[str] | None = None,
    list_only: bool = False,
) -> dict:
    """Download the T-RECS catalogue (ReadMe + chosen files) into ``dest``.

    ``mirrors`` are base URLs (or local directories) tried in order: the
    ReadMe comes from the first that serves it, and each data file from that
    mirror or, failing it, the others. Each file is resumed if partly there,
    checked against the size its ReadMe implies (fixed-width ASCII), and
    unpacked if it came gzipped. ``SOURCE.json`` records where each file came
    from, its size, sha256 and the date.
    """
    if isinstance(mirrors, str):
        mirrors = [mirrors]
    mirrors = list(dict.fromkeys(normalise_base(m) for m in (mirrors or MIRRORS)))
    dest.mkdir(parents=True, exist_ok=True)
    base_url, readme_path = first_readme(mirrors, dest)
    readme = readme_path.read_text(errors="replace")
    files = parse_file_summary(readme)
    chosen = choose_files(files, wanted)
    print(f"T-RECS catalogue at {base_url}: {len(files)} data files")
    for f in files:
        size = f"{f.expected_bytes / 1e9:7.2f} GB" if f.expected_bytes else "      ? GB"
        mark = "*" if f in chosen else " "
        print(f"  {mark} {f.name:28s} {size}  {f.explanation[:60]}")
        cols = readme_columns(readme, f.name)
        if cols:
            print(f"      columns: {' '.join(cols)}")
    if list_only:
        return {"files": [f.name for f in files], "chosen": [f.name for f in chosen]}
    record = {"url": base_url, "date": dt.datetime.now(dt.timezone.utc).isoformat(), "files": {}}
    # The ReadMe's mirror first, then the others.
    order = [base_url] + [m for m in mirrors if m != base_url]
    for f in chosen:
        target = dest / f.name.removesuffix(".gz")
        source = "already here"
        if target.exists() and f.expected_bytes and target.stat().st_size == f.expected_bytes:
            print(f"  {target.name}: already here")
        else:
            got, source = _fetch_any(order, f, dest)
            if got.suffix == ".gz":
                with gzip.open(got, "rb") as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
                got.unlink()
            elif got != target:
                got.replace(target)
        size = target.stat().st_size
        if f.expected_bytes and size != f.expected_bytes:
            log.warning(
                "%s is %d bytes; its ReadMe implies %d (check the file before using it)",
                target.name,
                size,
                f.expected_bytes,
            )
        record["files"][target.name] = {"bytes": size, "sha256": file_sha256(target), "from": source}
        print(f"  {target.name}: {size / 1e9:.2f} GB")
    (dest / "SOURCE.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"T-RECS files in {dest} (provenance in SOURCE.json)")
    print(
        f"The published catalogues cover a limited area; sksgpu tiles them over the field. "
        f"For a larger independent area, run the T-RECS code: {TRECS_CODE}"
    )
    return record


def _fetch_any(mirrors: list[str], f: CdsFile, dest: Path) -> tuple[Path, str]:
    """The file as listed, or its .gz (CDS serves both for most files), from the first mirror that has it."""
    names = [f.name] if f.name.endswith(".gz") else [f.name, f.name + ".gz"]
    errors = []
    for base in mirrors:
        for name in names:
            try:
                return download(base + name, dest / name), base + name
            except (urllib.error.URLError, OSError, RuntimeError) as exc:
                errors.append(f"{base}{name}: {exc}")
    raise RuntimeError(f"{f.name} not available from any mirror:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
FLUX_RE = re.compile(r"^[IS]_?(\d+(?:\.\d+)?)(T)?(?:MHz)?$", re.I)


def flux_columns(colnames: list[str]) -> dict[float, str]:
    """Total-intensity flux columns and their frequencies in Hz (``I150`` -> 150 MHz; ``I1T`` -> 1 THz)."""
    out = {}
    for c in colnames:
        m = FLUX_RE.match(c)
        if m:
            value = float(m.group(1))
            out[value * (1e12 if m.group(2) else 1e6)] = c
    return dict(sorted(out.items()))


def read_table(path: Path, readme: Path | None = None):
    """A T-RECS catalogue as an astropy Table (FITS, or CDS ASCII with its ReadMe)."""
    from astropy.table import Table

    if path.suffix.lower() in (".fits", ".fit", ".fz"):
        return Table.read(path, hdu=1)
    readme = readme or path.parent / "ReadMe"
    if readme.exists():
        return Table.read(path, format="ascii.cds", readme=str(readme))
    # A machine-readable table with its description in the file itself.
    return Table.read(path, format="ascii.cds")


def to_skymodel(table, cfg: dict):
    """Turn a T-RECS table into a :class:`SkyModel` *in field-centre offsets*.

    ``ra_deg``/``dec_deg`` hold offsets (deg) from the patch centre on the
    tangent plane; :func:`place` puts them on the sky. Each source's spectrum
    is a power law through its two lowest-frequency fluxes, referenced to the
    lowest frequency (T-RECS starts at 150 MHz, so lower SKA-Low frequencies
    are extrapolated with that index).
    """
    from .skymodel import SkyModel

    cols = cfg.get("columns") or {}
    names = list(table.colnames)
    fcols = flux_columns(names)
    if cols.get("flux_mjy"):
        fcols = {float(k): v for k, v in cols["flux_mjy"].items()}
    if not fcols:
        raise KeyError(
            "no flux columns found (expected I<MHz>; set trecs.columns.flux_mjy). "
            f"Columns: {', '.join(names)}"
        )
    freqs = sorted(fcols)
    n = len(table)

    def col(name, default=0.0):
        if name and name in names:
            return np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)
        return np.full(n, default, dtype=float)

    s1 = col(fcols[freqs[0]]) * 1e-3
    if len(freqs) > 1:
        s2 = col(fcols[freqs[1]]) * 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = np.log(s2 / s1) / math.log(freqs[1] / freqs[0])
    else:
        alpha = np.full(n, float(cfg.get("default_alpha", -0.7)))
    alpha = np.where(np.isfinite(alpha), alpha, float(cfg.get("default_alpha", -0.7)))

    x_name, y_name = cols.get("x_deg", "x_coord"), cols.get("y_deg", "y_coord")
    if x_name in names and y_name in names:
        x, y = col(x_name), col(y_name)
    else:
        lon, lat = col(cols.get("lon_deg", "longitude")), col(cols.get("lat_deg", "latitude"))
        if not (np.isfinite(lon).any() and np.isfinite(lat).any()):
            raise KeyError(
                f"no positions (x_coord/y_coord or longitude/latitude). Columns: {', '.join(names)}"
            )
        lon0 = math.degrees(
            math.atan2(np.nanmean(np.sin(np.radians(lon))), np.nanmean(np.cos(np.radians(lon))))
        )
        lat0 = float(np.nanmedian(lat))
        dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
        x, y = dlon * np.cos(np.radians(lat)), lat - lat0

    bmaj = col(cols.get("bmaj_arcsec", "bmaj"), np.nan)
    if not np.isfinite(bmaj).any():
        bmaj = col(cols.get("size_arcsec", "size"), 0.0)
    bmin = col(cols.get("bmin_arcsec", "bmin"), np.nan)
    bmin = np.where(np.isfinite(bmin), bmin, bmaj)
    pa = col(cols.get("pa_deg", "PA"), 0.0)
    return SkyModel(
        name=np.array([f"trecs{i:08d}" for i in range(n)]),
        ra_deg=x,
        dec_deg=y,
        flux_jy=s1,
        ref_freq_hz=np.full(n, freqs[0]),
        alpha=alpha,
        curvature=np.zeros(n),
        major_arcsec=np.where(np.isfinite(bmaj), bmaj, 0.0),
        minor_arcsec=np.where(np.isfinite(bmin), bmin, 0.0),
        pa_deg=np.where(np.isfinite(pa), pa, 0.0),
        q_jy=np.zeros(n),
        u_jy=np.zeros(n),
        v_jy=np.zeros(n),
    )


def load(cfg: dict):
    """Read every T-RECS file named in ``cfg`` (``trecs`` block of skymodel.yaml).

    Returns the combined :class:`SkyModel` in patch offsets, the patch side
    (deg) and safe metadata.
    """
    from .skymodel import SkyModel, clean

    tdir = Path(cfg.get("dir") or "")
    if "${" in str(tdir) or not tdir.exists():
        raise FileNotFoundError(f"T-RECS directory {tdir} not found (run `sksgpu trecs fetch`)")
    names = cfg.get("files") or []
    paths = (
        [tdir / n for n in names]
        if names
        else sorted(
            p
            for p in tdir.iterdir()
            if p.is_file() and p.name not in ("ReadMe", "SOURCE.json") and not p.name.endswith(".partial")
        )
    )
    if not paths:
        raise FileNotFoundError(f"no T-RECS catalogue files in {tdir}")
    parts, meta = [], {"trecs_files": {}}
    for path in paths:
        table = read_table(path)
        sky = clean(to_skymodel(table, cfg), cfg)
        parts.append(sky)
        meta["trecs_files"][path.name] = {"rows": len(table), "sha256": file_sha256(path)}
    from dataclasses import fields

    sky = SkyModel(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(SkyModel)})
    side = float(cfg.get("patch_side_deg") or 0.0) or float(max(np.ptp(sky.ra_deg), np.ptp(sky.dec_deg)))
    meta.update(trecs_components=len(sky), trecs_patch_side_deg=side)
    return sky, side, meta


def place(sky, side_deg: float, ra0: float, dec0: float, radius_deg: float, seed: int = 7):
    """Put a T-RECS patch (offsets) on the sky around (ra0, dec0), tiling it to fill ``radius_deg``.

    The patch is repeated on a square grid of tangent-plane offsets; each copy
    gets a random 90-degree rotation and flip so neighbouring tiles differ.
    Repeated sources matter for imaging, not for timing. Offsets are
    tangent-plane (gnomonic) coordinates, so the source density falls slightly
    towards the edge of a wide field (about 1/cos^3 of the radius).
    """
    from dataclasses import fields

    from .skymodel import SkyModel

    rng = np.random.default_rng(seed)
    x0, y0 = sky.ra_deg - np.mean(sky.ra_deg), sky.dec_deg - np.mean(sky.dec_deg)
    n_half = max(0, math.ceil(radius_deg / side_deg - 0.5)) if side_deg > 0 else 0
    tiles = []
    for i in range(-n_half, n_half + 1):
        for j in range(-n_half, n_half + 1):
            k = rng.integers(4)
            c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
            x, y = c * x0 - s * y0, s * x0 + c * y0
            if rng.integers(2):
                x = -x
            x, y = x + i * side_deg, y + j * side_deg
            keep = np.hypot(x, y) <= radius_deg
            if keep.any():
                tiles.append((np.flatnonzero(keep), x[keep], y[keep], k))
    idx = np.concatenate([t[0] for t in tiles]) if tiles else np.array([], dtype=int)
    xs = np.concatenate([t[1] for t in tiles]) if tiles else np.array([])
    ys = np.concatenate([t[2] for t in tiles]) if tiles else np.array([])
    out = SkyModel(**{f.name: np.asarray(getattr(sky, f.name))[idx] for f in fields(SkyModel)})
    out.pa_deg = (
        (out.pa_deg + 90.0 * np.concatenate([np.full(len(t[0]), t[3]) for t in tiles])) % 180.0
        if tiles
        else out.pa_deg
    )
    # Gnomonic projection of the offsets about the field centre.
    xr, yr = np.radians(xs), np.radians(ys)
    ra0r, dec0r = math.radians(ra0), math.radians(dec0)
    rho = np.hypot(xr, yr)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(
            np.cos(c) * math.sin(dec0r) + np.where(rho > 0, yr * np.sin(c) * math.cos(dec0r) / rho, 0)
        )
        ra = ra0r + np.arctan2(
            xr * np.sin(c), rho * math.cos(dec0r) * np.cos(c) - yr * math.sin(dec0r) * np.sin(c)
        )
    out.ra_deg = np.degrees(ra) % 360.0
    out.dec_deg = np.degrees(dec)
    out.name = np.array([f"trecs{i:08d}" for i in range(len(out))])
    return out
