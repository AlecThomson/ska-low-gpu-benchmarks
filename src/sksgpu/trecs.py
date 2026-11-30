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

import contextlib
import datetime as dt
import gzip
import hashlib
import json
import logging
import math
import re
import shutil
import socket
import time
import urllib.error
import urllib.request
import zlib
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
        # Some ReadMes start an explanation with "*" (a CDS note marker); drop it so it
        # isn't confused with the "selected" mark that `fetch` prints.
        explanation = parts[3].strip().lstrip("*").strip() if len(parts) > 3 else ""
        files.append(CdsFile(name, lrecl, records, explanation))
    return files


def readme_layout(readme: str, filename: str) -> list[tuple[str, int, int]]:
    """Columns of ``filename`` from the ReadMe's byte-by-byte description:
    (label, first byte, last byte), 1-based and inclusive. A description can
    name several files, or a pattern (``sfgswide*.dat``)."""
    import fnmatch

    name = filename.removesuffix(".gz")
    cols, inside, rules = [], False, 0
    for line in readme.splitlines():
        if line.lower().startswith("byte-by-byte description of file"):
            names = line.split(":", 1)[1].split() if ":" in line else []
            inside = any(fnmatch.fnmatch(name, n.strip(",")) for n in names)
            rules = 0
            continue
        if not inside:
            continue
        if line.startswith("----"):
            rules += 1
            if rules == 3:
                inside = False
            continue
        m = re.match(r"\s*(\d+)(?:-\s*(\d+))?\s+\S+\s+\S+\s+(\S+)", line)
        if rules == 2 and m:
            first = int(m.group(1))
            cols.append((m.group(3), first, int(m.group(2) or first)))
    return cols


def readme_columns(readme: str, filename: str) -> list[str]:
    """Column labels from the ReadMe's byte-by-byte description of ``filename``."""
    return [label for label, _, _ in readme_layout(readme, filename)]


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


class IncompleteDownloadError(OSError):
    """The server closed the connection before sending the whole file."""


class CorruptDownloadError(Exception):
    """A downloaded file that is complete as transferred but unusable (e.g. a truncated gzip)."""


def _expected_total(resp, already: int) -> int | None:
    """The full size of the file being sent: Content-Range's total, else Content-Length + bytes held."""
    rng = resp.headers.get("Content-Range") or ""
    total = rng.rpartition("/")[2].strip()
    if total.isdigit():
        return int(total)
    length = (resp.headers.get("Content-Length") or "").strip()
    return already + int(length) if length.isdigit() else None


def download(url: str, dest: Path, retries: int = 5, chunk: int = 1 << 20, fresh: bool = False) -> Path:
    """Download ``url`` to ``dest``, resuming a partial file, with retries.

    A partial file is resumed only from the URL it came from (recorded next to it in
    ``<name>.partial.url``): mirrors compress their .gz files separately, so their
    bytes differ. ``fresh`` discards any partial file. The file is renamed to ``dest``
    only when all the bytes the server announced have arrived; urllib returns a short
    read, not an error, when a connection drops.
    """
    part = dest.with_name(dest.name + ".partial")
    source = dest.with_name(dest.name + ".partial.url")
    same_source = source.exists() and source.read_text().strip() == url
    if fresh or not same_source:
        part.unlink(missing_ok=True)
        source.unlink(missing_ok=True)

    def done() -> Path:
        part.replace(dest)
        source.unlink(missing_ok=True)
        return dest

    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            with _request(url, have) as resp:
                resumed = bool(have) and getattr(resp, "status", 200) == 206
                total = _expected_total(resp, have if resumed else 0)
                source.write_text(url + "\n")  # only once the server has answered
                with open(part, "ab" if resumed else "wb") as f:
                    while block := resp.read(chunk):
                        f.write(block)
            got = part.stat().st_size
            if total is not None and got < total:
                raise IncompleteDownloadError(f"connection closed after {got:,} of {total:,} bytes")
            return done()
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have:  # nothing left to send: the partial file is complete
                return done()
            if exc.code in (403, 404, 410):
                raise
            err = exc
        except FileNotFoundError:  # a file:// mirror without this file: not worth retrying
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            # A host that doesn't resolve won't a few seconds later: go to the next mirror.
            if isinstance(getattr(exc, "reason", None), socket.gaierror):
                raise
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


# The release's three tiers (Bonaldi et al. 2019): separate simulations of
# different areas and depths, so only one is ever used. Matched in file names.
TIERS = {"deep": "deep", "medium": "medi", "wide": "wide"}


def choose_files(files: list[CdsFile], wanted: list[str] | None, tier: str | None = None) -> list[CdsFile]:
    """Files named in ``wanted`` (glob patterns), else the AGN and SFG catalogues
    of ``tier``, else all AGN and SFG catalogues."""
    import fnmatch

    files = [f for f in files if "/" not in f.name and "*" not in f.name]
    if wanted:
        out = [f for f in files if any(fnmatch.fnmatch(f.name, w) for w in wanted)]
        missing = [w for w in wanted if not any(fnmatch.fnmatch(f.name, w) for f in files)]
        if missing:
            raise ValueError(f"not in the catalogue's file list: {', '.join(missing)}")
        return out
    pops = [f for f in files if re.search(r"\b(agn|sfg|star.?forming)", f"{f.name} {f.explanation}", re.I)]
    pops = pops or files
    if tier:
        key = TIERS.get(tier, tier)
        pops = [f for f in pops if key in f.name.lower()]
        if not pops:
            raise ValueError(f"no catalogue files of tier {tier!r} (file names containing {key!r})")
    return pops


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


# VizieR mirror hosts tried by `fetch` when trecs.discover_mirrors is on, besides
# trecs.mirrors, with the paths their catalogue file areas may sit under. Hosts that
# don't answer are skipped; the mirrors' own list (mirrors.gml) can add more.
VIZIER_HOSTS = [
    "cdsarc.cds.unistra.fr",  # CDS, Strasbourg
    "vizier.cds.unistra.fr",
    "vizier.cfa.harvard.edu",  # CfA, USA
    "vizier.nao.ac.jp",  # NAOJ, Japan
    "vizier.idia.ac.za",  # IDIA, South Africa
    "vizier.iucaa.in",  # IUCAA, India
    "vizier.china-vo.org",  # China-VO
    "vizier.inasan.ru",  # INASAN, Russia
]
CATALOGUE = "VII/282"
CATALOGUE_PATHS = [
    f"/ftp/cats/{CATALOGUE}/",
    f"/VizieR/ftp/cats/{CATALOGUE}/",
    f"/viz-bin/ftp/cats/{CATALOGUE}/",
    f"/vizier/ftp/cats/{CATALOGUE}/",
    f"/ftp/{CATALOGUE}/",
]


def fetch(
    dest: Path,
    mirrors: str | list[str] | None = None,
    wanted: list[str] | None = None,
    list_only: bool = False,
    tier: str | None = "wide",
    min_flux_mjy: float | None = None,
    connections: int = 8,
    use_mirrors: int = 3,
    discover: bool = False,
    hosts: list[str] | None = None,
    rank_only: bool = False,
) -> dict:
    """Download the T-RECS catalogue (ReadMe + chosen files) into ``dest``.

    ``mirrors`` are base URLs (or a local directory). Over http(s), every mirror
    that serves the ReadMe is used (with ``discover``, also those found on
    ``hosts``, default VIZIER_HOSTS): each file is looked up on each mirror
    (``.gz`` first), the mirrors are timed, and the files are downloaded in
    byte-range segments from the fastest ``use_mirrors`` mirrors at once, with
    ``connections`` transfers per mirror (:mod:`sksgpu.fetcher`). Each file is
    resumed if partly there, unpacked, checked (gzip CRC; size against its
    ReadMe), and ``SOURCE.json`` records where each came from, its size, sha256
    and the date. A local directory is copied file by file. ``rank_only`` just
    prints the mirrors and their speeds.
    """
    if isinstance(mirrors, str):
        mirrors = [mirrors]
    mirrors = list(dict.fromkeys(normalise_base(m) for m in (mirrors or MIRRORS)))
    dest.mkdir(parents=True, exist_ok=True)
    local = [m for m in mirrors if m.startswith("file://")]
    if local and mirrors[0].startswith("file://"):
        base_url, readme_path = first_readme(mirrors, dest)
        readme = readme_path.read_text(errors="replace")
        chosen = _listing(base_url, readme, wanted, tier)
        if list_only or rank_only:
            return {"files": [f.name for f in parse_file_summary(readme)], "chosen": [f.name for f in chosen]}
        order = [base_url] + [m for m in mirrors if m != base_url]
        sources = {}
        for f in chosen:
            if not _complete(dest, f):
                sources[f.name] = [_fetch_any(order, f, dest)]
        return _record(dest, base_url, chosen, sources, wanted, tier, min_flux_mjy)
    import asyncio

    return asyncio.run(
        _fetch_http(
            dest,
            [m for m in mirrors if not m.startswith("file://")],
            wanted,
            list_only,
            tier,
            min_flux_mjy,
            connections,
            use_mirrors,
            (VIZIER_HOSTS if hosts is None else hosts) if discover else [],
            discover,
            rank_only,
        )
    )


def _listing(base_url: str, readme: str, wanted, tier) -> list[CdsFile]:
    """Print the ReadMe's data files (chosen ones marked) and return the chosen ones."""
    files = parse_file_summary(readme)
    chosen = choose_files(files, wanted, None if wanted else tier)
    print(
        f"T-RECS catalogue at {base_url}: {len(files)} data files ({'chosen' if wanted else tier} marked *)"
    )
    for f in files:
        size = f"{f.expected_bytes / 1e9:7.2f} GB" if f.expected_bytes else "      ? GB"
        mark = "*" if f in chosen else " "
        print(f"  {mark} {f.name:28s} {size}  {f.explanation[:60]}")
        cols = readme_columns(readme, f.name)
        if cols:
            print(f"      columns: {' '.join(cols)}")
    return chosen


def _complete(dest: Path, f: CdsFile) -> bool:
    target = dest / f.name.removesuffix(".gz")
    return target.exists() and bool(f.expected_bytes) and target.stat().st_size == f.expected_bytes


def _record(
    dest: Path, base_url: str, chosen, sources: dict, wanted, tier, min_flux_mjy, mirrors=None
) -> dict:
    """Check sizes, write SOURCE.json, prepare the tier."""
    record = {"url": base_url, "date": dt.datetime.now(dt.timezone.utc).isoformat(), "files": {}}
    if mirrors:
        record["mirrors"] = mirrors
    for f in chosen:
        target = dest / f.name.removesuffix(".gz")
        size = target.stat().st_size
        if f.expected_bytes and size != f.expected_bytes:
            log.warning(
                "%s is %d bytes; its ReadMe implies %d (check the file before using it)",
                target.name,
                size,
                f.expected_bytes,
            )
        record["files"][target.name] = {
            "bytes": size,
            "sha256": file_sha256(target),
            "from": sources.get(f.name, "already here"),
        }
        if f.name not in sources:
            print(f"  {target.name}: already here ({size / 1e9:.2f} GB)")
    (dest / "SOURCE.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"T-RECS files in {dest} (provenance in SOURCE.json)")
    if not wanted and tier:
        prepare(dest, tier, [f.name.removesuffix(".gz") for f in chosen], min_flux_mjy)
    print(
        f"The published catalogues cover a limited area; sksgpu tiles them over the field. "
        f"For a larger independent area, run the T-RECS code: {TRECS_CODE}"
    )
    return record


async def _fetch_http(
    dest,
    bases,
    wanted,
    list_only,
    tier,
    min_flux_mjy,
    connections,
    use_mirrors,
    hosts,
    discover,
    rank_only,
) -> dict:
    from . import fetcher

    async with fetcher.session(connections) as sess:
        found = await fetcher.find_mirrors(
            sess,
            bases,
            hosts,
            CATALOGUE_PATHS,
            "ReadMe",
            accept=lambda text: bool(parse_file_summary(text)),
            discover=discover,
        )
        if not found:
            raise RuntimeError(
                "no mirror served the T-RECS ReadMe (tried "
                + ", ".join([*bases, *hosts])
                + ")\nTry another mirror (--url, or trecs.mirrors), a local copy (--url /path/to/dir), "
                f"or run the T-RECS code: {TRECS_CODE}"
            )
        base_url, readme = found[0]
        (dest / "ReadMe").write_text(readme)
        chosen = _listing(base_url, readme, wanted, tier)
        if list_only:
            return {"files": [f.name for f in parse_file_summary(readme)], "chosen": [f.name for f in chosen]}
        todo = chosen if rank_only else [f for f in chosen if not _complete(dest, f)]
        names = {f.name: ([f.name] if f.name.endswith(".gz") else [f.name + ".gz", f.name]) for f in todo}
        working = [b for b, _ in found]
        print(
            f"Mirrors serving the catalogue: {len(working)}; looking up {len(todo)} files on each", flush=True
        )
        ranking = await fetcher.rank(
            sess, working, names, test=bool(todo) and (rank_only or len(working) > 1)
        )
        _print_ranking(ranking, todo)
        if rank_only:
            return {"mirrors": {b: ranking.rates[b] for b in ranking.order}}
        jobs, missing = [], []
        for f in todo:
            copies = ranking.copies[f.name]
            if not copies:
                missing.append(f.name)
                continue
            target = dest / f.name.removesuffix(".gz")
            for n in names[f.name]:  # single-stream downloads from older versions
                for extra in (".partial", ".partial.url"):
                    (dest / (n + extra)).unlink(missing_ok=True)

            def finish(path: Path, target: Path = target) -> None:
                try:
                    _finish(path, target)
                except CorruptDownloadError as exc:
                    raise fetcher.CorruptError(str(exc)) from exc

            jobs.append(
                fetcher.Job(f.name, fetcher.attempts_for(copies, ranking.rates, use_mirrors), dest, finish)
            )
        if missing:
            raise RuntimeError(f"not on any working mirror: {', '.join(missing)}")
        sources: dict[str, list[str]] = {}

        def done(job) -> str:
            target = dest / job.key.removesuffix(".gz")
            took = time.monotonic() - job.t0
            size = target.stat().st_size
            sources[job.key] = [m + job.attempt.name for m in sorted(job.used)]
            hosts_used = ", ".join(fetcher._host(m) for m in sorted(job.used))
            return f"  {target.name}: {size / 1e9:.2f} GB in {took / 60:.1f} min from {hosts_used}"

        if jobs:
            total = sum(j.attempt.size for j in jobs)
            print(
                f"Downloading {len(jobs)} files ({total / 1e9:.1f} GB as served) with {connections} "
                "connections per mirror",
                flush=True,
            )
        failed = await fetcher.download(sess, jobs, connections, on_done=done)
    if failed:
        raise RuntimeError(
            "these files did not download:\n  "
            + "\n  ".join(f"{j.key}: {j.failed}" for j in failed)
            + "\nRun the same command again: finished files and segments are kept."
        )
    rates = {b: round(ranking.rates[b], 1) for b in ranking.order}
    return _record(dest, base_url, chosen, sources, wanted, tier, min_flux_mjy, rates)


def _print_ranking(ranking, todo) -> None:
    print("  mirror                                                       MB/s   files")
    for b in ranking.order:
        n = sum(any(c.base == b for c in ranking.copies[f.name]) for f in todo)
        rate = f"{ranking.rates[b]:6.1f}" if ranking.rates[b] else "     -"
        print(f"  {b:60s} {rate}   {n}/{len(todo)}")


def _finish(got: Path, target: Path) -> None:
    """Unpack a downloaded .gz into ``target`` (via a temporary file), or move the file there.

    gzip checks the data's CRC and length, so a truncated or damaged copy raises
    CorruptDownloadError and leaves nothing behind."""
    if got.suffix != ".gz":
        if got != target:
            got.replace(target)
        return
    tmp = target.with_name(target.name + ".unpacking")
    try:
        with gzip.open(got, "rb") as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        tmp.unlink(missing_ok=True)
        raise CorruptDownloadError(f"{got.name} is damaged or incomplete ({exc})") from exc
    finally:
        got.unlink(missing_ok=True)
    tmp.replace(target)


def _fetch_any(mirrors: list[str], f: CdsFile, dest: Path) -> str:
    """Download the file as listed, or its .gz (CDS serves both for most files), from the
    first mirror that has a good copy, into ``dest``; returns the URL it came from.

    A copy that arrives damaged is downloaded once more from scratch before moving on."""
    target = dest / f.name.removesuffix(".gz")
    names = [f.name] if f.name.endswith(".gz") else [f.name, f.name + ".gz"]
    errors = []
    for base in mirrors:
        for name in names:
            size = f"{f.expected_bytes / 1e9:.2f} GB" if f.expected_bytes else "size unknown"
            for fresh in (False, True):
                again = " again, from the start" if fresh else ""
                print(f"  {name}: downloading ({size}) from {base}{again}", flush=True)
                try:
                    _finish(download(base + name, dest / name, fresh=fresh), target)
                    return base + name
                except CorruptDownloadError as exc:
                    log.warning("%s", exc)
                    errors.append(f"{base}{name}: {exc}")
                except (urllib.error.URLError, OSError, RuntimeError) as exc:
                    errors.append(f"{base}{name}: {exc}")
                    break
    raise RuntimeError(f"{f.name} not available from any mirror:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------------------
# Preparing: the downloaded tier, cut and compacted once
# ---------------------------------------------------------------------------
MIN_FLUX_MJY = 0.1  # at the lowest frequency (150 MHz); trecs.min_flux_mjy


def prepared_path(tdir: Path, tier: str) -> Path:
    return Path(tdir) / f"prepared_{tier}.fits"


def _bytes_to_float(block: np.ndarray) -> np.ndarray:
    """A 2-D uint8 block of fixed-width text fields -> floats (blank fields -> NaN)."""
    s = np.ascontiguousarray(block).view(f"S{block.shape[1]}").ravel()
    try:
        return s.astype(float)
    except ValueError:
        out = np.full(len(s), np.nan)
        for i, v in enumerate(s):
            with contextlib.suppress(ValueError):
                out[i] = float(v)
        return out


def read_fixed_width(
    path: Path,
    layout: list[tuple[str, int, int]],
    labels: list[str],
    cut: tuple[str, float] | None = None,
    chunk_bytes: int = 1 << 28,
) -> dict[str, np.ndarray]:
    """Columns ``labels`` of a CDS fixed-width file, read in chunks, keeping
    only rows where ``cut[0] >= cut[1]``. Lines may have trailing blanks
    trimmed. Only the requested columns are parsed."""
    spans = {label: (a, b) for label, a, b in layout}
    width = max(b for _, _, b in layout)
    parts: dict[str, list[np.ndarray]] = {label: [] for label in labels}
    with open(path, "rb") as f:
        while lines := f.readlines(chunk_bytes):
            rec = np.array([ln.rstrip(b"\r\n") for ln in lines], dtype=f"S{width}")
            raw = rec.view(np.uint8).reshape(len(rec), width)

            rows = None
            if cut:
                a, b = spans[cut[0]]
                rows = np.flatnonzero(_bytes_to_float(raw[:, a - 1 : b]) >= cut[1])
            for label in labels:
                a, b = spans[label]
                block = raw[:, a - 1 : b] if rows is None else raw[rows, a - 1 : b]
                parts[label].append(_bytes_to_float(block))
    return {label: np.concatenate(v) if v else np.array([]) for label, v in parts.items()}


def _find(names: list[str], *candidates: str) -> str | None:
    lower = {n.lower(): n for n in names}
    return next((lower[c.lower()] for c in candidates if c.lower() in lower), None)


def prepare(tdir: Path, tier: str, files: list[str] | None = None, min_flux_mjy: float | None = None) -> Path:
    """Compact the tier's downloaded catalogues into ``prepared_<tier>.fits``:
    only the columns sksgpu uses, only sources above ``min_flux_mjy`` at the
    lowest frequency, and a ``pop`` column (agn/sfg). Reads the CDS
    fixed-width files once, in a streaming pass."""
    from astropy.table import Table, vstack

    tdir = Path(tdir)
    readme = (tdir / "ReadMe").read_text(errors="replace")
    min_flux = MIN_FLUX_MJY if min_flux_mjy is None else float(min_flux_mjy)
    if files is None:
        files = [f.name.removesuffix(".gz") for f in choose_files(parse_file_summary(readme), None, tier)]
    tables, counts = [], {}
    for name in files:
        layout = readme_layout(readme, name)
        if not layout:
            raise RuntimeError(f"the ReadMe has no byte-by-byte description of {name}")
        labels = [label for label, _, _ in layout]
        fluxes = flux_columns(labels)
        low = list(fluxes.values())[:2]
        pos = [_find(labels, "x_coord", "xcoord"), _find(labels, "y_coord", "ycoord")]
        if None in pos:
            pos = [_find(labels, "longitude", "GLON"), _find(labels, "latitude", "GLAT")]
        shape = [
            c
            for c in (
                _find(labels, *n) for n in (("bmaj",), ("bmin",), ("PA",), ("Size", "size"), ("e1",), ("e2",))
            )
            if c
        ]
        want = list(dict.fromkeys(low + [p for p in pos if p] + shape))
        print(f"  {name}: reading {', '.join(want)} for sources >= {min_flux} mJy at {low[0]}...")
        cols = read_fixed_width(tdir / name, layout, want, cut=(low[0], min_flux))
        t = Table(cols)
        t["pop"] = "agn" if "agn" in name.lower() else "sfg"
        tables.append(t)
        counts[name] = len(t)
        print(f"  {name}: {len(t)} sources kept")
    table = vstack(tables, metadata_conflicts="silent")
    table.meta.update({"TIER": tier, "MINFLUX": min_flux})
    out = prepared_path(tdir, tier)
    table.write(out, overwrite=True)
    (tdir / f"prepared_{tier}.json").write_text(
        json.dumps({"tier": tier, "min_flux_mjy": min_flux, "rows": counts, "total": len(table)}, indent=1)
        + "\n"
    )
    print(f"prepared {out}: {len(table)} sources")
    return out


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
        found = _find(names, name) if name else None
        if found:
            return np.ma.filled(np.ma.asarray(table[found], dtype=float), np.nan)
        return np.full(n, default, dtype=float)

    s1 = col(fcols[freqs[0]]) * 1e-3
    if len(freqs) > 1:
        s2 = col(fcols[freqs[1]]) * 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = np.log(s2 / s1) / math.log(freqs[1] / freqs[0])
    else:
        alpha = np.full(n, float(cfg.get("default_alpha", -0.7)))
    alpha = np.where(np.isfinite(alpha), alpha, float(cfg.get("default_alpha", -0.7)))

    x_name = cols.get("x_deg") or _find(names, "x_coord", "xcoord")
    y_name = cols.get("y_deg") or _find(names, "y_coord", "ycoord")
    if x_name and y_name and _find(names, x_name) and _find(names, y_name):
        x, y = col(x_name), col(y_name)
    else:
        lon = col(cols.get("lon_deg") or _find(names, "longitude", "GLON"), np.nan)
        lat = col(cols.get("lat_deg") or _find(names, "latitude", "GLAT"), np.nan)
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
    bmin = col(cols.get("bmin_arcsec", "bmin"), np.nan)
    pa = col(cols.get("pa_deg", "PA"), np.nan)
    if not np.isfinite(bmaj).any():
        # The CDS release: an apparent size, and for star-forming galaxies
        # ellipticity components e1, e2 (|e| = (1 - b/a) / (1 + b/a)).
        bmaj = col(cols.get("size_arcsec", "size"), 0.0)
        e1, e2 = col("e1", np.nan), col("e2", np.nan)
        e = np.clip(np.hypot(e1, e2), 0, 0.99)
        ratio = np.where(np.isfinite(e), (1 - e) / (1 + e), 1.0)
        bmin = bmaj * ratio
        pa = np.where(np.isfinite(e1) & np.isfinite(e2), 0.5 * np.degrees(np.arctan2(e2, e1)) % 180.0, 0.0)
    bmin = np.where(np.isfinite(bmin), bmin, bmaj)
    pa = np.where(np.isfinite(pa), pa, 0.0)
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
    tier = cfg.get("tier") or "wide"
    names = cfg.get("files") or []
    if names:
        paths = [tdir / n for n in names]
    elif prepared_path(tdir, tier).exists():
        paths = [prepared_path(tdir, tier)]
    else:
        # T-RECS code output, or small catalogues: the tier's files as they are.
        key = TIERS.get(tier, tier)
        paths = sorted(
            p
            for p in tdir.iterdir()
            if p.is_file()
            and p.suffix in (".fits", ".fit", ".dat")
            and not p.name.startswith("prepared_")
            and (key in p.name.lower() or p.suffix != ".dat")
        )
    if not paths:
        raise FileNotFoundError(
            f"no T-RECS catalogue files of tier {tier!r} in {tdir} (run `sksgpu trecs fetch`)"
        )
    meta_tier = {"trecs_tier": tier}
    parts, meta = [], {"trecs_files": {}}
    for path in paths:
        table = read_table(path)
        sky = clean(to_skymodel(table, cfg), cfg)
        parts.append(sky)
        meta["trecs_files"][path.name] = {"rows": len(table), "sha256": file_sha256(path)}
    from dataclasses import fields

    sky = SkyModel(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(SkyModel)})
    side = float(cfg.get("patch_side_deg") or 0.0) or float(max(np.ptp(sky.ra_deg), np.ptp(sky.dec_deg)))
    meta.update(meta_tier, trecs_components=len(sky), trecs_patch_side_deg=side)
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
