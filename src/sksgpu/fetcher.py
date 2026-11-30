"""Fast, resumable downloads of large files from several mirrors at once.

Used by ``sksgpu trecs fetch``. Three steps, all in one asyncio event loop with
aiohttp:

1. :func:`find_mirrors`: which candidate base URLs serve the catalogue (its
   ``ReadMe``). Bare host names are tried with a list of path patterns, since
   VizieR mirrors don't all lay out their file area alike.
2. :func:`rank`: each mirror's copy of every wanted file (name, size, whether
   it serves byte ranges), and a short speed test of each mirror.
3. :func:`download`: every file split into byte-range segments, served from a
   queue to ``connections`` workers per mirror, so faster mirrors take more
   segments. A segment that drops is resumed from where it stopped; finished
   segments survive an interrupted run. When a file's last segment arrives it
   is joined, its size checked, and handed to ``finish`` (which unpacks it and
   checks gzip's CRC) in a thread while the other downloads carry on.

A file whose bytes turn out wrong (copies on different mirrors can differ even
at the same size) is downloaded again from each mirror alone, in rank order,
before it is reported as failed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shutil
import socket
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp

log = logging.getLogger(__name__)

USER_AGENT = "sksgpu-fetch/1"
CHUNK = 4 << 20  # bytes written to disk at a time
SEGMENT_BYTES = 128 << 20
RETRIES = 5


class FetchError(RuntimeError):
    """A download that could not be completed."""


class NotServedError(FetchError):
    """The mirror refuses this file or range (HTTP 4xx): not worth retrying there."""


class CorruptError(Exception):
    """A file that arrived complete but whose content is wrong (raised by ``finish``)."""


def session(connections: int, trust_env: bool = True) -> aiohttp.ClientSession:
    """A session for up to ``connections`` transfers per host, honouring proxy settings."""
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0, limit_per_host=connections + 4),
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=20, sock_read=120),
        headers={"User-Agent": USER_AGENT},
        trust_env=trust_env,
    )


def _dns_failure(exc: BaseException) -> bool:
    """True for a host name that doesn't resolve (no point retrying it)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, socket.gaierror) or isinstance(getattr(exc, "os_error", None), socket.gaierror):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


TRANSIENT = (aiohttp.ClientError, asyncio.TimeoutError, OSError)


# ---------------------------------------------------------------------------
# 1. Mirrors that serve the catalogue
# ---------------------------------------------------------------------------
async def _get_small(sess: aiohttp.ClientSession, url: str, limit: int = 1 << 20, timeout: float = 15):
    """(status, text) of a small file; raises on network errors."""
    async with sess.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
        if resp.status != 200:
            return resp.status, ""
        body = await resp.content.read(limit)
        return 200, body.decode(errors="replace")


async def _probe_base(sess, base: str, probe: str, accept: Callable[[str], bool]) -> tuple[str, str] | None:
    """(base, text of ``probe``) if ``base`` serves an acceptable ``probe`` file."""
    try:
        status, text = await _get_small(sess, base + probe)
    except TRANSIENT as exc:
        log.info("mirror %s: %s", base, exc)
        raise
    return (base, text) if status == 200 and accept(text) else None


async def _probe_host(sess, host: str, paths: list[str], probe: str, accept) -> tuple[str, str] | None:
    """The first ``scheme://host/path/`` that serves ``probe``: https first, then http."""
    for scheme in ("https", "http"):
        for path in paths:
            try:
                found = await _probe_base(sess, f"{scheme}://{host}{path}", probe, accept)
            except TRANSIENT as exc:
                if _dns_failure(exc):  # the host doesn't resolve: drop it
                    return None
                break  # no connection with this scheme: try the other
            if found:
                return found
    return None


async def _discover_hosts(sess, bases: list[str]) -> set[str]:
    """Host names listed in VizieR's mirrors.gml on the mirrors that answered."""
    hosts: set[str] = set()
    roots = {re.match(r"(https?://[^/]+)", b).group(1) for b in bases if b.startswith("http")}
    for root in roots:
        for page in ("/mirrors.gml", "/vizier/mirrors.gml", "/viz-bin/mirrors.gml"):
            with contextlib.suppress(*TRANSIENT):
                status, text = await _get_small(sess, root + page, timeout=10)
                if status == 200:
                    hosts |= {h.lower() for h in re.findall(r"https?://([\w.-]*vizier[\w.-]*)", text, re.I)}
    return hosts


async def find_mirrors(
    sess,
    bases: list[str],
    hosts: Iterable[str] = (),
    paths: Iterable[str] = (),
    probe: str = "ReadMe",
    accept: Callable[[str], bool] = bool,
    discover: bool = False,
    timeout: float = 60,
) -> list[tuple[str, str]]:
    """Working mirrors as ``(base URL, text of probe)``: ``bases`` in their order, then
    those found on ``hosts`` (and, with ``discover``, on hosts listed by the mirrors)."""
    paths = list(paths)

    async def run(coros):
        tasks = [asyncio.ensure_future(c) for c in coros]
        done, pending = await asyncio.wait(tasks, timeout=timeout) if tasks else (set(), set())
        for t in pending:
            t.cancel()
        out = []
        for t in tasks:
            if t in done and not t.cancelled() and t.exception() is None and t.result():
                out.append(t.result())
            elif t in done and not t.cancelled() and t.exception() is not None:
                log.info("mirror probe failed: %s", t.exception())
        return out

    async def base_or_none(b):
        try:
            return await _probe_base(sess, b, probe, accept)
        except TRANSIENT:
            return None

    found = await run(base_or_none(b) for b in bases)
    known = {_host(b) for b in bases}
    hosts = [h for h in dict.fromkeys(h.lower() for h in hosts) if h not in known]
    found += await run(_probe_host(sess, h, paths, probe, accept) for h in hosts)
    if discover and paths:
        known |= set(hosts)
        extra = [h for h in sorted(await _discover_hosts(sess, [b for b, _ in found])) if h not in known]
        if extra:
            log.info("mirrors.gml lists further hosts: %s", ", ".join(extra))
            found += await run(_probe_host(sess, h, paths, probe, accept) for h in extra)
    seen, out = set(), []
    for base, text in found:
        if base not in seen:
            seen.add(base)
            out.append((base, text))
    return out


def _label(url: str) -> str:
    """A short name for a mirror: ``cfa`` for vizier.cfa.harvard.edu, else the host."""
    parts = _host(url).split(".")
    return parts[1] if parts[0] in ("vizier", "cdsarc") and len(parts) > 2 else _host(url)


def _host(url: str) -> str:
    m = re.match(r"https?://([^/:]+)", url)
    return m.group(1).lower() if m else url


# ---------------------------------------------------------------------------
# 2. What each mirror has, and how fast it is
# ---------------------------------------------------------------------------
@dataclass
class Copy:
    """One mirror's copy of a file."""

    base: str
    name: str  # the name on the mirror (e.g. with .gz)
    size: int
    ranges: bool

    @property
    def url(self) -> str:
        return self.base + self.name


async def remote_file(sess, url: str) -> tuple[int, bool] | None:
    """(size, serves byte ranges) of a remote file, or None if it isn't there."""
    for attempt in range(3):
        try:
            async with sess.get(url, headers={"Range": "bytes=0-0"}) as resp:
                if resp.status == 206:
                    total = (resp.headers.get("Content-Range") or "").rpartition("/")[2]
                    if total.isdigit():
                        return int(total), True
                if resp.status == 200 and resp.content_length is not None:
                    return resp.content_length, False  # the body is never read
                return None
        except TRANSIENT as exc:
            if _dns_failure(exc) or attempt == 2:
                log.info("%s: %s", url, exc)
                return None
            await asyncio.sleep(1)
    return None


async def speed_test(
    sess, copy: Copy, budget: int = 32 << 20, seconds: float = 10, streams: int = 4
) -> float:
    """MB/s from ``streams`` parallel reads of ``copy`` (at most ``budget`` bytes or ``seconds``)."""
    got = 0
    t0 = time.monotonic()
    deadline = t0 + seconds
    per = max(budget // streams, 1)

    async def one(offset: int):
        nonlocal got
        headers = {"Range": f"bytes={offset}-{min(offset + per, copy.size) - 1}"} if copy.ranges else {}
        with contextlib.suppress(*TRANSIENT):
            async with sess.get(copy.url, headers=headers) as resp:
                if resp.status not in (200, 206):
                    return
                taken = 0
                async for block in resp.content.iter_chunked(1 << 16):
                    got += len(block)
                    taken += len(block)
                    if taken >= per or time.monotonic() > deadline:
                        break

    offsets = [i * copy.size // streams for i in range(streams)] if copy.ranges else [0]
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.gather(*(one(o) for o in offsets)), seconds + 5)
    return got / 1e6 / max(time.monotonic() - t0, 1e-3)


@dataclass
class Ranking:
    """Working mirrors fastest first, with their copies of each wanted file."""

    rates: dict[str, float]  # base -> MB/s
    copies: dict[str, list[Copy]]  # wanted file -> copies on all mirrors

    @property
    def order(self) -> list[str]:
        return sorted(self.rates, key=lambda b: -self.rates[b])


async def rank(sess, bases: list[str], wanted: dict[str, list[str]], test: bool = True) -> Ranking:
    """Look up each wanted file (under each of its candidate names) on every mirror, then
    time each mirror on the largest file it has. ``wanted`` maps a file to its candidate
    names, preferred first (e.g. ``x.dat.gz``, then ``x.dat``)."""
    keys = [(f, name, base) for f, names in wanted.items() for name in names for base in bases]
    found = await asyncio.gather(*(remote_file(sess, base + name) for _, name, base in keys))
    copies: dict[str, list[Copy]] = {f: [] for f in wanted}
    for (f, name, base), info in zip(keys, found, strict=True):
        if info:
            copies[f].append(Copy(base, name, info[0], info[1]))
    rates = dict.fromkeys(bases, 0.0)
    if test:
        largest = {}
        for cs in copies.values():
            for c in cs:
                if c.size > getattr(largest.get(c.base), "size", -1):
                    largest[c.base] = c
        tested = await asyncio.gather(*(speed_test(sess, c) for c in largest.values()))
        rates.update(zip(largest, tested, strict=True))
    return Ranking(rates, copies)


# ---------------------------------------------------------------------------
# 3. Segmented download
# ---------------------------------------------------------------------------
@dataclass
class Attempt:
    """A set of mirrors with identical copies (same name and size) of one file."""

    name: str
    size: int
    mirrors: list[str]  # fastest first
    ranges: bool


def attempts_for(copies: list[Copy], rates: dict[str, float], use_mirrors: int) -> list[Attempt]:
    """The order to try a file's copies in: the preferred name's copies grouped by size, the
    group with the fastest mirror first; each group from its fastest ``use_mirrors`` mirrors
    together, then from each of its mirrors alone."""
    order = {}
    for c in copies:  # names in the caller's preference order
        order.setdefault(c.name, len(order))
    groups: dict[tuple[str, int], list[Copy]] = {}
    for c in copies:
        groups.setdefault((c.name, c.size), []).append(c)
    out = []

    def group_key(item):
        (name, _), cs = item
        return order[name], -max(rates.get(c.base, 0) for c in cs)

    for (name, size), cs in sorted(groups.items(), key=group_key):
        cs = sorted(cs, key=lambda c: -rates.get(c.base, 0))
        ranged = [c.base for c in cs if c.ranges]
        if len(ranged) > 1 and use_mirrors > 1:
            out.append(Attempt(name, size, ranged[:use_mirrors], True))
        out += [Attempt(name, size, [c.base], c.ranges) for c in cs]
    return out


@dataclass
class Job:
    """One file to download into ``dest``, then hand to ``finish``."""

    key: str
    attempts: list[Attempt]
    dest: Path  # directory
    finish: Callable[[Path], None]  # called (in a thread) with the joined file
    index: int = 0  # current attempt
    pending: list = field(default_factory=list)
    remaining: int = 0
    used: set = field(default_factory=set)  # mirrors that served segments
    failed: str | None = None
    done: bool = False
    t0: float = 0.0

    @property
    def attempt(self) -> Attempt:
        return self.attempts[self.index]


@dataclass
class Segment:
    job: Job
    start: int
    end: int  # inclusive
    tried: set = field(default_factory=set)

    @property
    def path(self) -> Path:
        a = self.job.attempt
        return self.job.dest / f"{a.name}.part-{self.start}-{self.end}"

    @property
    def length(self) -> int:
        return self.end - self.start + 1


class Progress:
    """tqdm bars: one for the whole download (with each mirror's current rate and the
    files done), and one per file while it downloads. Without a terminal (e.g. a
    batch log) only the overall bar is drawn, every 30 s."""

    def __init__(self, total: int, files: int):
        from tqdm import tqdm

        self._tqdm = tqdm
        self.tty = sys.stderr.isatty()
        self.files, self.files_done = files, 0
        self.bar = tqdm(
            total=total,
            desc="T-RECS",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            dynamic_ncols=True,
            smoothing=0.05,
            mininterval=0.5 if self.tty else 30,
        )
        self.file_bars: dict[str, object] = {}
        self.got: dict[str, int] = {}
        self.last, self.t_last = {}, time.monotonic()
        self._postfix()

    def write(self, text: str) -> None:
        self._tqdm.write(text)

    def _postfix(self) -> None:
        now = time.monotonic()
        dt = now - self.t_last
        rates = ", ".join(
            f"{_label(b)} {(n - self.last.get(b, 0)) / 1e6 / max(dt, 1e-3):.0f} MB/s"
            for b, n in sorted(self.got.items(), key=lambda kv: -kv[1])
        )
        self.last, self.t_last = dict(self.got), now
        text = f"{self.files_done}/{self.files} files" + (f" | {rates}" if rates else "")
        self.bar.set_postfix_str(text, refresh=False)

    def add(self, job: Job, base: str, n: int) -> None:
        self.got[base] = self.got.get(base, 0) + n
        self.bar.update(n)
        if self.tty:
            fb = self.file_bars.get(job.key)
            if fb is None:
                fb = self.file_bars[job.key] = self._tqdm(
                    total=job.attempt.size,
                    desc=f"  {job.attempt.name}",
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    leave=False,
                    dynamic_ncols=True,
                    mininterval=0.5,
                )
            fb.update(n)
        if time.monotonic() - self.t_last > 2:
            self._postfix()

    def restart(self, job: Job) -> None:
        """A file is being downloaded again (from other mirrors)."""
        self.bar.total += job.attempt.size
        fb = self.file_bars.get(job.key)
        if fb is not None:
            fb.reset(total=job.attempt.size)
        self.bar.refresh()

    def file_done(self, job: Job) -> None:
        self.files_done += 1
        fb = self.file_bars.pop(job.key, None)
        if fb is not None:
            fb.close()
        self._postfix()

    def close(self) -> None:
        for fb in self.file_bars.values():
            fb.close()
        self._postfix()
        self.bar.close()


def _segments(job: Job, segment_bytes: int) -> list[Segment]:
    a = job.attempt
    if not a.ranges:
        return [Segment(job, 0, a.size - 1)]
    return [Segment(job, s, min(s + segment_bytes, a.size) - 1) for s in range(0, a.size, segment_bytes)]


def _clear_parts(job: Job, name: str | None = None) -> None:
    for p in job.dest.glob(f"{name or job.attempt.name}.part-*"):
        p.unlink(missing_ok=True)


async def _fetch_segment(sess, seg: Segment, base: str, progress: Progress) -> None:
    """Download one segment from ``base`` into ``seg.path``, resuming a partial file from the
    same URL. Raises FetchError after RETRIES failed tries."""
    url = base + seg.job.attempt.name
    part = seg.path.with_name(seg.path.name + ".partial")
    marker = seg.path.with_name(seg.path.name + ".url")
    if seg.path.exists() and seg.path.stat().st_size == seg.length:
        return
    if not (marker.exists() and marker.read_text().strip() == url):
        part.unlink(missing_ok=True)
    marker.write_text(url + "\n")
    ranged = seg.job.attempt.ranges
    err: BaseException | None = None
    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() and ranged else 0
        if have >= seg.length:
            break
        headers = {"Range": f"bytes={seg.start + have}-{seg.end}"} if ranged else {}
        try:
            async with sess.get(url, headers=headers) as resp:
                if resp.status != (206 if ranged else 200):
                    kind = NotServedError if 400 <= resp.status < 500 else FetchError
                    raise kind(f"{url}: HTTP {resp.status} for {headers or 'the whole file'}")
                buf = bytearray()
                with open(part, "ab" if have else "wb") as out:
                    async for block in resp.content.iter_chunked(1 << 16):
                        buf += block
                        progress.add(seg.job, base, len(block))
                        if len(buf) >= CHUNK:
                            await asyncio.to_thread(out.write, bytes(buf))
                            buf.clear()
                    if buf:
                        await asyncio.to_thread(out.write, bytes(buf))
            got = part.stat().st_size
            if got >= seg.length:
                break
            err = FetchError(f"{url}: connection closed after {got:,} of {seg.length:,} bytes")
        except NotServedError:
            raise
        except FetchError as exc:
            err = exc
        except TRANSIENT as exc:
            if _dns_failure(exc):
                raise FetchError(f"{url}: {exc}") from exc
            err = exc
        log.info(
            "segment %s from %s: try %d/%d failed: %s", seg.path.name, _host(base), attempt, RETRIES, err
        )
        await asyncio.sleep(min(2**attempt, 30))
    else:
        raise FetchError(f"{url} bytes {seg.start}-{seg.end}: {err}")
    if part.stat().st_size != seg.length:
        part.unlink(missing_ok=True)
        raise FetchError(f"{url} bytes {seg.start}-{seg.end}: got more bytes than asked for")
    part.replace(seg.path)
    marker.unlink(missing_ok=True)


def _join(job: Job) -> Path:
    """The segments joined into ``<name>`` (sizes checked), segments removed."""
    a = job.attempt
    parts = sorted(job.dest.glob(f"{a.name}.part-*"), key=lambda p: int(p.name.rsplit("-", 2)[1]))
    parts = [p for p in parts if not p.name.endswith((".partial", ".url"))]
    out = job.dest / a.name
    tmp = out.with_name(out.name + ".joining")
    with open(tmp, "wb") as f:
        for p in parts:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, f, CHUNK)
    size = tmp.stat().st_size
    if size != a.size:
        tmp.unlink()
        raise CorruptError(f"{a.name}: joined segments are {size:,} bytes, not {a.size:,}")
    tmp.replace(out)
    _clear_parts(job)
    return out


async def download(
    sess,
    jobs: list[Job],
    connections: int = 8,
    segment_bytes: int | None = None,
    on_done: Callable[[Job], str] | None = None,
) -> list[Job]:
    """Download every job's file; returns the jobs that failed (``job.failed`` says why)."""
    segment_bytes = segment_bytes or SEGMENT_BYTES
    cond = asyncio.Condition()
    busy = 0  # segments in flight + files being joined/unpacked
    pending: list[Segment] = []
    finishing: set[asyncio.Task] = set()

    def start_attempt(job: Job):
        job.pending = _segments(job, segment_bytes)
        job.remaining = len(job.pending)
        job.used = set()
        pending.extend(job.pending)
        pending.sort(key=lambda s: -s.job.attempt.size)

    for job in jobs:
        job.t0 = time.monotonic()
        start_attempt(job)
    total = sum(j.attempt.size for j in jobs)
    progress = Progress(total, len(jobs))

    def next_attempt(job: Job, why: str):
        """Give up on the current attempt; try the next one or fail the job (caller holds cond)."""
        log.warning("%s: %s", job.key, why)
        pending[:] = [s for s in pending if s.job is not job]
        _clear_parts(job)
        job.index += 1
        if job.index < len(job.attempts):
            a = job.attempt
            progress.write(f"  {job.key}: trying again from {', '.join(_host(m) for m in a.mirrors)}")
            start_attempt(job)
            progress.restart(job)
        else:
            job.failed = why
            progress.file_done(job)

    async def finish(job: Job):
        nonlocal busy
        try:
            path = await asyncio.to_thread(_join, job)
            await asyncio.to_thread(job.finish, path)
        except CorruptError as exc:
            async with cond:
                next_attempt(job, str(exc))
        except Exception as exc:  # e.g. the disk is full: report it, don't hang the other workers
            job.failed = f"{type(exc).__name__}: {exc}"
            progress.file_done(job)
        else:
            job.done = True
            progress.file_done(job)
            if on_done:
                progress.write(on_done(job))
        finally:
            async with cond:
                busy -= 1
                cond.notify_all()

    def needed(base: str) -> bool:
        """Whether any unfinished file may still be served by ``base`` (now or on a retry)."""
        live = [j for j in jobs if not j.done and not j.failed]
        return any(base in a.mirrors for j in live for a in j.attempts[j.index :])

    def take(base: str) -> Segment | None:
        for i, s in enumerate(pending):
            if base in s.job.attempt.mirrors and base not in s.tried:
                return pending.pop(i)
        return None

    async def worker(base: str):
        nonlocal busy
        while True:
            async with cond:
                while (seg := take(base)) is None:
                    if not needed(base):  # no file left that this mirror could still serve
                        return
                    await cond.wait()
                busy += 1
                index = seg.job.index
            try:
                await _fetch_segment(sess, seg, base, progress)
                ok, why = True, ""
            except (FetchError, *TRANSIENT) as exc:
                ok, why = False, str(exc)
            async with cond:
                busy -= 1
                job = seg.job
                if job.index != index or job.failed:  # the attempt was abandoned meanwhile
                    if ok:
                        seg_path_of_old = job.dest.glob(
                            f"{job.attempts[index].name}.part-{seg.start}-{seg.end}*"
                        )
                        for p in seg_path_of_old:
                            p.unlink(missing_ok=True)
                elif ok:
                    job.used.add(base)
                    job.remaining -= 1
                    if job.remaining == 0:
                        busy += 1
                        t = asyncio.create_task(finish(job))
                        finishing.add(t)
                        t.add_done_callback(finishing.discard)
                else:
                    seg.tried.add(base)
                    if set(job.attempt.mirrors) - seg.tried:
                        pending.insert(0, seg)
                    else:
                        next_attempt(job, why)
                cond.notify_all()

    mirrors = list(dict.fromkeys(m for j in jobs for a in j.attempts for m in a.mirrors))
    try:
        await asyncio.gather(*(worker(m) for m in mirrors for _ in range(connections)))
        while finishing:
            await asyncio.gather(*list(finishing))
    finally:
        progress.close()
    for job in jobs:  # anything left unfinished (e.g. no mirror could take it)
        if not job.done and not job.failed:
            job.failed = "not completed"
    return [j for j in jobs if j.failed]
