from __future__ import annotations

import gzip
import http.server
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from sksgpu import trecs
from sksgpu.skymodel import add_faint, angular_separation_deg, completeness_flux, flux_at, synthetic

from .conftest import needs_array

README = """\
VII/282       T-RECS (Bonaldi+, 2019)
================================================================================
File Summary:
--------------------------------------------------------------------------------
 FileName      Lrecl  Records   Explanations
--------------------------------------------------------------------------------
ReadMe            80        .   This file
agn.dat           20        3  *AGN catalogue
sfg.dat           20        2   Star-forming galaxies
extra.dat         10        1   Something else
--------------------------------------------------------------------------------

Byte-by-byte Description of file: agn.dat
--------------------------------------------------------------------------------
   Bytes Format Units   Label     Explanations
--------------------------------------------------------------------------------
   1-  9  F9.4  mJy     I150      Flux density at 150 MHz
  11- 20  F10.4 mJy     I1400     Flux density at 1.4 GHz
--------------------------------------------------------------------------------
"""
AGN = b"".join(f"{i:<20d}\n".encode() for i in range(3))  # 3 x (20 + 1) bytes
SFG = b"".join(f"{i:<20d}\n".encode() for i in range(2))


SFG_GZ = gzip.compress(SFG, mtime=0)


class Handler(http.server.BaseHTTPRequestHandler):
    """Serves ReadMe, agn.dat (with Range support) and sfg.dat only gzipped under
    /VII/282/; a mirror under /m2/ without sfg.dat; /down/ answers 503."""

    files = {
        "/VII/282/ReadMe": README.encode(),
        "/VII/282/agn.dat": AGN,
        "/VII/282/sfg.dat.gz": gzip.compress(SFG),
        "/m2/ReadMe": README.encode(),
        "/m2/agn.dat": AGN,
        # A mirror whose sfg.dat.gz is cut short (served complete as far as HTTP goes).
        "/bad/ReadMe": README.encode(),
        "/bad/agn.dat": AGN,
        "/bad/sfg.dat.gz": gzip.compress(SFG)[:-12],
        # Sends half of agn.dat on the first request, then closes the connection.
        "/flaky/agn.dat": AGN,
        "/flaky/ReadMe": README.encode(),
        # Ignores Range: always the whole file.
        "/norange/ReadMe": README.encode(),
        "/norange/agn.dat": AGN,
        # Same-size copies of sfg.dat.gz, one with a damaged byte in the middle.
        "/good/ReadMe": README.encode(),
        "/good/sfg.dat.gz": SFG_GZ,
        "/evil/ReadMe": README.encode(),
        "/evil/sfg.dat.gz": SFG_GZ[: len(SFG_GZ) // 2]
        + bytes([SFG_GZ[len(SFG_GZ) // 2] ^ 0xFF])
        + SFG_GZ[len(SFG_GZ) // 2 + 1 :],
    }
    requests: list[str] = []
    flaky_served = False
    delay: dict[str, float] = {}

    def do_GET(self):  # noqa: N802
        Handler.requests.append(self.path)
        if self.path.startswith("/down/"):
            self.send_error(503)
            return
        body = self.files.get(self.path)
        if body is None:
            self.send_error(404)
            return
        start, end = 0, len(body) - 1
        rng = self.headers.get("Range")
        if Handler.delay.get(self.path.split("/")[1]):
            time.sleep(Handler.delay[self.path.split("/")[1]])
        if rng and not self.path.startswith("/norange/"):
            a, _, b = rng.split("=")[1].partition("-")
            start, end = int(a), min(int(b), end) if b else end
            if start > end:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        if self.path.startswith("/flaky/") and not Handler.flaky_served and end - start > 8:
            Handler.flaky_served = True
            self.wfile.write(body[start : start + (end - start + 1) // 2])
            return
        self.wfile.write(body[start : end + 1])

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    Handler.requests = []
    Handler.flaky_served = False
    yield f"http://127.0.0.1:{httpd.server_address[1]}/VII/282/"
    httpd.shutdown()


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(trecs.time, "sleep", lambda s: None)


def test_readme_parsing():
    files = trecs.parse_file_summary(README)
    assert [f.name for f in files] == ["agn.dat", "sfg.dat", "extra.dat"]
    assert files[0].expected_bytes == 63 and files[2].explanation == "Something else"
    assert files[0].explanation == "AGN catalogue"  # the leading "*" is dropped
    assert trecs.readme_columns(README, "agn.dat") == ["I150", "I1400"]
    assert [f.name for f in trecs.choose_files(files, None)] == ["agn.dat", "sfg.dat"]
    assert [f.name for f in trecs.choose_files(files, ["extra*"])] == ["extra.dat"]
    with pytest.raises(ValueError, match="nope"):
        trecs.choose_files(files, ["nope.dat"])


def test_fetch_downloads_checks_and_records(server, tmp_path, no_sleep):
    listing = trecs.fetch(tmp_path, server, list_only=True, tier=None)
    assert listing["chosen"] == ["agn.dat", "sfg.dat"] and not (tmp_path / "agn.dat").exists()
    # A partial agn.dat is resumed with a Range request.
    (tmp_path / "agn.dat.partial").write_bytes(AGN[:10])
    record = trecs.fetch(tmp_path, server, tier=None)
    assert (tmp_path / "agn.dat").read_bytes() == AGN
    assert (tmp_path / "sfg.dat").read_bytes() == SFG  # fetched as .gz, unpacked
    assert not (tmp_path / "sfg.dat.gz").exists() and not (tmp_path / "agn.dat.partial").exists()
    source = json.loads((tmp_path / "SOURCE.json").read_text())
    assert source == record and set(source["files"]) == {"agn.dat", "sfg.dat"}
    assert source["files"]["agn.dat"]["bytes"] == 63 and len(source["files"]["agn.dat"]["sha256"]) == 64
    # Already complete: not downloaded again.
    Handler.requests = []
    trecs.fetch(tmp_path, server, ["agn.dat"], tier=None)
    assert Handler.requests == ["/VII/282/ReadMe"]


def _trecs_table(n=2000, side=2.0, seed=3):
    from astropy.table import Table

    rng = np.random.default_rng(seed)
    s150 = 1e-3 * (1 - rng.uniform(0, 1, n)) ** (-1 / 1.5)  # mJy: 1 uJy upwards
    return Table(
        {
            "ID_cont": np.arange(n),
            "I150": s150,
            "I325": s150 * (325 / 150) ** -0.7,
            "I1400": s150 * (1400 / 150) ** -0.7,
            "P150": s150 * 0.01,
            "x_coord": rng.uniform(-side / 2, side / 2, n),
            "y_coord": rng.uniform(-side / 2, side / 2, n),
            "bmaj": rng.uniform(0, 3, n),
            "bmin": rng.uniform(0, 1, n),
            "PA": rng.uniform(0, 180, n),
        }
    )


def test_flux_columns_and_skymodel():
    assert trecs.flux_columns(["I150", "I1400", "P150", "I20T", "x_coord"]) == {
        150e6: "I150",
        1400e6: "I1400",
        20e12: "I20T",
    }
    t = _trecs_table(50)
    sky = trecs.to_skymodel(t, {})
    assert np.allclose(sky.alpha, -0.7) and np.allclose(sky.ref_freq_hz, 150e6)
    assert np.allclose(sky.flux_jy, np.asarray(t["I150"]) * 1e-3)
    assert np.allclose(sky.ra_deg, t["x_coord"]) and np.allclose(sky.major_arcsec, t["bmaj"])
    # Extrapolated below T-RECS's lowest frequency with the fitted index.
    assert np.allclose(flux_at(sky, 75e6), sky.flux_jy * 2**0.7)


def test_read_fits_and_cds_formats(tmp_path):
    t = _trecs_table(20)
    t.write(tmp_path / "cat.fits")
    assert len(trecs.read_table(tmp_path / "cat.fits")) == 20
    t["I150", "I325", "x_coord", "y_coord"].write(tmp_path / "cat.dat", format="ascii.mrt")
    back = trecs.read_table(tmp_path / "cat.dat")
    assert len(back) == 20 and np.allclose(back["I150"], t["I150"], rtol=1e-3)


def test_place_tiles_the_patch_over_the_field():
    sky = trecs.to_skymodel(_trecs_table(4000, side=2.0), {})
    placed = trecs.place(sky, 2.0, ra0=0.0, dec0=-27.0, radius_deg=5.0)
    sep = angular_separation_deg(placed.ra_deg, placed.dec_deg, 0.0, -27.0)
    assert sep.max() <= 5.0 + 0.1
    # The source density (per deg^2 of tangent plane) is kept: ~1000 / deg^2.
    density = len(placed) / (np.pi * 5.0**2)
    assert 850 < density < 1100
    assert len(placed) > 10 * len(sky) / 2  # many tiles
    assert len(set(placed.name)) == len(placed)


def test_completeness_flux_finds_the_turnover():
    rng = np.random.default_rng(1)
    s = 0.005 * (1 - rng.uniform(0, 1, 200_000)) ** (-1 / 1.5)  # N(>S) ~ S^-1.5 from 5 mJy
    keep = rng.uniform(0, 1, len(s)) < np.clip((s / 0.05) ** 4, 0, 1)  # incomplete below 50 mJy
    s_c = completeness_flux(s[keep])
    assert 0.035 < s_c < 0.07
    assert completeness_flux(s[:50]) is None  # too few to tell


def test_add_faint_no_double_counting_and_budget():
    bright = synthetic(3000, 0.0, -27.0, 5.0, seed=2)  # 0.05-50 Jy power law
    faint_sky = trecs.place(trecs.to_skymodel(_trecs_table(20000, side=2.0), {}), 2.0, 0.0, -27.0, 5.0)
    merged, meta = add_faint(bright, faint_sky, budget=6000, freq_hz=200e6, completeness_jy=0.1)
    s_m = flux_at(merged, 200e6)
    n_cat = meta["catalogue_kept"]
    assert meta["completeness_jy"] == 0.1 and len(merged) == 6000 == meta["merged_components"]
    assert np.all(s_m[:n_cat] >= 0.1) and np.all(s_m[n_cat:] < 0.1)  # catalogue above, T-RECS below
    assert meta["floor_jy"] == pytest.approx(s_m[n_cat:].min())
    assert meta["faint_added"] == 6000 - n_cat
    # An explicit floor stops earlier than the budget.
    m2, meta2 = add_faint(bright, faint_sky, budget=10**6, freq_hz=200e6, completeness_jy=0.1, floor_jy=0.01)
    assert np.all(flux_at(m2, 200e6)[meta2["catalogue_kept"] :] >= 0.01)
    # Estimated S_c when not given (the synthetic catalogue is complete to its 50 mJy minimum).
    _, meta3 = add_faint(bright, faint_sky, budget=5000, freq_hz=200e6)
    assert meta3["completeness_jy"] == meta3["completeness_jy_estimated"] > 0.03


@needs_array
def test_sky_command_with_trecs(cfg, env_dirs, tmp_path):
    from sksgpu.cli import cmd_sky

    tdir = tmp_path / "trecs"
    tdir.mkdir()
    _trecs_table(5000, side=4.0).write(tdir / "trecs_cont.fits")
    c = cfg.with_overrides({"skymodel": {"trecs": {"dir": str(tdir)}}})
    c = c.with_overrides({"tools": {"storage": {"archive": str(env_dirs["scratch"] / "sksgpu")}}})
    import argparse

    assert cmd_sky(c, argparse.Namespace(tier="S", sky="trecs")) == 0
    out = Path(c.storage["archive"]) / "skymodels"
    meta = json.loads((out / "skymodel_meta.json").read_text())
    assert meta["sky_source"] == "trecs" and meta["trecs_components"] == 5000
    # The smoke tier simulates exactly its calibration model (the brightest 10).
    assert (out / "sim.osm").exists() and meta["n_sim"] == 10


def test_fetch_falls_back_across_mirrors(server, tmp_path, no_sleep):
    root = server.removesuffix("VII/282/")
    down, m2, cds = root + "down/", root + "m2/", server
    # The first mirror is down; the second has the ReadMe and agn.dat but not
    # sfg.dat, which comes from the third.
    record = trecs.fetch(tmp_path, [down, m2, cds], tier=None)
    assert record["url"] == m2
    # agn.dat is on both working mirrors (segments may come from either); sfg.dat only on one.
    assert set(record["files"]["agn.dat"]["from"]) <= {m2 + "agn.dat", cds + "agn.dat"}
    assert record["files"]["sfg.dat"]["from"] == [cds + "sfg.dat.gz"]
    assert (tmp_path / "sfg.dat").read_bytes() == SFG
    with pytest.raises(RuntimeError, match="no mirror served"):
        trecs.fetch(tmp_path / "x", [down], tier=None)


def test_fetch_from_a_local_copy(tmp_path, no_sleep):
    copy = tmp_path / "copy"
    copy.mkdir()
    (copy / "ReadMe").write_text(README)
    (copy / "agn.dat").write_bytes(AGN)
    (copy / "sfg.dat.gz").write_bytes(gzip.compress(SFG))
    record = trecs.fetch(tmp_path / "out", [str(copy)], tier=None)
    assert record["url"].startswith("file://")
    assert (tmp_path / "out" / "agn.dat").read_bytes() == AGN
    assert (tmp_path / "out" / "sfg.dat").read_bytes() == SFG


def test_cli_mirror_order(cfg, tmp_path, monkeypatch):
    from sksgpu import cli

    seen = {}
    monkeypatch.setattr(
        trecs, "fetch", lambda dest, mirrors, files, list_only, **kw: seen.update(mirrors=mirrors)
    )
    monkeypatch.setenv("SKSGPU_TRECS_URL", "https://env.example/a/ https://env.example/b/")
    args = cli.build_parser().parse_args(["trecs", "fetch", "--dest", str(tmp_path), "--url", "/local/copy"])
    assert cli.cmd_trecs(cfg, args) == 0
    assert seen["mirrors"][:3] == ["/local/copy", "https://env.example/a/", "https://env.example/b/"]
    assert seen["mirrors"][3:] == cfg.skymodel["trecs"]["mirrors"]


# A CDS-style release with tiers: one byte-by-byte description per pattern,
# fluxes in mJy, xcoord/ycoord, Size and (for SFGs) ellipticities.
TIER_README = """\
File Summary:
--------------------------------------------------------------------------------
 FileName       Lrecl  Records   Explanations
--------------------------------------------------------------------------------
ReadMe             80        .   This file
agnsdeep.dat       50        2   AGN deep catalog
agnswide.dat       50        4   AGN wide catalog
sfgswide1.dat      60        4   SFG wide catalog
sfgswide2.dat      60        2   SFG wide catalog
fits/*              .        .   fits version of the catalogs
--------------------------------------------------------------------------------

Byte-by-byte Description of file: agns*.dat
--------------------------------------------------------------------------------
   Bytes Format Units   Label     Explanations
--------------------------------------------------------------------------------
   1- 10  E10.4 mJy     I150      Flux density at 150 MHz
  11- 20  E10.4 mJy     I1400     Flux density at 1.4 GHz
  21- 30  F10.5 deg     xcoord    x offset
  31- 40  F10.5 deg     ycoord    y offset
  41- 50  F10.3 arcsec  Size      Size
--------------------------------------------------------------------------------

Byte-by-byte Description of file: sfgswide*.dat
--------------------------------------------------------------------------------
   Bytes Format Units   Label     Explanations
--------------------------------------------------------------------------------
   1- 10  E10.4 mJy     I150      Flux density at 150 MHz
  11- 20  E10.4 mJy     I1400     Flux density at 1.4 GHz
  21- 30  F10.5 deg     xcoord    x offset
  31- 40  F10.5 deg     ycoord    y offset
  41- 50  F10.3 arcsec  Size      Size
  51- 55  F5.2  ---     e1        ellipticity 1
  56- 60  F5.2  ---     e2        ellipticity 2
--------------------------------------------------------------------------------
"""


def _row(i150, i1400, x, y, size, e=None):
    line = f"{i150:10.4e}{i1400:10.4e}{x:10.5f}{y:10.5f}{size:10.3f}"
    if e is not None:
        line += f"{e[0]:5.2f}{e[1]:5.2f}"
    return line.rstrip() + "\n"  # CDS files may have trailing blanks trimmed


def test_tiers_layout_and_prepare(tmp_path):
    from astropy.table import Table

    assert trecs.readme_columns(TIER_README, "sfgswide2.dat")[-2:] == ["e1", "e2"]
    assert trecs.readme_layout(TIER_README, "agnswide.dat")[0] == ("I150", 1, 10)
    files = trecs.parse_file_summary(TIER_README)
    assert [f.name for f in trecs.choose_files(files, None, "wide")] == [
        "agnswide.dat",
        "sfgswide1.dat",
        "sfgswide2.dat",
    ]
    assert [f.name for f in trecs.choose_files(files, None, "deep")] == ["agnsdeep.dat"]
    with pytest.raises(ValueError, match="medium"):
        trecs.choose_files(files, None, "medium")
    (tmp_path / "ReadMe").write_text(TIER_README)
    (tmp_path / "agnsdeep.dat").write_text(_row(9.0, 1.0, 0, 0, 1) * 2)
    (tmp_path / "agnswide.dat").write_text(
        _row(5.0, 1.0, 0.1, 0.2, 3.0)
        + _row(0.01, 0.002, 0.3, 0.4, 1.0)
        + _row(0.5, 0.1, -0.1, 0.0, 2.0)
        + "\n"
    )
    (tmp_path / "sfgswide1.dat").write_text(
        _row(2.0, 0.5, 0.0, 0.1, 4.0, (0.2, 0.0))
        + _row(0.05, 0.01, 0, 0, 1.0, (0, 0))
        + _row(0.2, 0.05, 1, 1, 1.0, (0, 0.5))
    )
    (tmp_path / "sfgswide2.dat").write_text(_row(1.0, 0.2, -1.0, -1.0, 2.0, (0.0, 0.0)))
    out = trecs.prepare(tmp_path, "wide", min_flux_mjy=0.1)
    t = Table.read(out)
    # Only the wide tier, only sources >= 0.1 mJy at 150 MHz (the blank line is skipped).
    assert len(t) == 5 and set(t["pop"]) == {"agn", "sfg"} and np.all(t["I150"] >= 0.1)
    meta = json.loads((tmp_path / "prepared_wide.json").read_text())
    assert meta["rows"] == {"agnswide.dat": 2, "sfgswide1.dat": 2, "sfgswide2.dat": 1}
    # The loader reads the prepared file; the deep tier is never mixed in.
    sky, side, lmeta = trecs.load({"dir": str(tmp_path), "tier": "wide"})
    assert (
        len(sky) == 5
        and lmeta["trecs_tier"] == "wide"
        and list(lmeta["trecs_files"]) == ["prepared_wide.fits"]
    )
    assert np.allclose(sorted(sky.flux_jy * 1e3), sorted([5.0, 0.5, 2.0, 0.2, 1.0]))
    # Ellipticity |e| = 0.2 -> b/a = 0.8/1.2; |e| = 0.5 at e2 > 0 -> PA 45 deg.
    i = int(np.argmin(np.abs(sky.flux_jy - 2.0e-3)))
    assert sky.major_arcsec[i] == pytest.approx(4.0) and sky.minor_arcsec[i] == pytest.approx(4.0 * 0.8 / 1.2)
    j = int(np.argmin(np.abs(sky.flux_jy - 0.2e-3)))
    assert sky.pa_deg[j] == pytest.approx(45.0) and sky.minor_arcsec[j] == pytest.approx(1.0 / 3.0)


def test_unresolvable_host_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def fake_request(url, start=0):
        calls.append(url)
        raise trecs.urllib.error.URLError(trecs.socket.gaierror(-2, "Name or service not known"))

    monkeypatch.setattr(trecs, "_request", fake_request)
    monkeypatch.setattr(trecs.time, "sleep", lambda s: pytest.fail("slept before giving up on a DNS failure"))
    with pytest.raises(trecs.urllib.error.URLError):
        trecs.download("https://nowhere.invalid/x.dat", tmp_path / "x.dat")
    assert len(calls) == 1


def test_short_transfer_is_resumed_not_kept(server, tmp_path, no_sleep):
    url = server.removesuffix("VII/282/") + "flaky/agn.dat"
    got = trecs.download(url, tmp_path / "agn.dat")
    assert got.read_bytes() == AGN
    assert Handler.requests == ["/flaky/agn.dat", "/flaky/agn.dat"]  # the second one resumed
    assert not list(tmp_path.glob("*.partial*"))


def test_partial_from_another_source_is_not_resumed(server, tmp_path, no_sleep):
    (tmp_path / "agn.dat.partial").write_bytes(b"bytes from some other mirror")
    got = trecs.download(server + "agn.dat", tmp_path / "agn.dat")
    assert got.read_bytes() == AGN


def test_damaged_gzip_falls_back_to_another_mirror(server, tmp_path, no_sleep):
    bad = server.removesuffix("VII/282/") + "bad/"
    record = trecs.fetch(tmp_path, [bad, server], tier=None)
    assert record["files"]["sfg.dat"]["from"] == [server + "sfg.dat.gz"]
    assert (tmp_path / "sfg.dat").read_bytes() == SFG
    # Whichever copy was tried first, the damaged one leaves nothing behind.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ReadMe", "SOURCE.json", "agn.dat", "sfg.dat"]


# --- parallel, segmented downloads (sksgpu.fetcher) ---------------------------
@pytest.fixture
def small_segments(monkeypatch):
    from sksgpu import fetcher

    monkeypatch.setattr(fetcher, "SEGMENT_BYTES", 16)
    monkeypatch.setattr(fetcher.asyncio, "sleep", _no_async_sleep)
    return fetcher


async def _no_async_sleep(s, *a, **k):
    return None


def _root(server):
    return server.removesuffix("VII/282/")


def test_find_mirrors_tries_paths_and_drops_unknown_hosts(server):
    import asyncio

    from sksgpu import fetcher

    host = _root(server).removeprefix("http://").rstrip("/")

    async def go():
        async with fetcher.session(4, trust_env=False) as sess:
            return await fetcher.find_mirrors(
                sess,
                [],
                [host, "no-such-host.invalid"],
                ["/nowhere/", "/m2/"],
                "ReadMe",
                accept=lambda t: bool(trecs.parse_file_summary(t)),
            )

    found = asyncio.run(go())
    assert [b for b, _ in found] == [_root(server) + "m2/"]


def test_segments_come_from_several_mirrors(server, tmp_path, small_segments):
    m2 = _root(server) + "m2/"
    record = trecs.fetch(tmp_path, [server, m2], ["agn.dat"], connections=2, use_mirrors=2)
    assert (tmp_path / "agn.dat").read_bytes() == AGN
    assert sorted(record["files"]["agn.dat"]["from"]) == sorted([server + "agn.dat", m2 + "agn.dat"])
    ranged = [p for p in Handler.requests if p.endswith("agn.dat")]
    assert len(ranged) >= 4 + 2  # 4 segments, plus each mirror's size lookup
    assert not [p for p in tmp_path.iterdir() if ".part" in p.name]


def test_dropped_segment_is_resumed(server, tmp_path, small_segments):
    trecs.fetch(tmp_path, _root(server) + "flaky/", ["agn.dat"], connections=1)
    assert (tmp_path / "agn.dat").read_bytes() == AGN


def test_server_without_ranges_sends_whole_file(server, tmp_path, small_segments):
    trecs.fetch(tmp_path, _root(server) + "norange/", ["agn.dat"], connections=2)
    assert (tmp_path / "agn.dat").read_bytes() == AGN
    assert Handler.requests.count("/norange/agn.dat") == 2  # size lookup, then one download


def test_differing_copies_end_with_the_right_file(server, tmp_path, small_segments):
    evil, good = _root(server) + "evil/", _root(server) + "good/"
    trecs.fetch(tmp_path, [evil, good], ["sfg.dat"], connections=1, use_mirrors=2)
    assert (tmp_path / "sfg.dat").read_bytes() == SFG
    assert not [p for p in tmp_path.iterdir() if ".part" in p.name or p.suffix == ".gz"]


def test_a_file_no_mirror_serves_intact_is_reported(server, tmp_path, small_segments):
    with pytest.raises(RuntimeError, match="did not download"):
        trecs.fetch(tmp_path, [_root(server) + "evil/"], ["sfg.dat"], connections=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ReadMe"]
