"""Pull tool-internal stage timings out of logs.

Each parser takes the full log text and returns a flat dict of
``<stage>_s`` floats (plus anything else useful). Parsers must never raise on
unexpected text: a missing figure is simply absent. The wall-clock time
measured by the runner is always the primary number; these let us split it
into predict / solve / I/O / beam where the tool reports that.

The hyperdrive and OSKAR parsers are deliberately generic for now. They
should be tightened against logs captured in the smoke test (add them to
``tests/fixtures/``).
"""

from __future__ import annotations

import json
import re

_HMS = re.compile(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")
_UNIT = {
    "ms": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "mins": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
}


def hms_to_s(text: str) -> float | None:
    """'00:01:02.5' or '01:02' -> seconds."""
    m = _HMS.match(text.strip())
    if not m:
        return None
    h = int(m.group(1) or 0)
    return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))


# WSClean >= 3.8 ends with a table of its stages (lines prefixed by a timestamp with -log-time):
#   Job timings of the whole run (wall time 350.030 s):
#     job type        jobs   wall (s)  total run (s)  longest (s)
#     deconvolution      3    220.863        220.863      127.078
_WSC_HEAD = re.compile(r"Job timings of the whole run \(wall time\s*([\d.]+)\s*s\)")
_WSC_ROW = re.compile(r"^\s*([a-z][a-z ]*?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
_WSC_STAMP = re.compile(r"^\s*\d{4}-\w{3}-\d{1,2} [\d:.]+\s?")


def parse_wsclean(text: str) -> dict:
    """Stage wall times (``<stage>_s``, e.g. ``deconvolution_s``, ``invert_s``) and
    ``total_s`` from WSClean's job-timings table; older WSClean's one-line summary
    otherwise."""
    out: dict = {}
    heads = list(_WSC_HEAD.finditer(text))
    if heads:
        out["total_s"] = float(heads[-1].group(1))
        for line in text[heads[-1].end() :].splitlines()[1:]:
            line = _WSC_STAMP.sub("", line)
            if "job type" in line:
                continue  # the column headings
            m = _WSC_ROW.match(line)
            if not m:
                break  # end of the table
            name = m.group(1).strip().replace(" ", "_")
            out[f"{name}_s"] = float(m.group(3))  # wall: time in which a job of this type ran
            out[f"{name}_jobs"] = int(m.group(2))
        return out
    m = re.findall(r"Inversion:\s*([\d:.]+),\s*prediction:\s*([\d:.]+),\s*deconvolution:\s*([\d:.]+)", text)
    if m:
        inv, pred, dec = m[-1]
        for k, v in (("inversion_s", inv), ("prediction_s", pred), ("deconvolution_s", dec)):
            s = hms_to_s(v)
            if s is not None:
                out[k] = s
    return out


def parse_dp3(text: str) -> dict:
    out = {}
    m = re.findall(r"Total (?:NDPPP|DP3) time\s+([\d.]+)\s+real", text)
    if not m:
        return out
    total = float(m[-1])
    out["total_s"] = total
    # "Iterations taken: [51]" (one per solution interval; maxiter + 1 means it didn't converge)
    its = [
        int(x)
        for grp in re.findall(r"Iterations taken:\s*\[([\d,\s]*)\]", text)
        for x in re.findall(r"\d+", grp)
    ]
    if its:
        out["iterations_max"] = max(its)
        out["iterations_mean"] = sum(its) / len(its)
    # GainCal: "Converged: 1, stalled: 0, non converged: 0, failed: 0" and
    # "Iters converged: 37, stalled: 0, non converged: 0, failed: 0" (mean per state)
    conv = re.search(r"Converged: (\d+), stalled: (\d+), non converged: (\d+), failed: (\d+)", text)
    iters = re.search(r"Iters converged: (\d+), stalled: (\d+), non converged: (\d+), failed: (\d+)", text)
    if conv and iters:
        n = [int(x) for x in conv.groups()]
        it = [int(x) for x in iters.groups()]
        out["solves_converged"], out["solves_not_converged"] = n[0], n[2] + n[3]
        if sum(n):
            out["iterations_mean"] = sum(a * b for a, b in zip(n, it, strict=True)) / sum(n)
            out["iterations_max"] = max(b for a, b in zip(n, it, strict=True) if a)
    # Step breakdown printed after the total: "  57.5% DDECal dp3.ddecal" etc.
    tail = text[text.rfind("Total ") :]
    for pct, step in re.findall(r"^\s*([\d.]+)\s*%\s+([A-Za-z][\w.]*)", tail, flags=re.M):
        key = re.sub(r"\W+", "_", step.lower()).strip("_")
        out[f"step_{key}_s"] = out.get(f"step_{key}_s", 0.0) + float(pct) / 100 * total
    return out


_GENERIC = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 _/()-]{2,60}?)\s*(?:took|in|completed in|time:|:)\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>ms|s|sec|secs|seconds|min|mins|minutes)\b",
    flags=re.I,
)


def parse_generic(text: str) -> dict:
    """Collect '<label> took/in N s' style figures. Labels are normalised; the last value wins."""
    out = {}
    for m in _GENERIC.finditer(text):
        label = re.sub(r"\W+", "_", m.group("label").strip().lower()).strip("_")
        if not label or label in {"in", "took"}:
            continue
        out[f"{label}_s"] = float(m.group("val")) * _UNIT[m.group("unit").lower()]
    return out


def parse_hyperdrive(text: str) -> dict:
    out = parse_generic(text)
    # Iteration counts if reported ("converged in N iterations" / "N iterations").
    it = re.findall(r"(\d+)\s+iterations", text)
    if it:
        out["iterations_max"] = max(int(x) for x in it)
    return out


def parse_json_last(text: str) -> dict:
    """Kernel scripts print a JSON object of timings on their last JSON line."""
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            return {k: v for k, v in d.items() if isinstance(v, (int, float))}
    return {}


PARSERS = {
    "none": lambda text: {},
    "wsclean": parse_wsclean,
    "dp3": parse_dp3,
    "hyperdrive": parse_hyperdrive,
    "oskar": parse_generic,
    "generic": parse_generic,
    "json": parse_json_last,
}


def parse(name: str, text: str) -> dict:
    try:
        return PARSERS.get(name, PARSERS["generic"])(text)
    except Exception:  # noqa: BLE001 - a parser bug must never lose a measurement
        return {}
