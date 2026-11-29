"""Build AA2 (+ substation) telescope models and write them in OSKAR's format.

Station positions and rotations come from ska-ost-array-config (``LowSubArray``),
and element layouts from its copy of ska-low-tmdata (``LowStation``). Substation
centres come from the package's official 12 m / 18 m substation templates; we
add the part the package doesn't do, which is assigning each station's elements
to its substations, so OSKAR (and later EveryBeam / hyperdrive, through the MS
PHASED_ARRAY table) can beamform each substation from its own elements.

The pure-numpy parts (element partitioning, rotation, OSKAR writers) don't need
ska-ost-array-config, so they are unit-tested on their own.
"""

from __future__ import annotations

import fnmatch
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LOW_STATION_DIAMETER_M = 38.0
SUBSTATION_TEMPLATES = {
    # template name: (substations per station, substation diameter [m])
    "LOW_SUBSTATION_18M": (4, 18.0),
    "LOW_SUBSTATION_12M": (9, 12.0),
}


@dataclass
class Station:
    """One OSKAR station: a full station or a substation."""

    name: str
    parent: str
    enu_m: list[float]  # station centre, ENU relative to the array reference [m]
    rotation_deg: float  # SKA-Low station rotation (as given by ska-ost-array-config)
    elements_enu_m: np.ndarray = field(repr=False)  # (N, 3) relative to `enu_m`
    element_ids: list[int] = field(default_factory=list)  # index in the parent station
    eep_ids: list[int] = field(default_factory=list)  # EEP index (ska-low-tmdata), if known
    layout_source: str = ""  # "tmdata:<station>" or "template:<station>"
    is_substation: bool = False

    @property
    def n_elements(self) -> int:
        return int(len(self.elements_enu_m))

    def to_json(self) -> dict:
        d = asdict(self)
        d["elements_enu_m"] = np.asarray(self.elements_enu_m).round(4).tolist()
        d["n_elements"] = self.n_elements
        return d


@dataclass
class ArrayModel:
    name: str
    location_itrf_m: list[float]  # array reference position (geocentric)
    stations: list[Station]

    @property
    def n_station(self) -> int:
        return len(self.stations)

    @property
    def n_baseline(self) -> int:
        """Cross-correlation baselines (no autos)."""
        n = self.n_station
        return n * (n - 1) // 2

    def summary(self) -> dict:
        n_el = [s.n_elements for s in self.stations]
        return {
            "name": self.name,
            "n_station": self.n_station,
            "n_baseline": self.n_baseline,
            "n_substation": sum(s.is_substation for s in self.stations),
            "elements_min": int(min(n_el)) if n_el else 0,
            "elements_max": int(max(n_el)) if n_el else 0,
            "elements_total": int(sum(n_el)),
        }

    def save_json(self, path: Path) -> None:
        payload = {
            "name": self.name,
            "location_itrf_m": self.location_itrf_m,
            "summary": self.summary(),
            "stations": [s.to_json() for s in self.stations],
        }
        Path(path).write_text(json.dumps(payload, indent=1))

    @classmethod
    def load_json(cls, path: Path) -> ArrayModel:
        d = json.loads(Path(path).read_text())
        stations = []
        for s in d["stations"]:
            s = dict(s)
            s.pop("n_elements", None)
            s["elements_enu_m"] = np.asarray(s["elements_enu_m"], dtype=float)
            stations.append(Station(**s))
        return cls(name=d["name"], location_itrf_m=d["location_itrf_m"], stations=stations)


# ---------------------------------------------------------------------------
# Pure geometry (no ska-ost-array-config needed)
# ---------------------------------------------------------------------------
def rotate_xy(xyz: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate (N, 2|3) coordinates counter-clockwise (east towards north) by ``angle_deg``."""
    xyz = np.array(xyz, dtype=float, copy=True)
    t = np.deg2rad(angle_deg)
    x, y = xyz[:, 0].copy(), xyz[:, 1].copy()
    xyz[:, 0] = x * np.cos(t) - y * np.sin(t)
    xyz[:, 1] = x * np.sin(t) + y * np.cos(t)
    return xyz


def partition_elements(
    elements_xy: np.ndarray,
    centres_xy: np.ndarray,
    diameter_m: float,
    assignment: str = "nearest",
) -> list[np.ndarray]:
    """Assign station elements to substations.

    Args:
        elements_xy: (N, 2+) element positions relative to the station centre.
        centres_xy: (M, 2+) substation centres relative to the station centre.
        diameter_m: substation diameter (used by ``radius``).
        assignment: ``nearest`` gives every element to its nearest centre (an
            exclusive partition, as when each antenna feeds one substation
            beamformer). ``radius`` takes every element within ``diameter/2``
            of each centre, so substations may overlap and some elements may be
            unused.

    Returns:
        A list of M integer index arrays into ``elements_xy``.
    """
    el = np.asarray(elements_xy, dtype=float)[:, :2]
    cen = np.asarray(centres_xy, dtype=float)[:, :2]
    dist = np.hypot(el[:, None, 0] - cen[None, :, 0], el[:, None, 1] - cen[None, :, 1])
    if assignment == "nearest":
        owner = np.argmin(dist, axis=1)
        groups = [np.flatnonzero(owner == j) for j in range(len(cen))]
    elif assignment == "radius":
        groups = [np.flatnonzero(dist[:, j] <= diameter_m / 2) for j in range(len(cen))]
    else:
        raise ValueError(f"unknown substation assignment {assignment!r} (nearest | radius)")
    empty = [j for j, g in enumerate(groups) if len(g) == 0]
    if empty:
        raise ValueError(f"substation(s) {empty} have no elements; check the template/assignment")
    return groups


def substation_centres(template: str, rotation_deg: float) -> np.ndarray:
    """Substation centres relative to the station centre, from ska-ost-array-config's templates."""
    from ska_ost_array_config import substations as sub

    origin = np.zeros(3)
    if template == "LOW_SUBSTATION_18M":
        return sub.station_to_substations_18m(origin, LOW_STATION_DIAMETER_M, rotation_deg)
    if template == "LOW_SUBSTATION_12M":
        return sub.station_to_substations_12m(origin, LOW_STATION_DIAMETER_M, rotation_deg)
    raise ValueError(f"unknown substation template {template!r}")


def matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def split_station(
    station: Station, template: str, assignment: str, centres: np.ndarray | None = None
) -> list[Station]:
    """Split a full station into substations."""
    n_sub, diameter = SUBSTATION_TEMPLATES[template]
    if centres is None:
        centres = substation_centres(template, station.rotation_deg)
    if len(centres) != n_sub:
        raise ValueError(f"{template}: expected {n_sub} centres, got {len(centres)}")
    groups = partition_elements(station.elements_enu_m, centres, diameter, assignment)
    out = []
    for j, idx in enumerate(groups):
        c = np.asarray(centres[j], dtype=float)
        out.append(
            Station(
                name=f"{station.name}_s{j}",
                parent=station.name,
                enu_m=(np.asarray(station.enu_m) + c).tolist(),
                rotation_deg=station.rotation_deg,
                # Element positions relative to the *substation* centre.
                elements_enu_m=station.elements_enu_m[idx] - c,
                element_ids=[int(i) for i in idx],
                eep_ids=[station.eep_ids[i] for i in idx] if station.eep_ids else [],
                layout_source=station.layout_source,
                is_substation=True,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Building from ska-ost-array-config
# ---------------------------------------------------------------------------
def _element_layout(name: str, rotation_deg: float, fallback: str) -> tuple[np.ndarray, list, str]:
    """Element ENU offsets for a station: its real layout if known, else a rotated template."""
    from ska_ost_array_config.low_station import VALID_STATION_TYPES, LowStation

    valid = {s.upper() for s in VALID_STATION_TYPES} - {"SUBSTATION"}
    src = name if name.upper() in valid else fallback
    st = LowStation(src)
    coords = st.antenna_coordinates
    enu = coords[["east", "north", "up"]].to_numpy(dtype=float)
    eep = [int(e) for e in coords["eep_id"].tolist()] if "eep_id" in coords else []
    if src == name:
        return enu, eep, f"tmdata:{src}"
    # Rotate the template from its own rotation to this station's. Real
    # tmdata layouts are already in true ENU, so only the template is rotated.
    # The sign follows ska-ost-array-config's substation templates, which
    # rotate by +rotation counter-clockwise.
    delta = rotation_deg - float(st.station_rot_angle)
    return rotate_xy(enu, delta), eep, f"template:{src}"


def build_array(array_cfg: dict, variant: str) -> ArrayModel:
    """Build the station list for one variant of ``config/array.yaml``."""
    from ska_ost_array_config import LowSubArray

    var = (array_cfg.get("variants") or {}).get(variant)
    if var is None and variant not in (array_cfg.get("variants") or {}):
        raise KeyError(f"unknown array variant {variant!r}")
    var = var or {}
    base = dict(array_cfg.get("base") or {})
    base.update(var.get("base") or {})
    sub_cfg = var.get("substations")
    defaults = array_cfg.get("substation_defaults") or {}
    fallback = (array_cfg.get("station_layout") or {}).get("fallback_template", "S8-1")

    kwargs = {k: v for k, v in base.items() if v is not None}
    aa = LowSubArray(**kwargs)
    names = [str(n) for n in aa.array_config.names.values]
    enu = np.asarray(aa.array_config.xyz.values, dtype=float)
    rot = np.asarray(aa.station_rot_angle, dtype=float)
    loc = aa.array_config.attrs["location"]
    location = [float(loc.x.to_value("m")), float(loc.y.to_value("m")), float(loc.z.to_value("m"))]

    stations: list[Station] = []
    for name, xyz, r in zip(names, enu, rot, strict=True):
        el, eep, src = _element_layout(name, float(r), fallback)
        full = Station(
            name=name,
            parent=name,
            enu_m=xyz.tolist(),
            rotation_deg=float(r),
            elements_enu_m=el,
            element_ids=list(range(len(el))),
            eep_ids=eep,
            layout_source=src,
        )
        if sub_cfg and matches_any(name, sub_cfg["stations"]):
            assignment = sub_cfg.get("assignment", defaults.get("assignment", "nearest"))
            keep_parent = sub_cfg.get("keep_parent", defaults.get("keep_parent", False))
            if keep_parent:
                stations.append(full)
            stations.extend(split_station(full, sub_cfg["template"], assignment))
        else:
            stations.append(full)

    model = ArrayModel(name=variant, location_itrf_m=location, stations=stations)
    log.info("array %s: %s", variant, model.summary())
    return model


# ---------------------------------------------------------------------------
# OSKAR telescope model writer
# ---------------------------------------------------------------------------
def itrf_to_geodetic(xyz: list[float]) -> tuple[float, float, float]:
    """(lon_deg, lat_deg, height_m) of a geocentric position (WGS84)."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation

    loc = EarthLocation.from_geocentric(*xyz, unit=u.m)
    g = loc.to_geodetic("WGS84")
    return float(g.lon.deg), float(g.lat.deg), float(g.height.to_value(u.m))


def oskar_feed_angle_deg(rotation_deg: float) -> float:
    """OSKAR feed angle (``alpha``, measured like phi, i.e. counter-clockwise from east).

    ska-ost-array-config rotates substation templates counter-clockwise by the
    station rotation, so the dipoles are rotated the same way and the OSKAR
    angle has the same sign. ``sksgpu check-ms`` compares the PHASED_ARRAY
    COORDINATE_AXES OSKAR writes against this, so a sign slip shows up in the
    smoke test rather than silently.
    """
    return float(rotation_deg)


def write_oskar_telescope(
    model: ArrayModel, outdir: Path, feed_angles: bool = True, location: tuple | None = None
) -> Path:
    """Write ``model`` as an OSKAR telescope model directory.

    Layout::

        <outdir>/position.txt      lon lat height of the array reference
        <outdir>/layout.txt        station centres, ENU [m]
        <outdir>/station000/layout.txt     element offsets, ENU [m]
        <outdir>/station000/feed_angle.txt (optional) per-element feed angle [deg]

    Station directories are loaded in sorted order, so they're zero-padded to
    keep the row order equal to ``model.stations``. ``<outdir>.stations.json``
    (next to, not inside, the model) records names, parents and element ids.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    lon, lat, h = location or itrf_to_geodetic(model.location_itrf_m)
    (outdir / "position.txt").write_text(f"{lon:.10f} {lat:.10f} {h:.4f}\n")
    width = max(3, len(str(model.n_station - 1)))
    with open(outdir / "layout.txt", "w") as f:
        f.write("# East [m], North [m], Up [m]\n")
        for s in model.stations:
            e, n, u_ = s.enu_m
            f.write(f"{e:.4f} {n:.4f} {u_:.4f}\n")
    for i, s in enumerate(model.stations):
        sdir = outdir / f"station{i:0{width}d}"
        sdir.mkdir(exist_ok=True)
        np.savetxt(
            sdir / "layout.txt",
            np.asarray(s.elements_enu_m)[:, :3],
            fmt="%.4f",
            header=f"{s.name} ({s.layout_source}); East [m], North [m], Up [m]",
        )
        if feed_angles:
            alpha = oskar_feed_angle_deg(s.rotation_deg)
            np.savetxt(
                sdir / "feed_angle.txt",
                np.full((s.n_elements, 1), alpha),
                fmt="%.4f",
                header="alpha [deg]",
            )
    model.save_json(outdir.with_suffix(".stations.json"))
    return outdir
