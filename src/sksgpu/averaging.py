"""Choose time/frequency averaging that keeps smearing below a tolerance.

A source at angle theta from the phase centre, on a baseline of length B,
decorrelates when averaged over a channel of width dnu or an integration dt.
For a rectangular channel / boxcar integration, the worst-case amplitude is
sinc(x) = sin(x)/x with

    bandwidth:  x = pi * dnu * B * theta / c
    time:       x = pi * omega_E * B * theta * dt / lambda   (fringe rate bound,
                                                                  baseline in the
                                                                  equatorial plane)

We solve sinc(x) = 1 - max_loss for x, then round dnu and dt *down* to whole
multiples of the native SKA-Low resolution (5.425 kHz fine channels,
0.849 s CBF dumps), so the data are what a real AA2 averaging step would give.

The field radius defaults to the station beam's half-power radius at the
highest frequency in the band (1.02 lambda / D / 2), i.e. the region a DI
calibration or image actually uses.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

C = 299_792_458.0
OMEGA_EARTH = 7.2921150e-5  # rad/s
NATIVE_CHANNEL_HZ = 781_250.0 / 144  # SKA-Low CBF fine channel, 5.425 kHz
NATIVE_DUMP_S = 0.849346560  # SKA-Low CBF visibility integration


def sinc_inverse(target: float) -> float:
    """x in (0, pi) with sin(x)/x = target (0 < target < 1), by bisection."""
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    lo, hi = 1e-12, math.pi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.sin(mid) / mid > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def station_beam_hwhm_deg(freq_hz: float, diameter_m: float = 38.0) -> float:
    return math.degrees(1.02 * (C / freq_hz) / diameter_m) / 2


@dataclass
class Averaging:
    channel_width_hz: float
    integration_s: float
    channel_factor: int  # multiple of the native fine channel
    time_factor: int  # multiple of the native dump
    max_dnu_hz: float  # unrounded limits
    max_dt_s: float
    field_radius_deg: float
    max_baseline_m: float
    freq_hz: float
    max_loss: float
    bandwidth_loss: float  # achieved worst-case losses after rounding
    time_loss: float

    def as_dict(self) -> dict:
        return asdict(self)


def smearing_loss_bandwidth(dnu_hz: float, baseline_m: float, theta_rad: float) -> float:
    x = math.pi * dnu_hz * baseline_m * theta_rad / C
    return 0.0 if x == 0 else 1.0 - math.sin(x) / x


def smearing_loss_time(dt_s: float, baseline_m: float, theta_rad: float, freq_hz: float) -> float:
    x = math.pi * OMEGA_EARTH * baseline_m * theta_rad * dt_s * freq_hz / C
    return 0.0 if x == 0 else 1.0 - math.sin(x) / x


def choose_averaging(
    max_baseline_m: float,
    freq_max_hz: float,
    max_loss: float = 0.01,
    field_radius_deg: float | None = None,
    station_diameter_m: float = 38.0,
    native_channel_hz: float = NATIVE_CHANNEL_HZ,
    native_dump_s: float = NATIVE_DUMP_S,
    max_channel_factor: int | None = None,
    max_time_factor: int | None = None,
) -> Averaging:
    """Largest native-multiple averaging with at most ``max_loss`` smearing in each of time and frequency."""
    if field_radius_deg is None:
        field_radius_deg = station_beam_hwhm_deg(freq_max_hz, station_diameter_m)
    theta = math.radians(field_radius_deg)
    x = sinc_inverse(1.0 - max_loss)
    max_dnu = x * C / (math.pi * max_baseline_m * theta)
    lam = C / freq_max_hz
    max_dt = x * lam / (math.pi * OMEGA_EARTH * max_baseline_m * theta)
    fc = max(1, int(max_dnu // native_channel_hz))
    ft = max(1, int(max_dt // native_dump_s))
    if max_channel_factor:
        fc = min(fc, max_channel_factor)
    if max_time_factor:
        ft = min(ft, max_time_factor)
    dnu, dt = fc * native_channel_hz, ft * native_dump_s
    return Averaging(
        channel_width_hz=dnu,
        integration_s=dt,
        channel_factor=fc,
        time_factor=ft,
        max_dnu_hz=max_dnu,
        max_dt_s=max_dt,
        field_radius_deg=field_radius_deg,
        max_baseline_m=max_baseline_m,
        freq_hz=freq_max_hz,
        max_loss=max_loss,
        bandwidth_loss=smearing_loss_bandwidth(dnu, max_baseline_m, theta),
        time_loss=smearing_loss_time(dt, max_baseline_m, theta, freq_max_hz),
    )


def averaging_from_config(obs_cfg: dict, max_baseline_m: float, bandwidth_hz: float) -> Averaging:
    """Apply ``observation.yaml``'s ``averaging`` section to an array and band."""
    av = obs_cfg.get("averaging") or {}
    f0 = float(obs_cfg["frequency"]["start_hz"])
    mode = av.get("mode", "smearing")
    if mode == "fixed":
        dnu = float(av["channel_width_hz"])
        dt = float(av["integration_s"])
        return Averaging(
            channel_width_hz=dnu,
            integration_s=dt,
            channel_factor=round(dnu / NATIVE_CHANNEL_HZ),
            time_factor=round(dt / NATIVE_DUMP_S),
            max_dnu_hz=dnu,
            max_dt_s=dt,
            field_radius_deg=float("nan"),
            max_baseline_m=max_baseline_m,
            freq_hz=f0 + bandwidth_hz,
            max_loss=float("nan"),
            bandwidth_loss=float("nan"),
            time_loss=float("nan"),
        )
    radius = av.get("field_radius_deg")
    return choose_averaging(
        max_baseline_m=max_baseline_m,
        freq_max_hz=f0 + bandwidth_hz,
        max_loss=float(av.get("max_amplitude_loss", 0.01)),
        field_radius_deg=None if radius in (None, "beam_hwhm") else float(radius),
        station_diameter_m=float(av.get("station_diameter_m", 38.0)),
        max_channel_factor=av.get("max_channel_factor"),
        max_time_factor=av.get("max_time_factor"),
    )
