"""Expand tiers and sweeps into concrete runs.

A sweep varies one axis at a time around the tier's reference point, so every
result sits on a 1-D curve "runtime vs <axis>" with the other axes fixed: the
parametric presentation the report uses. Points shared by several sweeps (the
reference point, at least) are measured once and tagged with every axis they
belong to (``RunSpec`` params stay the same, so the run id is shared).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .datasets import Dataset, resolve_dataset
from .runner import RunSpec
from .tasks import beam, calibrate, imaging, io_baseline, kernels, modelcheck, predict

log = logging.getLogger(__name__)

# sweep name in sizes.yaml -> (spec builder, axes that matter for it)
TASKS = {
    "calibrate": (calibrate.specs, ("array", "bandwidth_hz", "duration_s", "n_src", "beam")),
    "predict": (predict.specs, ("array", "bandwidth_hz", "duration_s", "n_src", "beam")),
    "beam": (beam.specs, ("n_dir", "bandwidth_hz", "beam_repeats", "beam_grid_size")),
    "imaging": (
        imaging.specs,
        (
            "array",
            "bandwidth_hz",
            "duration_s",
            "image_size",
            "pixel_scale_arcsec",
            "maxuv_lambda",
            "epsilon",
        ),
    ),
    "clean": (
        imaging.clean_specs,
        (
            "array",
            "bandwidth_hz",
            "duration_s",
            "image_size",
            "pixel_scale_arcsec",
            "maxuv_lambda",
            "epsilon",
        ),
    ),
    "imaging_aterm": (
        imaging.aterm_specs,
        ("array", "bandwidth_hz", "duration_s", "image_size", "pixel_scale_arcsec", "maxuv_lambda", "beam"),
    ),
    "kernels": (
        kernels.specs,
        ("array", "bandwidth_hz", "duration_s", "image_size", "pixel_scale_arcsec", "epsilon"),
    ),
    "io": (io_baseline.specs, ("array", "bandwidth_hz", "duration_s")),
    # Tier S only: DP3's predicted sky against the simulation, per baseline type.
    "model": (modelcheck.specs, ("array", "bandwidth_hz", "duration_s", "n_src", "beam")),
}


@dataclass
class Plan:
    tier: str
    specs: list[RunSpec] = field(default_factory=list)
    datasets: dict[str, Dataset] = field(default_factory=dict)
    axes: dict[str, list[str]] = field(default_factory=dict)  # run_id -> sweep axes

    def summary(self) -> dict:
        by_task: dict[str, int] = {}
        for s in self.specs:
            by_task[s.task] = by_task.get(s.task, 0) + 1
        return {
            "tier": self.tier,
            "runs": len(self.specs),
            "by_task": by_task,
            "datasets": len(self.datasets),
            "dataset_gb": round(sum(d.size_bytes() for d in self.datasets.values()) / 1e9, 2),
        }


def sweep_points(tier: dict, task: str) -> list[dict]:  # noqa: C901
    """Reference point + one-at-a-time variations, restricted to the task's axes."""
    _, relevant = TASKS[task]
    ref = {k: v for k, v in (tier.get("reference") or {}).items()}
    sweeps = (tier.get("sweeps") or {}).get(task) or {}
    points: list[tuple[dict, list[str]]] = []

    def key(p):
        return tuple(sorted((k, str(p.get(k))) for k in relevant))

    seen: dict[tuple, int] = {}
    for axis, values in [("reference", [None])] + list(sweeps.items()):
        for v in values:
            p = dict(ref)
            if isinstance(v, dict):  # a value that sets several axes, e.g. {beam: eep-sph, array: aa2}
                p.update(v)
            elif axis != "reference":
                p[axis] = v
            k = key(p)
            if k in seen:
                points[seen[k]][1].append(axis)
            else:
                seen[k] = len(points)
                points.append((p, [axis]))
    return [{**p, "_axes": axes} for p, axes in points]


def supported(cfg, task: str, point: dict) -> bool:
    """Combinations the tools can't run correctly, left out of every plan:

    * eep-sph on an array with substations: the FEKO model has a pattern per
      element of a full 256-element station, and a substation's elements don't
      say which ones they are (hyperbeam refuses; EveryBeam would silently use
      elements 0..n-1).
    * a-terms with a beam other than analytic: WSClean 3.8 can only select
      EveryBeam's default element model for an OSKAR telescope.
    """
    _, relevant = TASKS[task]
    beam_model = point.get("beam") if "beam" in relevant else None
    has_subs = "array" in relevant and (cfg.variant(point["array"]) or {}).get("substations")
    if beam_model == "eep-sph" and has_subs:
        log.info("%s: skipping eep-sph on %s (has substations)", task, point["array"])
        return False
    if task == "imaging_aterm" and beam_model not in (None, "analytic"):
        log.info("imaging_aterm: skipping beam %s (WSClean 3.8 can't select it)", beam_model)
        return False
    return True


def build_plan(cfg, tier_name: str, tasks: list[str] | None = None, device: str | None = None) -> Plan:
    tier = cfg.tier(tier_name)
    wanted = tasks or [t for t in TASKS if t in (tier.get("sweeps") or {}) or t in ("io",)]
    device_list = ["cpu", "gpu"] if device in (None, "all") else [device]
    # Gains and models are judged against the truth only where the data are noiseless
    # and their sky is the model (tier S); elsewhere their errors are recorded.
    judge = bool(tier.get("judge_gains", False))
    plan = Plan(tier=tier_name)
    seen: set[str] = set()
    for task in wanted:
        if task not in TASKS:
            raise KeyError(f"unknown task {task!r}; known: {', '.join(TASKS)}")
        builder, relevant = TASKS[task]
        for point in sweep_points(tier, task):
            axes = point.pop("_axes")
            if not supported(cfg, task, point):
                continue
            ds = resolve_dataset(cfg, point)
            # Record only the axes this task depends on, so e.g. the image size
            # doesn't distinguish calibration runs.
            point = {k: v for k, v in point.items() if k in relevant}
            for spec in builder(cfg, point, ds, device_list):
                rid = spec.run_id
                plan.axes.setdefault(rid, [])
                plan.axes[rid] = sorted(set(plan.axes[rid]) | set(axes))
                if rid in seen:
                    continue
                seen.add(rid)
                if not judge and (spec.validate or {}).get("kind") in ("gains_vs_truth", "model_vs_truth"):
                    spec.validate["gate"] = False
                plan.specs.append(spec)
                if spec.dataset:
                    plan.datasets[spec.dataset] = ds
    return plan


def required_sky_sizes(plan: Plan) -> list[int]:
    return sorted({int(s.params["n_src"]) for s in plan.specs if "n_src" in s.params})
