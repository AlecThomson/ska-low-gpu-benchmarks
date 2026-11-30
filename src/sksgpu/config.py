"""Load the YAML configuration in ``config/``, expanding ``${VAR}`` from the environment.

Site-specific settings stay out of the tracked files. Two kinds of overlay are
deep-merged over them when present (both are git-ignored):

* ``config/site.yaml``: the site profile, merged into ``tools.yaml`` -- Slurm
  partitions/QOS/modules, storage roots, apptainer binds. See
  ``config/site.example.yaml``.
* ``config/<name>.local.yaml``: a local overlay for any one file, e.g.
  ``skymodel.local.yaml`` for your catalogue's path and column names.

``$SKSGPU_SITE`` points elsewhere: at a site profile file, or at a directory
(e.g. a separate repository of site settings) holding ``site.yaml``,
``<name>.local.yaml`` overlays and ``.env``, used instead of those in the
code's ``config/`` and root.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = ("array", "observation", "sizes", "tools", "skymodel", "pipeline_projection")
# ${VAR} or ${VAR:-default} (the default applies when VAR is unset or empty, as in bash).
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _env_sub(m: re.Match, env) -> str:
    name, default = m.group(1), m.group(2)
    value = env.get(name)
    if value:
        return value
    if default is not None:
        return default
    return value if value is not None else m.group(0)


class ConfigError(ValueError):
    """Raised for missing or inconsistent configuration."""


def expand_env(value: Any) -> Any:
    """Recursively replace ``${VAR}`` in strings with the environment value.

    Unset variables are left in place (``${VAR}``), so that a dry run still
    works. :func:`require_expanded` checks a value before it is used for real.
    """
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: _env_sub(m, os.environ), value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def unexpanded_vars(value: Any) -> list[str]:
    """Return the names of any ``${VAR}`` still present in ``value``."""
    if isinstance(value, str):
        return [name for name, _default in _ENV_RE.findall(value)]
    if isinstance(value, dict):
        return [v for x in value.values() for v in unexpanded_vars(x)]
    if isinstance(value, list):
        return [v for x in value for v in unexpanded_vars(x)]
    return []


def require_expanded(value: Any, what: str) -> Any:
    missing = unexpanded_vars(value)
    if missing:
        raise ConfigError(f"{what}: environment variable(s) not set: {', '.join(sorted(set(missing)))}")
    return value


def optional_env(value: Any) -> str | None:
    """A config value that may be left unset: None if empty or still ``${VAR}``."""
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or unexpanded_vars(text) else text


def as_bool(value: Any) -> bool:
    """A config flag that may come from the environment as a string ("true", "1", "yes", ...)."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines (``export`` prefix, quotes and ``#`` comments allowed).

    ``$VAR`` / ``${VAR}`` in values are expanded from the environment and from
    keys defined earlier in the file, so ``SKSGPU_SIF=$SKSGPU_DATA/sksgpu/sif`` works.
    """
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            quote, value = value[0], value[1:-1]
        else:
            quote = ""
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        if quote != "'":
            env = {**os.environ, **out}
            value = _ENV_RE.sub(lambda m, env=env: _env_sub(m, env), value)
            value = re.sub(
                r"\$([A-Za-z_][A-Za-z0-9_]*)",
                lambda m, env=env: env.get(m.group(1), m.group(0)),
                value,
            )
        out[key] = value
    return out


def site_dir() -> Path | None:
    """``$SKSGPU_SITE`` when it is a directory of site settings (it must exist)."""
    env = os.environ.get("SKSGPU_SITE")
    if not env:
        return None
    path = Path(env).expanduser()
    if not path.exists():
        raise ConfigError(f"site profile {path} (SKSGPU_SITE) not found")
    return path if path.is_dir() else None


def dotenv_path() -> Path | None:
    """``$SKSGPU_ENV_FILE`` if set, else ``.env`` in the ``$SKSGPU_SITE`` directory, else at the repo root."""
    env = os.environ.get("SKSGPU_ENV_FILE")
    if env:
        return Path(env).expanduser()
    sdir = site_dir()
    if sdir is not None:
        return sdir / ".env" if (sdir / ".env").exists() else None
    path = Path(__file__).resolve().parents[2] / ".env"
    return path if path.exists() else None


def load_dotenv(path: Path | None = None, override: bool = False) -> Path | None:
    """Load a .env file into ``os.environ``. Variables already set in the shell win."""
    path = path or dotenv_path()
    if path is None:
        return None
    if not path.exists():
        raise ConfigError(f"env file {path} not found")
    for key, value in parse_dotenv(path.read_text()).items():
        if override or key not in os.environ:
            os.environ[key] = value
    return path


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf8") as f:
        data = yaml.safe_load(f) or {}
    return expand_env(data)


def default_config_dir() -> Path:
    """``$SKSGPU_CONFIG`` if set, else ``config/`` at the repository root."""
    env = os.environ.get("SKSGPU_CONFIG")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "config"


def overlays_enabled() -> bool:
    """``SKSGPU_OVERLAYS=0`` ignores the site profile and local overlays (the tests use this)."""
    return os.environ.get("SKSGPU_OVERLAYS", "1").strip().lower() not in ("0", "false", "no", "off")


def overlay_dir(config_dir: Path) -> Path:
    """Where the site profile and local overlays live: the $SKSGPU_SITE directory, or config/."""
    return site_dir() or config_dir


def site_path(config_dir: Path) -> Path | None:
    """The site profile: $SKSGPU_SITE (a file, or its directory's site.yaml), else config/site.yaml."""
    if not overlays_enabled():
        return None
    env = os.environ.get("SKSGPU_SITE")
    if env:
        path = Path(env).expanduser()
        if not path.exists():
            raise ConfigError(f"site profile {path} (SKSGPU_SITE) not found")
        if path.is_dir():
            path = path / "site.yaml"
            return path if path.exists() else None
        return path
    path = config_dir / "site.yaml"
    return path if path.exists() else None


@dataclass
class Config:
    array: dict
    observation: dict
    sizes: dict
    tools: dict
    skymodel: dict
    projection: dict
    root: Path = field(default_factory=default_config_dir)

    env_file: Path | None = None
    overlays: list[Path] = field(default_factory=list)
    site_file: Path | None = None

    @classmethod
    def load(cls, config_dir: Path | None = None, env_file: Path | None = None) -> Config:
        loaded = load_dotenv(env_file)
        config_dir = Path(config_dir) if config_dir else default_config_dir()
        data = {}
        overlays: list[Path] = []
        for name in CONFIG_FILES:
            path = config_dir / f"{name}.yaml"
            if not path.exists():
                raise ConfigError(f"missing config file {path}")
            data[name] = load_yaml(path)
            local = overlay_dir(config_dir) / f"{name}.local.yaml" if overlays_enabled() else None
            if local is not None and local.exists():
                data[name] = deep_merge(data[name], load_yaml(local))
                overlays.append(local)
        site = site_path(config_dir)
        if site is not None:
            data["tools"] = deep_merge(data["tools"], load_yaml(site))
            overlays.insert(0, site)
        cfg = cls(
            array=data["array"],
            observation=data["observation"],
            sizes=data["sizes"],
            tools=data["tools"],
            skymodel=data["skymodel"],
            projection=data["pipeline_projection"],
            root=config_dir,
            env_file=loaded,
            overlays=overlays,
            site_file=site,
        )
        cfg.validate()
        return cfg

    @property
    def cluster(self) -> dict:
        return self.tools.get("cluster") or {}

    @property
    def storage(self) -> dict:
        return self.tools.get("storage") or {}

    # -- convenience -------------------------------------------------------
    def tier(self, name: str) -> dict:
        tiers = self.sizes.get("tiers", {})
        if name not in tiers:
            raise ConfigError(f"unknown tier {name!r}; known: {', '.join(tiers)}")
        return tiers[name]

    def variant(self, name: str) -> dict:
        variants = self.array.get("variants", {})
        if name not in variants:
            raise ConfigError(f"unknown array variant {name!r}; known: {', '.join(variants)}")
        return variants[name] or {}

    def with_overrides(self, overrides: dict[str, dict]) -> Config:
        """Return a copy with top-level sections deep-merged with ``overrides``."""
        new = copy.deepcopy(self)
        for section, values in overrides.items():
            setattr(new, section, deep_merge(getattr(new, section), values))
        return new

    def validate(self) -> None:
        """Cheap consistency checks that catch configuration slips early."""
        errors: list[str] = []
        variants = self.array.get("variants") or {}
        if not variants:
            errors.append("array.yaml: no variants defined")
        beams = set((self.tools.get("beam_models") or {}).keys())
        for tname, tier in (self.sizes.get("tiers") or {}).items():
            ref = tier.get("reference") or {}
            for key in ("array", "bandwidth_hz", "duration_s", "n_src", "beam", "image_size"):
                if key not in ref:
                    errors.append(f"sizes.yaml: tier {tname} reference is missing {key!r}")
            if ref.get("array") and ref["array"] not in variants:
                errors.append(f"sizes.yaml: tier {tname} reference array {ref['array']!r} is not a variant")
            if ref.get("beam") and beams and ref["beam"] not in beams:
                errors.append(
                    f"sizes.yaml: tier {tname} reference beam {ref['beam']!r} not in tools.yaml beam_models"
                )
            for task, axes in (tier.get("sweeps") or {}).items():
                for axis, values in (axes or {}).items():
                    if not isinstance(values, list) or not values:
                        errors.append(f"sizes.yaml: {tname}.sweeps.{task}.{axis} must be a non-empty list")
                        continue
                    # A value may be a mapping that sets several axes at once.
                    points = [v if isinstance(v, dict) else {axis: v} for v in values]
                    errors += [
                        f"sizes.yaml: {tname}.sweeps.{task}: unknown array variant {p['array']!r}"
                        for p in points
                        if "array" in p and p["array"] not in variants
                    ]
                    if beams:
                        errors += [
                            f"sizes.yaml: {tname}.sweeps.{task}: unknown beam {p['beam']!r}"
                            for p in points
                            if "beam" in p and p["beam"] not in beams
                        ]
        for name, var in variants.items():
            sub = (var or {}).get("substations")
            if sub and sub.get("template") not in (None, "LOW_SUBSTATION_18M", "LOW_SUBSTATION_12M"):
                errors.append(
                    f"array.yaml: variant {name}: unsupported substation template {sub.get('template')!r}"
                )
            if sub and not sub.get("stations"):
                errors.append(f"array.yaml: variant {name}: substations need a `stations` pattern list")
        errors += numeric_strings(
            {
                "array": self.array,
                "observation": self.observation,
                "sizes": self.sizes,
                "tools": self.tools,
                "skymodel": self.skymodel,
                "pipeline_projection": self.projection,
            }
        )
        if not self.storage.get("archive"):
            errors.append("tools.yaml: storage.archive is required")
        for dev in ("cpu", "gpu"):
            if not (self.cluster.get(dev) or {}).get("cpus_per_task"):
                errors.append(f"tools.yaml: cluster.{dev}.cpus_per_task is required")
        if errors:
            raise ConfigError("invalid configuration:\n  " + "\n  ".join(errors))


_SCI = re.compile(r"^[-+]?\d+(\.\d*)?[eE]\d+$")


def numeric_strings(value: Any, path: str = "") -> list[str]:
    """Catch numbers YAML silently read as strings (PyYAML needs `1.0e+6`, not `1.0e6`)."""
    if isinstance(value, dict):
        return [e for k, v in value.items() for e in numeric_strings(v, f"{path}.{k}" if path else str(k))]
    if isinstance(value, list):
        return [e for i, v in enumerate(value) for e in numeric_strings(v, f"{path}[{i}]")]
    if isinstance(value, str) and _SCI.match(value.strip()):
        return [f"{path}: {value!r} is read as a string by YAML; write it as e.g. 1.0e+6"]
    return []


def deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        out = dict(base)
        for k, v in override.items():
            out[k] = deep_merge(base.get(k), v) if k in base else v
        return out
    return copy.deepcopy(override)
