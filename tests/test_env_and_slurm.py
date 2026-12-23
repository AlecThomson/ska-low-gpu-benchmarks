from __future__ import annotations

import json
import os

import pytest

from sksgpu import slurm
from sksgpu.config import Config, ConfigError, load_dotenv, optional_env, parse_dotenv


def test_parse_dotenv(monkeypatch):
    monkeypatch.setenv("SKSGPU_DATA", "/data/me")
    text = """
# comment
export SKSGPU_SLURM_ACCOUNT=abc123
SKSGPU_SLURM_PARTITION_CPU=
SKSGPU_SIF=$SKSGPU_DATA/sksgpu/sif   # trailing comment
SKSGPU_BEAMDATA="${SKSGPU_DATA}/beam data"
LITERAL='$NOT_EXPANDED'
DERIVED=${SKSGPU_SIF}/x
not a line
"""
    env = parse_dotenv(text)
    assert env["SKSGPU_SLURM_ACCOUNT"] == "abc123"
    assert env["SKSGPU_SLURM_PARTITION_CPU"] == ""
    assert env["SKSGPU_SIF"] == "/data/me/sksgpu/sif"
    assert env["SKSGPU_BEAMDATA"] == "/data/me/beam data"
    assert env["LITERAL"] == "$NOT_EXPANDED"
    assert env["DERIVED"] == "/data/me/sksgpu/sif/x"


def test_load_dotenv_shell_wins(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("SKSGPU_TEST_A=from_file\nSKSGPU_TEST_B=from_file\n")
    monkeypatch.setenv("SKSGPU_TEST_A", "from_shell")
    monkeypatch.delenv("SKSGPU_TEST_B", raising=False)
    load_dotenv(f)
    assert os.environ["SKSGPU_TEST_A"] == "from_shell"
    assert os.environ["SKSGPU_TEST_B"] == "from_file"
    monkeypatch.delenv("SKSGPU_TEST_B")


def test_config_load_with_env_file(tmp_path, monkeypatch):
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_SLURM_PARTITION_GPU"):
        monkeypatch.delenv(k, raising=False)
    f = tmp_path / "my.env"
    f.write_text("SKSGPU_SLURM_ACCOUNT=proj42\nSKSGPU_SLURM_PARTITION_GPU=\n")
    cfg = Config.load(env_file=f)
    assert cfg.env_file == f
    assert cfg.cluster["account"] == "proj42"
    assert cfg.cluster["gpu"]["partition"] == "gpu"  # empty -> the default GPU partition
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_SLURM_PARTITION_GPU"):
        os.environ.pop(k, None)


def test_optional_env():
    assert optional_env("${UNSET}") is None
    assert optional_env("") is None
    assert optional_env(None) is None
    assert optional_env("gpuq") == "gpuq"


def test_env_defaults_syntax(monkeypatch):
    from sksgpu.config import expand_env

    monkeypatch.delenv("ZZ_UNSET", raising=False)
    monkeypatch.setenv("ZZ_EMPTY", "")
    monkeypatch.setenv("ZZ_SET", "a100")
    assert expand_env("${ZZ_UNSET:-gpu}") == "gpu"
    assert expand_env("${ZZ_EMPTY:-gpu}") == "gpu"
    assert expand_env("${ZZ_SET:-gpu}") == "a100"
    assert expand_env("${ZZ_UNSET:-}") == ""
    assert expand_env("${ZZ_UNSET}") == "${ZZ_UNSET}"
    assert parse_dotenv("Q=${ZZ_UNSET:-debug}")["Q"] == "debug"


def _acct(cfg, **cluster):
    return cfg.with_overrides({"tools": {"cluster": {"account": "abc", **cluster}}})


def test_default_partitions_and_shape(cfg, tmp_path, monkeypatch):
    for k in ("SKSGPU_SLURM_PARTITION_CPU", "SKSGPU_SLURM_PARTITION_GPU", "SKSGPU_SLURM_QOS_SMALL"):
        monkeypatch.delenv(k, raising=False)
    c = _acct(Config.load())
    cpu = slurm.render_job(c, slurm.array_job(c, "M", "cpu", tmp_path))
    gpu = slurm.render_job(c, slurm.array_job(c, "M", "gpu", tmp_path))
    assert "--partition" not in cpu  # the default partition
    assert "#SBATCH --partition=gpu" in gpu
    assert "--exclusive" not in cpu and "--exclusive" not in gpu
    assert "#SBATCH --cpus-per-task=32" in cpu and "#SBATCH --cpus-per-task=32" in gpu
    assert "--gres" not in cpu and "#SBATCH --gres=gpu:1" in gpu
    assert "--qos" not in cpu  # tier M: no QOS by default
    assert "--qos" not in slurm.render_job(c, slurm.array_job(c, "S", "cpu", tmp_path))  # none set
    # With a small QOS (site profile or .env), tier S and single jobs use it.
    c = c.with_overrides({"tools": {"cluster": {"qos_small": "debug"}}})
    assert "#SBATCH --qos=debug" in slurm.render_job(c, slurm.array_job(c, "S", "cpu", tmp_path))
    smoke = slurm.single_job(c, "smoke", "gpu", "uv run sksgpu smoke", tmp_path)
    text = slurm.render_job(c, smoke)
    assert "#SBATCH --qos=debug" in text and "#SBATCH --cpus-per-task=16" in text
    assert "uv run sksgpu smoke" in text


def test_exclusive_per_device_and_dependency(cfg, tmp_path):
    c = _acct(cfg, cpu={"exclusive": True})
    job = slurm.array_job(c, "M", "cpu", tmp_path)
    job.dependency = "afterok:42"
    text = slurm.render_job(c, job, code_dir=tmp_path / "code", env_setup="export X=1")
    assert "#SBATCH --exclusive" in text
    assert "#SBATCH --dependency=afterok:42" in text
    assert f"cd {tmp_path / 'code'}" in text and "export X=1" in text
    assert "--exclusive" not in slurm.render_job(c, slurm.array_job(c, "M", "gpu", tmp_path))


def test_empty_account_refused(cfg, tmp_path):
    c = cfg.with_overrides({"tools": {"cluster": {"account": ""}}})
    with pytest.raises(ConfigError, match="account"):
        slurm.render_job(c, slurm.array_job(c, "S", "cpu", tmp_path))


def test_check_submit_host_names(cfg):
    # One Slurm instance ("slurm"): names are null, so nothing is checked.
    assert slurm.check_submit_host(cfg, "gpu", "slurm") is None
    named = cfg.with_overrides({"tools": {"cluster": {"gpu": {"name": "gpucluster"}}}})
    assert slurm.check_submit_host(named, "gpu", "gpucluster") is None
    assert "gpucluster" in slurm.check_submit_host(named, "gpu", "slurm")


def test_probe_parsing_and_mirror_decision(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("SKSGPU_DATA", str(tmp_path))
    c = cfg.with_overrides({"tools": {"storage": {"archive": str(tmp_path / "sksgpu")}}})
    out = slurm.parse_probe("node: x\nrepo=no\nscratch=yes\ncpus=32\nlocaldir_free_gb=800\n")
    assert out == {"repo": "no", "scratch": "yes", "cpus": "32", "localdir_free_gb": "800"}
    assert not slurm.needs_mirror(c)  # no probe yet
    path = slurm.probe_path(c)
    path.parent.mkdir(parents=True)
    import json

    path.write_text(json.dumps({"gpu": {"repo": "no"}, "cpu": {"repo": "yes"}, "repo": str(slurm.REPO)}))
    assert slurm.needs_mirror(c)
    path.write_text(json.dumps({"gpu": {"repo": "yes"}, "cpu": {"repo": "yes"}, "repo": str(slurm.REPO)}))
    assert not slurm.needs_mirror(c)
    always = c.with_overrides({"tools": {"cluster": {"mirror_code": "always"}}})
    assert slurm.needs_mirror(always)


def test_mirror_code_copies_tracked_files(cfg, tmp_path, monkeypatch):
    c = cfg.with_overrides({"tools": {"storage": {"archive": str(tmp_path / "sksgpu")}}})
    dest, setup = slurm.mirror_code(c)
    assert (dest / "pyproject.toml").exists()
    assert (dest / "src" / "sksgpu" / "cli.py").exists()
    assert not (dest / ".venv").exists()
    assert "UV_CACHE_DIR" in setup and "uv sync" in setup


def test_submit_all_dry_run(cfg, tmp_path, monkeypatch, capsys):
    from sksgpu.cli import main

    env = tmp_path / "t.env"
    env.write_text(
        f"SKSGPU_SLURM_ACCOUNT=abc\nSKSGPU_DATA={tmp_path}/data\nSKSGPU_LOCAL={tmp_path}/local\n"
        "SKSGPU_SLURM_QOS_SMALL=debug\nSKSGPU_MODULES=apptainer\n"
    )
    for k in (
        "SKSGPU_SLURM_ACCOUNT",
        "SKSGPU_SLURM_PARTITION_GPU",
        "SKSGPU_SLURM_QOS_SMALL",
        "SKSGPU_MODULES",
        "SKSGPU_DATA",
        "SKSGPU_LOCAL",
    ):
        monkeypatch.delenv(k, raising=False)
    assert main(["--env-file", str(env), "submit", "--tier", "S", "--step", "all", "--dry-run"]) == 0
    jobs = tmp_path / "data" / "sksgpu" / "results" / "S" / "jobs"
    # The models in one CPU job, then one GPU array task per dataset, then the benchmarks.
    prep = (jobs / "sksgpu-prep-S.sbatch").read_text()
    assert "sksgpu arrays --tier S" in prep and "sksgpu sky --tier S" in prep and "--partition" not in prep
    sim = (jobs / "sksgpu-sim-S.sbatch").read_text()
    assert "#SBATCH --partition=gpu" in sim and "#SBATCH --qos=debug" in sim
    assert "#SBATCH --dependency=afterok:<prep job id>" in sim
    assert "#SBATCH --array=0-1" in sim and "%A_%a.out" in sim  # the two smoke datasets
    # The costlier (substations) first; each task picks its dataset by index.
    assert "names=(smoke_ch4_t4 smoke_nosub_ch4_t4)" in sim
    assert 'sim --tier S --dataset "${names[$SLURM_ARRAY_TASK_ID]}"' in sim
    assert "module load apptainer" in sim
    assert ".venv/bin/sksgpu" in sim  # jobs call the venv directly; no uv needed on nodes
    gpu = (jobs / "sksgpu-S-gpu.sbatch").read_text()
    assert "#SBATCH --dependency=afterok:<sim job id>" in gpu
    # A dataset simulated with the current sky and noise isn't simulated again.
    from sksgpu import cli

    monkeypatch.setattr(cli, "sim_sky_sha", lambda c: "sky1")
    datasets = tmp_path / "data" / "sksgpu" / "datasets"
    datasets.mkdir(parents=True)
    for name, sha in (("smoke_nosub_ch4_t4", "sky1"), ("smoke_ch4_t4", "old")):
        done = {"sky_sha": sha, "corruption": {"noise_rms_jy": 0.0}}
        (datasets / f"{name}.done").write_text(json.dumps(done))
    assert main(["--env-file", str(env), "submit", "--tier", "S", "--step", "all", "--dry-run"]) == 0
    sim = (jobs / "sksgpu-sim-S.sbatch").read_text()
    assert "names=(smoke_ch4_t4)" in sim and "#SBATCH --array=0-0" in sim
    cpu = (jobs / "sksgpu-S-cpu.sbatch").read_text()
    assert "--partition" not in cpu and "--exclusive" not in cpu
    # The smoke test: simulation, then CPU and GPU arrays (one task per run, each run once), then the table.
    for f in jobs.glob("*.sbatch"):
        f.unlink()
    assert main(["--env-file", str(env), "submit", "--step", "smoke", "--synthetic-sky", "--dry-run"]) == 0
    sim = (jobs / "sksgpu-sim-S.sbatch").read_text()
    assert "sksgpu sky --tier S --sky synthetic" in sim and "sksgpu sim --tier S" in sim
    for dev in ("cpu", "gpu"):
        arr = (jobs / f"sksgpu-S-{dev}.sbatch").read_text()
        assert "#SBATCH --dependency=afterok:<sim job id>" in arr
        from sksgpu.planner import build_plan

        ids = [s.run_id for s in build_plan(cfg, "S", device=dev).specs]
        # One task per run not done yet (none are), each picking its run id.
        assert f"#SBATCH --array=0-{len(ids) - 1}" in arr and f"ids=({' '.join(ids)})" in arr
        assert '--run-id "${ids[$SLURM_ARRAY_TASK_ID]}" --repeats 1 --warmup 0' in arr
    cpu = (jobs / "sksgpu-S-cpu.sbatch").read_text()
    assert "--partition" not in cpu  # CPU runs go to the CPU partition (the cluster default here)
    summary = (jobs / "sksgpu-smoke-summary.sbatch").read_text()
    assert "#SBATCH --dependency=afterany:<cpu array id>:<gpu array id>" in summary
    assert "sksgpu smoke --summary" in summary


def test_module_list_and_venv_check(cfg, tmp_path, monkeypatch):
    assert slurm.module_list({"modules": "apptainer cuda/12.6"}) == ["apptainer", "cuda/12.6"]
    assert slurm.module_list({"modules": ["apptainer"]}) == ["apptainer"]
    assert slurm.module_list({"modules": "${UNSET}"}) == []
    monkeypatch.delenv("SKSGPU_MODULES", raising=False)
    assert slurm.module_list(Config.load().cluster) == []  # none by default
    # venv check: missing venv, venv under $HOME, venv elsewhere.
    home, work = tmp_path / "home", tmp_path / "work"
    monkeypatch.setenv("HOME", str(home))
    repo = work / "repo"
    assert "uv sync" in slurm.venv_python_problem(repo)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (home / "py").mkdir(parents=True)
    (home / "py" / "python3").write_text("")
    (repo / ".venv" / "bin" / "python").symlink_to(home / "py" / "python3")
    assert "UV_PYTHON_INSTALL_DIR" in slurm.venv_python_problem(repo)
    (repo / ".venv" / "bin" / "python").unlink()
    (work / "py").mkdir()
    (work / "py" / "python3").write_text("")
    (repo / ".venv" / "bin" / "python").symlink_to(work / "py" / "python3")
    assert slurm.venv_python_problem(repo) is None
    for k in (
        "SKSGPU_SLURM_ACCOUNT",
        "SKSGPU_DATA",
        "SKSGPU_LOCAL",
        "SKSGPU_SLURM_QOS_SMALL",
        "SKSGPU_MODULES",
    ):
        os.environ.pop(k, None)


def test_site_profile_and_local_overlays(tmp_path, monkeypatch):
    import shutil

    from sksgpu.config import default_config_dir

    conf = tmp_path / "config"
    shutil.copytree(default_config_dir(), conf, ignore=shutil.ignore_patterns("site.yaml", "*.local.yaml"))
    (conf / "site.yaml").write_text(
        "cluster:\n  qos_small: debug\n  gpu: {partition: h100}\nstorage:\n  fast: ${SITE_LOCAL:-/nvme}\n"
    )
    (conf / "skymodel.local.yaml").write_text("columns:\n  ra_deg: RA_local\n")
    monkeypatch.setenv("SKSGPU_ENV_FILE", str(tmp_path / "none.env"))
    (tmp_path / "none.env").write_text("")
    monkeypatch.delenv("SKSGPU_SITE", raising=False)
    monkeypatch.setenv("SKSGPU_OVERLAYS", "1")
    c = Config.load(conf)
    assert c.cluster["qos_small"] == "debug"
    assert c.cluster["gpu"]["partition"] == "h100"
    assert c.cluster["gpu"]["gres"] == "gpu:1"  # deep merge keeps what the site doesn't set
    assert c.storage["fast"] == "/nvme"
    assert c.skymodel["columns"]["ra_deg"] == "RA_local"
    assert c.skymodel["columns"]["dec_deg"]  # the rest of the tracked schema is kept
    assert [p.name for p in c.overlays] == ["site.yaml", "skymodel.local.yaml"]
    # SKSGPU_SITE points elsewhere (and must exist); SKSGPU_OVERLAYS=0 ignores them all.
    other = tmp_path / "other.yaml"
    other.write_text("cluster:\n  qos_small: other\n")
    monkeypatch.setenv("SKSGPU_SITE", str(other))
    assert Config.load(conf).cluster["qos_small"] == "other"
    monkeypatch.setenv("SKSGPU_SITE", str(tmp_path / "missing.yaml"))
    with pytest.raises(ConfigError, match="site profile"):
        Config.load(conf)
    monkeypatch.setenv("SKSGPU_OVERLAYS", "0")
    plain = Config.load(conf)
    assert plain.overlays == [] and plain.cluster["qos_small"] != "debug"


def test_site_directory(tmp_path, monkeypatch, cfg):
    """SKSGPU_SITE as a directory: site.yaml, *.local.yaml and .env from there, carried into jobs."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "site.yaml").write_text("cluster:\n  qos_small: sitedir\n")
    (site / "skymodel.local.yaml").write_text("columns:\n  ra_deg: RA_site\n")
    (site / ".env").write_text("SKSGPU_SLURM_ACCOUNT=siteacct\nSKSGPU_TEST_SITE_VAR=1\n")
    for k in ("SKSGPU_ENV_FILE", "SKSGPU_SLURM_ACCOUNT", "SKSGPU_TEST_SITE_VAR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SKSGPU_SITE", str(site))
    monkeypatch.setenv("SKSGPU_OVERLAYS", "1")
    c = Config.load()
    assert c.env_file == site / ".env" and c.cluster["account"] == "siteacct"
    assert c.cluster["qos_small"] == "sitedir" and c.skymodel["columns"]["ra_deg"] == "RA_site"
    assert [p.name for p in c.overlays] == ["site.yaml", "skymodel.local.yaml"]
    text = slurm.render_job(c, slurm.array_job(c, "S", "cpu", tmp_path))
    assert f"export SKSGPU_SITE={site}" in text and f"export SKSGPU_ENV_FILE={site / '.env'}" in text
    # A mirror of the code carries copies of the overlays and stops pointing at the site dir.
    m = c.with_overrides({"tools": {"storage": {"archive": str(tmp_path / "arch")}}})
    dest, setup = slurm.mirror_code(m)
    assert (dest / "config" / "site.yaml").read_text() == (site / "site.yaml").read_text()
    assert (dest / "config" / "skymodel.local.yaml").exists() and (dest / ".env").exists()
    assert "unset SKSGPU_SITE" in setup
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_TEST_SITE_VAR"):
        os.environ.pop(k, None)


def test_submit_arrays_lists_only_runs_not_done(cfg, tmp_path, monkeypatch):
    from sksgpu import cli
    from sksgpu.planner import build_plan

    env = tmp_path / "t.env"
    env.write_text(f"SKSGPU_SLURM_ACCOUNT=abc\nSKSGPU_DATA={tmp_path}/data\n")
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_DATA", "SKSGPU_SLURM_QOS_SMALL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    gpu = [s.run_id for s in build_plan(cfg, "S", device="gpu").specs]
    res = tmp_path / "data" / "sksgpu" / "results" / "S"
    res.mkdir(parents=True)
    recs = [
        *[{"run_id": gpu[0], "status": "ok", "valid": True, "repeat": i} for i in range(3)],  # done
        {"run_id": gpu[1], "status": "timeout", "budget_s": 82800.0},  # a timeout at the limit: a result
        {"run_id": gpu[2], "status": "ok", "valid": False},  # invalid: run again
        {"run_id": gpu[3], "status": "failed"},  # failed: run again
    ]
    (res / "results-gpu-x.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert cli.main(["--env-file", str(env), "submit", "--tier", "S", "--device", "gpu", "--dry-run"]) == 0
    arr = (res / "jobs" / "sksgpu-S-gpu.sbatch").read_text()
    left = gpu[2:]
    assert f"ids=({' '.join(left)})" in arr and f"#SBATCH --array=0-{len(left) - 1}" in arr


def test_run_id_runs_only_that_run(cfg, env_dirs, tmp_path, monkeypatch, capsys):
    from sksgpu import cli
    from sksgpu.config import ConfigError
    from sksgpu.planner import build_plan

    monkeypatch.setattr(cli, "results_dir", lambda c, t: tmp_path)
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    cfg = Config.load()  # with the storage variables set
    rid = build_plan(cfg, "S", device="cpu").specs[0].run_id
    cli.run_plan(cfg, "S", device="cpu", dry_run=True, run_ids=[rid])
    out = capsys.readouterr().out
    assert out.count("[dry-run]") == 1 and rid in out
    with pytest.raises(ConfigError, match="not runs of tier S"):
        cli.run_plan(cfg, "S", device="cpu", dry_run=True, run_ids=["nope"])


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("ska_ost_array_config") is None,
    reason="needs ska-ost-array-config",
)
def test_tier_l_tasks_get_a_week(cfg, tmp_path, monkeypatch):
    from sksgpu import cli

    env = tmp_path / "t.env"
    env.write_text(f"SKSGPU_SLURM_ACCOUNT=abc\nSKSGPU_DATA={tmp_path}/data\n")
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_DATA", "SKSGPU_SLURM_QOS_SMALL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    assert cli.main(["--env-file", str(env), "submit", "--tier", "L", "--step", "arrays", "--dry-run"]) == 0
    jobs = tmp_path / "data" / "sksgpu" / "results" / "L" / "jobs"
    for dev in ("cpu", "gpu"):
        text = (jobs / f"sksgpu-L-{dev}.sbatch").read_text()
        assert "#SBATCH --time=7-00:00:00" in text
        assert "#SBATCH --cpus-per-task=64" in text and "#SBATCH --mem=450G" in text
    # Tier M keeps the devices' 24 h, and L runs get 7 days less an hour.
    assert cli.tier_limit_s(cfg, "L") == 601200 and cli.tier_limit_s(cfg, "M") == 82800


def test_submit_leaves_out_runs_still_queued_in_earlier_arrays(cfg, tmp_path, monkeypatch, capsys):
    from sksgpu import cli, monitor
    from sksgpu.planner import build_plan

    env = tmp_path / "t.env"
    env.write_text(f"SKSGPU_SLURM_ACCOUNT=abc\nSKSGPU_DATA={tmp_path}/data\n")
    for k in ("SKSGPU_SLURM_ACCOUNT", "SKSGPU_DATA", "SKSGPU_SLURM_QOS_SMALL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    gpu = [s.run_id for s in build_plan(cfg, "S", device="gpu").specs]
    jobs = tmp_path / "data" / "sksgpu" / "results" / "S" / "jobs"
    jobs.mkdir(parents=True)
    # An earlier array with its run ids recorded: task 0 (gpu[0]) still pending, task 1
    # (gpu[1]) gone from the queue (it failed before writing anything): to run again.
    # An older array without recorded ids: task 1 (gpu[3]) running, read from Slurm's script.
    subs = [
        {"step": "arrays", "jobs": [{"id": "100", "name": "sksgpu-S-gpu", "array": 2, "run_ids": gpu[:2]}]},
        {"step": "arrays", "jobs": [{"id": "200", "name": "sksgpu-S-gpu", "array": 2}]},
    ]
    (jobs / "submitted.jsonl").write_text("".join(json.dumps(s) + "\n" for s in subs))
    calls = []

    def ask(cmd):
        calls.append(cmd[0])
        if cmd[0] == "squeue":
            return "100_0|PENDING\n200_1|RUNNING\n999_0|PENDING\n", None
        if cmd[:3] == ["scontrol", "write", "batch_script"] and cmd[3] == "200":
            return f"#!/bin/bash\nids=({gpu[2]} {gpu[3]}) && sksgpu run --run-id x\n", None
        return "", "unexpected"

    monkeypatch.setattr(monitor, "_ask", ask)
    monkeypatch.setattr(monitor.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert monitor.queued_run_ids(jobs, "S") == (
        {gpu[0]: "100_0 pending", gpu[3]: "200_1 running"},
        [],
        None,
    )
    assert cli.main(["--env-file", str(env), "submit", "--tier", "S", "--step", "arrays", "--device", "gpu",
                     "--dry-run"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "2 runs already queued or running in earlier arrays: left out" in out
    arr = (jobs / "sksgpu-S-gpu.sbatch").read_text()
    left = [r for r in gpu if r not in (gpu[0], gpu[3])]
    assert f"ids=({' '.join(left)})" in arr
    here = Config.load()  # with the test's data directory (set from the env file)
    st = cli.run_states(here, "S", build_plan(here, "S", device="gpu").specs)
    assert st[gpu[0]]["state"] == "queued" and st[gpu[0]]["reason"] == "array task 100_0 pending"
    assert st[gpu[1]]["state"] == "to run"

    # Slurm not answering: nothing is taken as queued, and submit says so.
    monkeypatch.setattr(monitor, "_ask", lambda cmd: ("", "squeue didn't answer within 30 s"))
    assert monitor.queued_run_ids(jobs, "S") == ({}, [], "squeue didn't answer within 30 s")
    assert cli.main(["--env-file", str(env), "submit", "--tier", "S", "--step", "arrays", "--device", "gpu",
                     "--dry-run"]) == 0  # fmt: skip
    assert "couldn't ask Slurm what is queued" in capsys.readouterr().out
    assert f"ids=({' '.join(gpu)})" in (jobs / "sksgpu-S-gpu.sbatch").read_text()


def test_task_lines_and_script_ids():
    from sksgpu.monitor import parse_task_lines, script_run_ids

    assert parse_task_lines("5_3|PENDING\n7|RUNNING\n5_[4-6]|PENDING\n") == {("5", 3): "PENDING"}
    assert script_run_ids("set -e\nids=(a1 b2 c3) && run") == ["a1", "b2", "c3"]
    assert script_run_ids("no array here") is None


def test_outputs_follow_a_dataset_staged_on_the_spill_directory(cfg, env_dirs, tmp_path, monkeypatch):
    from sksgpu import cli, runner, storage, store
    from sksgpu.planner import build_plan

    monkeypatch.setattr(cli, "results_dir", lambda c, t: tmp_path / "res")
    monkeypatch.setattr(cli, "dataset_stamps", lambda c, s: {})
    monkeypatch.setattr(store, "connect", lambda c: (_ for _ in ()).throw(OSError("no db")))
    spill = tmp_path / "spill" / "123-d"

    class Spilled:  # the dataset didn't fit on local disk
        def __init__(self, *a, **k):
            self.where = {}

        def stage(self, name, factor):
            self.where[name] = ("scratch", spill / f"{name}.ms")
            return spill / f"{name}.ms"

        def unstage(self, name):
            pass

    seen = []
    monkeypatch.setattr(storage, "Stager", Spilled)
    monkeypatch.setattr(runner, "execute", lambda spec, ctx, *a, **k: seen.append(ctx.work_dir) or [])
    cfg = Config.load()
    rid = next(s.run_id for s in build_plan(cfg, "S", device="cpu").specs if s.dataset)
    cli.run_plan(cfg, "S", device="cpu", run_ids=[rid])
    assert seen == [spill / "runs"]  # not the node's local disk
