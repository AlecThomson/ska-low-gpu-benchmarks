from __future__ import annotations

from sksgpu.parsers import hms_to_s, parse, parse_dp3, parse_json_last, parse_wsclean

WSCLEAN_TAIL = """
Writing dirty image...
Inversion: 00:01:02.50, prediction: 00:00:10, deconvolution: 00:00:00
"""

# WSClean 3.8 with -log-time (IDG GPU clean, tier M)
WSCLEAN38_TAIL = """
2026-Dec-11 01:38:56.952958 3 major iterations were performed.
2026-Dec-11 01:39:03.151468 Cleaning up temporary files...
2026-Dec-11 01:39:03.311762 Job timings of the whole run (wall time 350.030 s):
2026-Dec-11 01:39:03.311774   job type        jobs   wall (s)  total run (s)  longest (s)
2026-Dec-11 01:39:03.311775   deconvolution      3    220.863        220.863      127.078
2026-Dec-11 01:39:03.311775   invert             4     63.270         63.270       16.067
2026-Dec-11 01:39:03.311776   predict            3     40.354         40.354       13.590
2026-Dec-11 01:39:03.311777   psf                1     11.798         11.798       11.798
2026-Dec-11 01:39:03.311778   reorder            1      6.437          6.437        6.437
2026-Dec-11 01:39:03.311778   restore images     1      0.502          0.502        0.502
2026-Dec-11 01:39:03.311779   write model        1      0.070          0.070        0.070
2026-Dec-11 01:39:03.311780   wall: wall-clock time in which at least one job of the type ran; ...
        Command being timed: "wsclean -size 4096 4096"
        Exit status: 0
"""

DP3_TAIL = """
Total DP3 time     23.70 real    80.50 user     1.20 system
   9.3% DP3Input msin
  57.5% DDECal ddecal
  33.2% DP3Output msout
"""


def test_hms():
    assert hms_to_s("00:01:02.5") == 62.5
    assert hms_to_s("01:02") == 62.0
    assert hms_to_s("abc") is None


def test_wsclean():
    out = parse_wsclean(WSCLEAN_TAIL)
    assert out == {"inversion_s": 62.5, "prediction_s": 10.0, "deconvolution_s": 0.0}


def test_wsclean_38_job_timings():
    out = parse_wsclean(WSCLEAN38_TAIL)
    assert out["total_s"] == 350.03
    assert out["deconvolution_s"] == 220.863 and out["deconvolution_jobs"] == 3
    assert out["invert_s"] == 63.27 and out["invert_jobs"] == 4
    assert out["predict_s"] == 40.354
    assert out["psf_s"] == 11.798
    assert out["reorder_s"] == 6.437
    assert out["restore_images_s"] == 0.502
    assert out["write_model_s"] == 0.07
    assert len(out) == 15  # total + 7 stages x (time, jobs): nothing from the lines after


def test_wsclean_38_without_timestamps():
    plain = "\n".join(line[27:] if line.startswith("2026") else line for line in WSCLEAN38_TAIL.splitlines())
    assert parse_wsclean(plain) == parse_wsclean(WSCLEAN38_TAIL)


def test_gaincal_iterations():
    out = parse_dp3(
        "Total DP3 time 0.2 real 0.1 user 0.0 system\n"
        "        Converged: 3, stalled: 0, non converged: 1, failed: 0\n"
        "        Iters converged: 40, stalled: 0, non converged: 200, failed: 0\n"
    )
    assert out["solves_converged"] == 3 and out["solves_not_converged"] == 1
    assert out["iterations_mean"] == (3 * 40 + 200) / 4 and out["iterations_max"] == 200


def test_dp3_iterations():
    out = parse_dp3("Total DP3 time 0.18 real 0.06 user 0.05 system\n  Iterations taken: [51, 12]\n")
    assert out["iterations_max"] == 51 and out["iterations_mean"] == 31.5


def test_dp3():
    out = parse_dp3(DP3_TAIL)
    assert out["total_s"] == 23.7
    assert abs(out["step_ddecal_s"] - 0.575 * 23.7) < 1e-9


def test_json_last_and_unknown_parser_never_raises():
    assert parse_json_last('noise\n{"grid_s": 1.5, "impl": "x"}\n') == {"grid_s": 1.5}
    assert parse("wsclean", "garbage") == {}
    assert isinstance(parse("no-such-parser", "x took 3 s"), dict)
