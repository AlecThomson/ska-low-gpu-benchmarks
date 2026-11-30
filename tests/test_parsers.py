from __future__ import annotations

from sksgpu.parsers import hms_to_s, parse, parse_dp3, parse_json_last, parse_wsclean

WSCLEAN_TAIL = """
Writing dirty image...
Inversion: 00:01:02.50, prediction: 00:00:10, deconvolution: 00:00:00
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
