import json

import pytest

from src import explainers


@pytest.fixture(scope="module")
def payloads():
    return explainers.build_payloads()


def test_every_mode_has_a_payload_and_renders(payloads):
    for mode in explainers.MODES:
        html = explainers.player_html(mode, payloads[mode])
        assert "__DATA__" not in html and "__MODE__" not in html
        assert f'const MODE = "{mode}"' in html
        json.dumps(payloads[mode])  # serialisable


def test_unknown_mode_is_refused(payloads):
    with pytest.raises(ValueError):
        explainers.player_html("nope", {})


def test_zscore_example_is_the_flagged_spike_on_leftovers(payloads):
    z = payloads["zscore"]
    i = z["SPIKE"]
    assert (z["r"][i] - z["mu"][i]) / z["sd"][i] >= z["k"]
    # The warm-up tripped the raw z-score but not the z-score on leftovers.
    assert z["wu_raw_z"] >= z["k"] > z["wu_z"]


def test_seasonal_example_flags_the_warm_night_and_the_holiday(payloads):
    s = payloads["seasonal"]
    assert s["night_seasonal"] > s["night_n"] / 2
    t = s["T"]
    assert abs(s["v"][t] - s["exp"][t]) / s["scale"] >= s["k"]
    assert s["hol"]["n"] > 0   # the documented blind spot


def test_iforest_example_isolates_the_night_reading_faster(payloads):
    f = payloads["iforest"]
    assert f["leftT"][-1] == 1 and f["leftN"][-1] == 1
    assert f["avgT"] < f["avgN"]
    assert f["scoreT"] >= f["tau"] > f["scoreMed"]


def test_constant_example_first_flag_is_one_window_after_the_freeze(payloads):
    c = payloads["constant"]
    assert c["FIRST"] - c["START"] == c["window"]
    assert c["range"][c["FIRST"]] == 0
    assert c["range"][c["BEFORE"]] > 0
