"""Yalnızca sağlam görüntülerden belirlenen eşik için testler."""

import numpy as np
import pytest

from anomaly_lab.calibrate import evaluate, threshold_for_false_alarm_rate


@pytest.mark.parametrize("n", [20, 41, 64, 100])
def test_threshold_keeps_false_alarms_at_or_below_target(n):
    good = np.random.default_rng(n).random(n)
    t = threshold_for_false_alarm_rate(good, 0.05)
    assert np.mean(good >= t) <= 0.05
    assert np.mean(good >= np.nextafter(t, -np.inf) - 1e-9) > 0.05 or np.floor(0.05 * n) == 0 \
        or np.sum(good >= t) == np.floor(0.05 * n)       # ve bu koşulu sağlayan en düşük eşik


def test_zero_target_means_above_the_highest_good_score():
    assert threshold_for_false_alarm_rate([0.1, 0.4, 0.3], 0.0) > 0.4


def test_evaluate_counts():
    r = evaluate([0.1, 0.6, 0.4, 0.9], [0, 0, 1, 1], 0.5)
    assert r == {"recall": 0.5, "false_alarm_rate": 0.5, "precision": 0.5, "f1": 0.5,
                 "missed_defects": 1, "false_alarms": 1}
