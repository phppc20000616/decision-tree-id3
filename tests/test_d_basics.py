import numpy as np
from src import run
import os
import json

datasets = {
    x: os.path.join('data', x)
    for x in os.listdir('data') if x.endswith('.csv')
}


def test_predict_mode():
    goals = {
      'ivy-league.csv': {1.0: 0.5},
      'majority-rule.csv': {1.0: 0.6},
      'circles-easy.csv': {1.0: 0.6},
      'blobs.csv': {1.0: 0.55},
    }

    learner_type = 'predict_mode'
    for key in goals:
        for fraction, goal in goals[key].items():
            accuracy, learner = run(datasets.get(key), learner_type, fraction)
            message = f"On {key} dataset with fraction {fraction}, "
            message += f"expected {goal:.2f} but got {accuracy:.3f}"
            if accuracy < goal:
                print("Failed test with model:")
                learner.visualize()
                assert accuracy >= goal, message


def test_information_gain_discrete():
    from src import load_data
    from src import information_gain

    _features, _targets, _attribute_names = load_data('data/play-tennis.csv')

    good = []
    for feature in ["Humidity", "Outlook"]:
        idx = _attribute_names.index(feature)
        good.append(round(information_gain(_features, idx, _targets), 3))

    bad = []
    for feature in ["Wind", "Temperature"]:
        idx = _attribute_names.index(feature)
        bad.append(round(information_gain(_features, idx, _targets), 3))

    assert good[0] >= good[1] > bad[0] >= bad[1], good + bad

    good = np.array(good).reshape(2, 1)
    bad = np.array(bad).reshape(1, 2)
    assert np.all(good > bad), (good - bad)


def test_information_gain_continuous():
    from src import load_data
    from src import information_gain

    _features, _targets, _attribute_names = load_data('data/circles-easy.csv')
    iGX1 = information_gain(_features, 0, _targets)
    iGX2 = information_gain(_features, 1, _targets)

    assert iGX1 > iGX2, f"Expected iGX1={iGX1:.3f} > iGX2={iGX2:.3f}"

    _features, _targets, _attribute_names = load_data('data/noisy.csv')
    iGX1 = information_gain(_features, 0, _targets)
    iGX2 = information_gain(_features, 1, _targets)
    assert iGX1 < iGX2, f"Expected iGX1={iGX1:.3f} < iGX2={iGX2:.3f}"

    _features, _targets, _attribute_names = load_data('data/circles-hard.csv')
    iGX1 = information_gain(_features, 0, _targets)
    iGX2 = information_gain(_features, 1, _targets)

    msg = f"Expected iGX1={iGX1:.3f} and iGX2={iGX2:.3f} to be very small"
    assert iGX2 < 0.01 and iGX1 < 0.01, msg
