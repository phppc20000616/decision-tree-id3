import numpy as np
from src import run
import os
import json


datasets = {
    x: os.path.join('data', x)
    for x in os.listdir('data') if x.endswith('.csv')
}


def test_decision_tree_binary_predict():
    from src.decision_tree import DecisionTree, Node
    attribute_names = ['Outlook', 'Temp', 'Wind']
    decision_tree = DecisionTree(attribute_names=attribute_names)
    root = Node(
        attribute_name="Outlook", attribute_index=0,
        split_value=0.5, branches=[])

    left = Node(
        attribute_name="Temp", attribute_index=1,
        split_value=0.5, branches=[])

    left_left = Node(
        attribute_name=None, attribute_index=None,
        return_value=1, branches=[])

    left_right = Node(
        attribute_name=None, attribute_index=None,
        return_value=0, branches=[])

    right = Node(
        attribute_name=None, attribute_index=None,
        return_value=1, branches=[])

    left.branches = [left_left, left_right]
    root.branches = [left, right]
    decision_tree.tree = root
    examples = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 1, 1]])
    predictions = decision_tree.predict(examples)
    ground_truth = np.array([[1], [0], [1], [1], [0]])

    np.testing.assert_allclose(predictions, ground_truth)


def test_decision_tree_continuous_predict():
    from src.decision_tree import DecisionTree, Node
    attribute_names = ['Wind', 'Temp', 'Outlook']
    examples = np.array([[1, 79.21, 1], [2, 90.56, 0], [7, 88.36, 1], [5, 84.02, 0], [1, 43.77, 0]])
    decision_tree = DecisionTree(attribute_names=attribute_names)
    root = Node(
        attribute_name="Wind", attribute_index=0,
        split_value=np.median(examples[:, 0]), branches=[])

    left = Node(
        attribute_name="Temp", attribute_index=1,
        split_value=np.median(examples[:, 1]), branches=[])

    left_left = Node(
        attribute_name=None, attribute_index=None,
        return_value=1, branches=[])

    left_right = Node(
        attribute_name=None, attribute_index=None,
        return_value=0, branches=[])

    right = Node(
        attribute_name=None, attribute_index=None,
        return_value=0, branches=[])

    left.branches = [left_left, left_right]
    root.branches = [left, right]
    decision_tree.tree = root

    predictions = decision_tree.predict(examples)
    ground_truth = np.array([[1], [0], [0], [0], [1]])

    np.testing.assert_allclose(predictions, ground_truth)


def test_decision_tree_base_cases():
    from src.decision_tree import DecisionTree, Node

    # Easy dataset (all labels are the same)
    X1 = np.random.randint(0, 2, size=(10, 4))
    Y1 = np.ones((10, 1))
    attributes = np.arange(4)
    model = DecisionTree(attributes)
    model.fit(X1, Y1)
    msg = "When given dataset with only one label, only build a single leaf"
    assert len(model.tree.branches) == 0, msg
    msg = "When given dataset with only 1 labels, just return 1"
    assert model.tree.return_value == 1, msg

    # Dataset with zero rows: just return default
    X2 = np.ones((0, 4))
    Y2 = np.random.randint(0, 2, size=(0, 1))
    attributes = np.arange(4)

    model = DecisionTree(attributes)
    model.fit(X2, Y2, default=0)
    msg = "When given dataset with no rows, only build a single leaf"
    assert len(model.tree.branches) == 0, msg
    msg = "When given dataset with no rows, return default"
    assert model.tree.return_value == 0, msg

    model = DecisionTree(attributes)
    model.fit(X2, Y2, default=1)
    msg = "When given dataset with no rows, return default"
    assert model.tree.return_value == 1, msg

    # Dataset with zero cols: just return mode
    X3 = np.ones((10, 0))
    Y3 = np.concatenate([np.ones((6, 1)), np.zeros((4, 1))], axis=0)
    attributes = []

    model = DecisionTree(attributes)
    model.fit(X3, Y3, default=0)
    msg = "When given dataset with no rows, only build a single leaf"
    assert len(model.tree.branches) == 0, msg
    msg = "When given dataset with no cols, return mode"
    assert model.tree.return_value == 1, msg
    model = DecisionTree(attributes)
    model.fit(X3, Y3, default=1)
    msg = "When given dataset with no cols, return mode"
    assert model.tree.return_value == 1, msg


def help_decision_tree_run(order):
    goals = {
        'xor-easy.csv': {1.0: 1.0},
        'xor-hard.csv': {1.0: 0.8, 0.8: 1.0},
        'xor-noise.csv': {1.0: 1.0, 0.8: 0.75, 0.9: 0.5},
        'ivy-league.csv': {1.0: 1.0, 0.8: 0.6,},
        'majority-rule.csv': {1.0: 1.0, 0.8: 0.7,},
        'circles-hard.csv': {1.0: 0.7,},
        'circles-easy.csv': {1.0: 0.8,},
        'blobs.csv': {1.0: 0.8, 0.8: 0.9,},
    }

    learner_type = 'decision_tree'
    for key in order:
        for fraction, goal in goals[key].items():
            accuracy, learner = run(datasets.get(key), learner_type, fraction)
            message = f"On {key} dataset with fraction {fraction}, "
            message += f"expected {goal:.2f} but got {accuracy:.3f}"
            print(message)
            if accuracy < goal:
                print("Failed test with model:")
                learner.visualize()
                assert accuracy >= goal, message


def test_decision_tree_run1():
    order = [
        'xor-easy.csv',
        'ivy-league.csv',
        'blobs.csv',
        'circles-easy.csv',
    ]

    help_decision_tree_run(order)


def test_decision_tree_run2():
    order = [
        'majority-rule.csv',
        'xor-hard.csv',
        'xor-noise.csv',
        'circles-hard.csv',
    ]

    help_decision_tree_run(order)
