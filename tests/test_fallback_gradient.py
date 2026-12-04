"""Check the standalone NumPy fixture's backpropagation against finite differences."""

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import unittest
import threading

import numpy as np


def load_fallback_class():
    # The CLI runner parses arguments and writes files at import time. Load
    # only the class under test so the numerical check has no CLI side effects.
    path = Path(__file__).with_name("run_neural_tests.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    network_class, = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "NumpyNeuralNetwork"
    ]
    namespace = {"np": np}
    exec(compile(ast.Module(body=[network_class], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["NumpyNeuralNetwork"]


class FallbackGradientTests(unittest.TestCase):
    def test_hidden_weight_step_matches_finite_difference(self):
        model = load_fallback_class()({
            "layers": [{"size": 2}, {"size": 2}, {"size": 1}],
            "learningRate": 0.1,
            "activationFunction": "relu",
        })
        model.weights = [np.array([[0.2, 0.4], [0.3, 0.2]]), np.array([[0.5], [0.8]])]
        model.biases = [np.array([0.2, 0.1]), np.array([0.15])]
        inputs = np.array([1.0, 0.6])
        targets = np.array([0.2])

        def loss():
            prediction = model.predict(inputs)
            return np.mean((prediction - targets) ** 2)

        epsilon = 1e-6
        expected = model.weights[0].copy()
        for index, value in np.ndenumerate(expected):
            model.weights[0][index] = value + epsilon
            above = loss()
            model.weights[0][index] = value - epsilon
            below = loss()
            model.weights[0][index] = value
            derivative = (above - below) / (2 * epsilon)
            expected[index] -= model.learning_rate * derivative

        model.train_sample(inputs, targets)
        np.testing.assert_allclose(model.weights[0], expected, rtol=0, atol=1e-8)

    def test_text_embeddings_preserve_legacy_vectors_and_global_rng(self):
        path = Path(__file__).with_name("run_neural_tests.py")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        encoder, = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "encode_text"
        ]
        state, = [
            node for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_TEXT_EMBEDDING_RNG"
                    for target in node.targets)
        ]
        namespace = {"np": np, "threading": threading, "EMBEDDINGS": {}}
        exec(compile(ast.Module(body=[state, encoder], type_ignores=[]), str(path), "exec"), namespace)

        examples = {}
        for fixture in ("TRAINING_DATA", "test_cases"):
            rows, = [
                node.value for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == fixture for target in node.targets)
            ]
            examples[fixture] = [
                ast.literal_eval(value)
                for row in rows.elts
                for key, value in zip(row.keys, row.values)
                if ast.literal_eval(key) == "input"
            ]
        self.assertEqual(len(examples["TRAINING_DATA"]), 12)
        self.assertEqual(len(examples["test_cases"]), 7)
        initial_state = np.random.get_state()
        try:
            for text in examples["TRAINING_DATA"] + examples["test_cases"]:
                with self.subTest(text=text):
                    legacy = np.random.RandomState(sum(map(ord, text))).rand(768)
                    legacy /= np.linalg.norm(legacy)
                    np.testing.assert_array_equal(namespace["encode_text"](text), legacy)
            fixture = examples["TRAINING_DATA"] + examples["test_cases"]
            barrier = threading.Barrier(4)

            def threaded(offset):
                barrier.wait(timeout=10)
                for text in fixture[offset:] + fixture[:offset]:
                    legacy = np.random.RandomState(sum(map(ord, text))).rand(768)
                    legacy /= np.linalg.norm(legacy)
                    np.testing.assert_array_equal(namespace["encode_text"](text), legacy)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(threaded, range(4)))

            invalid = chr(0x10FFFF) * 4000
            with self.assertRaisesRegex(ValueError, "Seed must be between"):
                namespace["encode_text"](invalid)
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaisesRegex(ValueError, "Seed must be between"):
                    pool.submit(namespace["encode_text"], invalid).result()
            legacy = np.random.RandomState(sum(map(ord, fixture[0]))).rand(768)
            legacy /= np.linalg.norm(legacy)
            np.testing.assert_array_equal(namespace["encode_text"](fixture[0]), legacy)
            current_state = np.random.get_state()
            self.assertEqual(current_state[0], initial_state[0])
            np.testing.assert_array_equal(current_state[1], initial_state[1])
            self.assertEqual(current_state[2:], initial_state[2:])
        finally:
            np.random.set_state(initial_state)
