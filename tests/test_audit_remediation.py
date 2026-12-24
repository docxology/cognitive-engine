"""Regression tests for the standalone Particle 1 audit remediation."""

import importlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from cognitive_engine.engine import HybridCognitiveEngine
from cognitive_engine.memory import MemoryStorage
from cognitive_engine.mmm import MagicalMathModel, PatternType
from cognitive_engine.probabilistic import LLMConfigurationError, LLMInterface


REPO_ROOT = Path(__file__).resolve().parents[1]


class MemoryPersistenceTests(unittest.TestCase):
    def test_bare_relative_filename_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            previous_cwd = os.getcwd()
            os.chdir(directory)
            try:
                storage = MemoryStorage(persistence_path="memories.json")
                memory_id = storage.add("key", "value")
                self.assertTrue((Path(directory) / "memories.json").exists())
                self.assertEqual(
                    list(Path(directory).glob(".memory_store_*")),
                    []
                )
                reloaded = MemoryStorage(persistence_path="memories.json")
                self.assertEqual([node.key for node in reloaded.memories.values()], ["key"])
                self.assertTrue(reloaded.get(memory_id))
            finally:
                os.chdir(previous_cwd)

    def test_relative_directory_path_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "nested", "memories.json")
            storage = MemoryStorage(persistence_path=path)
            storage.add("key", "value")
            self.assertTrue(os.path.exists(path))
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertIn("memories", payload)


class LLMConfigurationTests(unittest.TestCase):
    def test_default_engine_fails_before_memory_write(self):
        engine = HybridCognitiveEngine()
        with self.assertRaises(LLMConfigurationError):
            engine.process("probe")
        self.assertEqual(len(engine.memory.storage.memories), 0)

    def test_injected_client_output_is_returned(self):
        engine = HybridCognitiveEngine(
            config={"llm_client": lambda prompt: {"completion": "client response"}}
        )
        result = engine.process("probe")
        self.assertEqual(result["neural_outputs"]["completion"], "client response")
        self.assertEqual(len(engine.memory.storage.memories), 1)

    def test_reason_raises_without_client(self):
        llm = LLMInterface()
        with self.assertRaises(LLMConfigurationError):
            llm.reason("probe")


class MMMPatternTests(unittest.TestCase):
    def _patterns(self, elements, pattern_type):
        model = MagicalMathModel()
        return model.find_patterns(elements, [pattern_type])

    def test_repetition(self):
        patterns = self._patterns(["alpha", "beta", "alpha"], PatternType.REPETITION)
        self.assertTrue(patterns)
        self.assertEqual(patterns[0].pattern_type, PatternType.REPETITION)

    def test_symmetry(self):
        patterns = self._patterns(["alpha", "beta", "alpha"], PatternType.SYMMETRY)
        self.assertTrue(patterns)
        self.assertEqual(patterns[0].pattern_type, PatternType.SYMMETRY)

    def test_sequence(self):
        patterns = self._patterns(["item_1", "item_2", "item_3"], PatternType.SEQUENCE)
        self.assertTrue(patterns)
        self.assertEqual(patterns[0].metadata["step"], 1)

    def test_analogy(self):
        patterns = self._patterns(
            ["spring:leaf", "spring:bloom", "summer:leaf", "summer:bloom"],
            PatternType.ANALOGY
        )
        self.assertTrue(patterns)
        self.assertEqual(patterns[0].pattern_type, PatternType.ANALOGY)

    def test_transformation(self):
        patterns = self._patterns(["before:state", "after:state"], PatternType.TRANSFORMATION)
        self.assertTrue(patterns)
        self.assertEqual(patterns[0].pattern_type, PatternType.TRANSFORMATION)

    def test_recursion(self):
        patterns = self._patterns(["task", "task_task"], PatternType.RECURSION)
        self.assertTrue(patterns)
        self.assertEqual(patterns[0].pattern_type, PatternType.RECURSION)

    def test_cross_layer_analogy(self):
        class FakeUnipixel:
            def __init__(self, element_id):
                self.id = element_id

        class FakeRegistry:
            def get_by_layer(self, layer):
                return [
                    FakeUnipixel(element_id)
                    for element_id in {0: ["sensor_temp"], 1: ["concept_temp"]}.get(layer, [])
                ]

        model = MagicalMathModel(unipixel_registry=FakeRegistry())
        patterns = model.find_cross_layer_patterns()
        analogies = [p for p in patterns if p.pattern_type == PatternType.ANALOGY]
        self.assertTrue(analogies)


class DocumentationImportTests(unittest.TestCase):
    DOCUMENTS = [
        "docs/memory.md",
        "docs/unipixel.md",
        "docs/probabilistic.md",
    ]

    def test_documented_imports_exist(self):
        pattern = re.compile(r"from\s+([\w.]+)\s+import\s+([\w, ]+)")
        for document in self.DOCUMENTS:
            text = (REPO_ROOT / document).read_text(encoding="utf-8")
            for module_name, names in pattern.findall(text):
                module = importlib.import_module(module_name)
                for name in (part.strip() for part in names.split(",")):
                    if name:
                        self.assertTrue(
                            hasattr(module, name),
                            f"{document} imports missing name {name} from {module_name}"
                        )


if __name__ == "__main__":
    unittest.main()
