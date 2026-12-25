"""Regression tests for the standalone Particle 1 audit remediation."""

import ast
import importlib
import importlib.util
import json
import os
import re
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from cognitive_engine.code_execution import CodeExecutor
from cognitive_engine.engine import HybridCognitiveEngine
from cognitive_engine.llm.perplexity_api import PerplexityAPI
from cognitive_engine.memory import MemoryRetrieval, MemoryStorage
from cognitive_engine.mmm import MagicalMathModel, PatternType
from cognitive_engine.peff import ParadiseEnergyFractalForce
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

    def test_detectors_produce_distinct_ids_for_shared_elements(self):
        model = MagicalMathModel()
        patterns = model.find_patterns(["before:state", "after:state"])
        ids = [pattern.id for pattern in patterns]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(model.patterns), len(patterns))
        self.assertEqual(model.pattern_graph.number_of_nodes(), len(patterns))
        pattern_types = {pattern.pattern_type for pattern in patterns}
        self.assertIn(PatternType.ANALOGY, pattern_types)
        self.assertIn(PatternType.TRANSFORMATION, pattern_types)


class MemoryRetrievalCacheTests(unittest.TestCase):
    def test_cache_invalidated_after_add_delete_and_clear(self):
        storage = MemoryStorage()
        retrieval = MemoryRetrieval()
        memory_id = storage.add("apple", "apple pie")
        self.assertEqual(
            [memory["value"] for memory in retrieval.query("apple", storage)],
            ["apple pie"],
        )

        storage.delete(memory_id)
        self.assertEqual(retrieval.query("apple", storage), [])

        storage.add("apple", "fresh apple")
        values = [memory["value"] for memory in retrieval.query("apple", storage)]
        self.assertEqual(values, ["fresh apple"])

        storage.clear()
        self.assertEqual(retrieval.query("apple", storage), [])


class PerplexityCacheTests(unittest.TestCase):
    def test_distinct_queries_have_distinct_cache_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            api = PerplexityAPI(api_key="test", cache_dir=directory)
            self.assertNotEqual(
                api._get_cache_path("a b"),
                api._get_cache_path("a_b"),
            )
            self.assertNotEqual(
                api._get_cache_path("x" * 100 + "one"),
                api._get_cache_path("x" * 100 + "two"),
            )

    def test_mismatched_stored_query_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            api = PerplexityAPI(api_key="test", cache_dir=directory)
            cache_path = api._get_cache_path("requested")
            payload = {
                "query": "different",
                "answer": "wrong answer",
                "sources": [],
                "timestamp": __import__("time").time(),
            }
            with open(cache_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            self.assertIsNone(api._get_from_cache("requested"))

    def test_request_timeout_is_finite_and_configurable(self):
        api = PerplexityAPI(api_key="test")
        self.assertEqual(api.timeout, 30.0)
        custom = PerplexityAPI(api_key="test", timeout=5.0)
        self.assertEqual(custom.timeout, 5.0)
        with self.assertRaises(ValueError):
            PerplexityAPI(api_key="test", timeout=0)

        response = mock.Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "answer"}}],
            "citations": [],
        }
        api.session.post = mock.Mock(return_value=response)
        api.search("query", use_cache=False)
        self.assertEqual(api.session.post.call_args.kwargs["timeout"], 30.0)


class StubSurfaceTests(unittest.TestCase):
    def test_peff_methods_do_not_return_placeholder_results(self):
        peff = ParadiseEnergyFractalForce()
        for method, args in (
            ("evaluate_ethics", ({"type": "test"},)),
            ("optimize_harmony", ({"state": "test"},)),
            ("assess_security", ({"op": "test"}, [])),
            ("process_emotion", ({"stimulus": "test"}, {"mood": "neutral"})),
        ):
            with self.subTest(method=method):
                with self.assertRaises(NotImplementedError):
                    getattr(peff, method)(*args)

    def test_code_executor_methods_raise_not_implemented(self):
        executor = CodeExecutor()
        with self.assertRaises(NotImplementedError):
            executor.execute("print('hi')")
        with self.assertRaises(NotImplementedError):
            executor.analyze("print('hi')")
        self.assertTrue(executor.register_environment({"name": "test"}))
        self.assertTrue(executor.register_repository({"name": "test"}))


class _NonWhitelistedPayload:
    pass


class TorchLoadSafetyTests(unittest.TestCase):
    def test_every_torch_load_uses_weights_only(self):
        sources = [
            REPO_ROOT / "cognitive_engine/probabilistic/neural_network.py",
            REPO_ROOT / "tests/run_neural_tests.py",
        ]
        for source in sources:
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            calls = [
                node for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ]
            self.assertTrue(calls, f"{source} has no torch.load calls")
            for call in calls:
                keywords = {keyword.arg: keyword.value for keyword in call.keywords}
                self.assertIn("weights_only", keywords, f"{source}:{call.lineno}")
                self.assertIsInstance(keywords["weights_only"], ast.Constant)
                self.assertIs(keywords["weights_only"].value, True)

    def test_committed_checkpoint_uses_only_safe_globals(self):
        import io
        import pickletools
        import zipfile

        checkpoint = REPO_ROOT / "models/neural_model.pt"
        with zipfile.ZipFile(checkpoint) as archive:
            pickle_name = next(
                name for name in archive.namelist() if name.endswith("/data.pkl")
            )
            data = archive.read(pickle_name)
        instructions = io.StringIO()
        pickletools.dis(data, out=instructions)
        globals_found = {
            line.split("'")[1]
            for line in instructions.getvalue().splitlines()
            if "GLOBAL" in line and "'" in line
        }
        allowed = {
            "collections OrderedDict",
            "torch._utils _rebuild_tensor_v2",
            "torch FloatStorage",
            "torch LongStorage",
            "torch BoolStorage",
        }
        self.assertTrue(globals_found)
        self.assertTrue(globals_found.issubset(allowed), globals_found - allowed)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_weights_only_rejects_arbitrary_objects(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "unsafe.pt")
            torch.save({"payload": _NonWhitelistedPayload()}, path)
            with self.assertRaises(Exception):
                torch.load(path, weights_only=True)


class ExampleSmokeTests(unittest.TestCase):
    def test_example_modules_import(self):
        for path in sorted((REPO_ROOT / "examples").glob("*.py")):
            with self.subTest(example=path.name):
                spec = importlib.util.spec_from_file_location(
                    f"example_{path.stem}", path
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

    def test_offline_example_configs_construct(self):
        for name in ("advanced_example.py", "simple_reasoning.py"):
            source = (REPO_ROOT / "examples" / name).read_text(encoding="utf-8")
            self.assertNotIn("'use_llm': False", source)
            self.assertIn("llm_client", source)

        engine = HybridCognitiveEngine(
            config={"llm_client": lambda prompt: {"completion": "offline"}}
        )
        self.assertEqual(
            engine.process("probe")["neural_outputs"]["completion"],
            "offline",
        )


class DocumentationImportTests(unittest.TestCase):
    DESIGN_MARKER = "non-runnable design material"
    CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
    IMPORT = re.compile(r"from\s+([\w.]+)\s+import\s+(\([^)]*\)|[^\n]+)")

    def test_documented_imports_exist(self):
        checked = []
        for document in sorted(REPO_ROOT.rglob("*.md")):
            if any(
                part in {".git", "node_modules", ".context", "coverage", "archive"}
                for part in document.parts
            ):
                continue
            text = document.read_text(encoding="utf-8")
            if self.DESIGN_MARKER in text:
                continue
            for block in self.CODE_BLOCK.findall(text):
                for module_name, names in self.IMPORT.findall(block):
                    names = names.strip().strip("()").replace("\n", ",")
                    module = importlib.import_module(module_name)
                    for name in (part.strip() for part in names.split(",")):
                        if name:
                            self.assertTrue(
                                hasattr(module, name),
                                f"{document.relative_to(REPO_ROOT)} imports missing "
                                f"name {name} from {module_name}",
                            )
                            checked.append((document, module_name, name))
        self.assertTrue(checked)


if __name__ == "__main__":
    unittest.main()
