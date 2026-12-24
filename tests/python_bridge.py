#!/usr/bin/env python3
"""Exercise Python public contracts for the TypeScript Jest bridge."""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def memory_contract():
    storage_module = load_module("memory_storage", "cognitive_engine/memory/storage.py")
    with tempfile.TemporaryDirectory() as directory:
        previous_cwd = os.getcwd()
        os.chdir(directory)
        try:
            storage = storage_module.MemoryStorage(persistence_path="memories.json")
            memory_id = storage.add("key", "value")
            persisted_file = Path(directory) / "memories.json"
            reloaded = storage_module.MemoryStorage(persistence_path=str(persisted_file))
            return {
                "id_is_string": isinstance(memory_id, str),
                "persisted": persisted_file.exists(),
                "reloaded_keys": [node.key for node in reloaded.memories.values()],
                "exposes_delete": callable(getattr(storage, "delete", None)),
            }
        finally:
            os.chdir(previous_cwd)


def llm_contract():
    llm_module = load_module("llm_interface", "cognitive_engine/probabilistic/llm.py")
    default_interface = llm_module.LLMInterface(model="test-model")
    error_type = None
    try:
        default_interface.process("probe")
    except Exception as error:
        error_type = type(error).__name__

    injected_interface = llm_module.LLMInterface(
        model="test-model",
        client=lambda prompt: {"completion": "client response"},
    )
    return {
        "default_error": error_type,
        "injected": injected_interface.process("probe"),
    }


def main():
    result = {
        "memory": memory_contract(),
        "llm": llm_contract(),
    }
    json.dump(result, sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main()
