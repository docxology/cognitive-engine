# Probabilistic System

The probabilistic pathway contains the language-model interface used by the
hybrid engine. It is intentionally separate from the symbolic fractal modules;
`cognitive_engine/engine.py` is the composition point.

## Components

- **`LLMConfig`** — model name, temperature, token limit, API key, and extra
  parameters.
- **`LLMInterface`** — wraps an injected client callable and renders prompts
  with optional symbolic context and memories.
- **`LLMConfigurationError`** — raised when no client is configured.

The package-level exports are:

```python
from cognitive_engine.probabilistic import (
    LLMConfig,
    LLMInterface,
    LLMConfigurationError,
)
```

## Client Contract

`LLMInterface` never fabricates a completion. A client is a callable that takes
the rendered prompt string and returns either a response string or a dictionary.

```python
from cognitive_engine.probabilistic import LLMConfig, LLMInterface

def offline_client(prompt: str) -> str:
    return f"offline response for prompt length {len(prompt)}"

config = LLMConfig(model="test-model", temperature=0.0, max_tokens=128)
llm = LLMInterface(config=config, client=offline_client)

result = llm.process(
    input_data="The sky is blue",
    symbolic_context={"subject": "sky"},
    memories=[{"key": "sky", "value": "observed blue"}]
)
print(result)
```

A dictionary-returning client is passed through, with `input` added for
`process()` and `query` added for `reason()`:

```python
from cognitive_engine.probabilistic import LLMInterface

def structured_client(prompt: str):
    return {"completion": "structured result", "confidence": 0.4}

llm = LLMInterface(model="test-model", client=structured_client)
print(llm.process("probe"))
print(llm.reason("why is the sky blue?"))
```

## Unconfigured Default

Constructing `LLMInterface()` without a client is allowed, but calling
`process()` or `reason()` raises `LLMConfigurationError` before any result is
returned or stored:

```python
from cognitive_engine.probabilistic import LLMInterface, LLMConfigurationError

llm = LLMInterface()
try:
    llm.process("probe")
except LLMConfigurationError as error:
    print(error)
```

## Hybrid Engine Integration

`HybridCognitiveEngine` uses an injected `neural_system` or, by default, an
`LLMInterface` with the optional `llm_client` configuration value. With no
client, the default path fails clearly before writing to memory.

```python
from cognitive_engine.engine import HybridCognitiveEngine
from cognitive_engine.probabilistic import LLMConfigurationError

engine = HybridCognitiveEngine()
try:
    engine.process("probe")
except LLMConfigurationError as error:
    print(error)
```

Supply a client through configuration or pass a neural system explicitly:

```python
from cognitive_engine.engine import HybridCognitiveEngine

engine = HybridCognitiveEngine(
    config={
        "llm_model": "test-model",
        "llm_client": lambda prompt: {"completion": "configured response"}
    }
)

result = engine.process("probe")
print(result["neural_outputs"])
```

## Symbolic Composition

The engine keeps the symbolic and probabilistic pathways separable. It parses
input with `FractalSystem`, augments the representation with retrieved
memories, asks the neural component for a response, integrates that response,
and then stores the result.

```python
from cognitive_engine.engine import HybridCognitiveEngine

engine = HybridCognitiveEngine(
    config={"llm_client": lambda prompt: {"completion": "observed output"}}
)
result = engine.process("Oak shelf. Clay jar")
print(result["symbolic_representation"])
print(result["neural_outputs"])
```

## Best Practices

1. **Inject Clients**: Supply a provider client or an explicit offline test
   double; do not expect the package to bundle provider SDKs.
2. **Handle Configuration Errors**: Catch `LLMConfigurationError` at the boundary
   where the engine is constructed or called.
3. **Provide Context**: Pass symbolic context and relevant memories to improve
   prompt quality.
4. **Avoid Storing Unlabelled Output**: Persist responses together with the
   client/model configuration when provenance matters.

## Troubleshooting

- **`LLMConfigurationError`** — construct `LLMInterface(client=...)` or pass
  `llm_client` in the engine config.
- **No memories in the prompt** — verify the memory system returns records for
  the input.
- **Optional dependencies** — the probabilistic package itself only needs the
  standard library; neural-network submodules may need the packages listed in
  `requirements.txt`.

## References

- Neural-symbolic computation
- Large language model interface design
- Prompt construction with contextual memory
