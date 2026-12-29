# Example Gallery

The four [offline examples](#advanced-examples) use the hybrid engine with
local callbacks. For the fixed parser, binding and template fixtures, see
the [standalone symbolic exercises](README.md). The other snippets on this
page are design sketches and may refer to APIs outside the current package.

## Basic Examples

### [Basic Usage](../../examples/basic_usage.py)

This example demonstrates the fundamental usage of the Cognitive Engine:

- Initializing the engine with default and custom components
- Processing simple queries
- Working with the memory system
- Creating and using unipixels

```python
# Initialize the engine
engine = HybridCognitiveEngine()

# Process a query
result = engine.process("Explain how neural networks and symbolic AI complement each other")

# Print the response
print(result['response'])
```

## Advanced Examples

All four scripts below use in-memory data. Each `main()` prints and returns
its result. You can pass `main(llm_client=lambda prompt: "Local response")`
to supply a different local callback. The engine passes a string prompt to
the callback. The built-in clients use fixed responses or echo their input.

### [Pattern Finding](../../examples/pattern_finding.py)

Three domains each contain a chain of three unipixels. The analogy detector
compares the supplied role labels `whole`, `group` and `part`. The hierarchy
detector finds six parents in the registry. The separate cross-layer result
lists adjacent occupied layers `[0, 1]` and `[1, 2]`.

### [Reasoning](../../examples/reasoning.py)

Starting at `emissions`, the directed relations `contributes_to` then
`can_raise` reach `sea level rise` via `warming`. Reversing the order yields
no endpoint. The graph encodes assumptions for a traversal exercise. The
script passes the result to the engine's reasoning interface for annotation.

### [Multi-agent exchange](../../examples/multi_agent.py)

Four engines retrieve separate planning notes. Each agent sends its proposal
to the other three. The team reads the four entries from shared memory and
prints them for review.

### [Advanced integration](../../examples/advanced_integration.py)

The sequence detector recovers the sampling years 2020–2022 from labels.
The script calculates a mean of 0.5 °C from three synthetic observations,
stores the result and reads the integrated response back from memory.
The annotation comes from the local callback.

## Integration Examples

### Memory System Integration

Example demonstrating advanced memory operations:

- Different memory types (episodic, semantic, procedural)
- Memory consolidation processes
- Forgetting curves and memory optimization
- Associative memory networks

```python
# Store information in memory
engine.memory_system.store(
    content="Important information",
    metadata={"topic": "example", "importance": 0.8}
)

# Create memory associations
engine.memory_system.create_association(
    source_id="memory1",
    target_id="memory2",
    association_type="related_to",
    strength=0.75
)

# Retrieve with associations
related_memories = engine.memory_system.find_related(
    memory_id="memory1",
    association_types=["related_to"],
    max_distance=2
)
```

### Neural-Symbolic Integration

Example showcasing the integration between neural and symbolic systems:

- Symbol grounding with neural representations
- Translating between natural language and symbolic structures
- Using neural systems to guide symbolic reasoning
- Combining symbolic and neural predictions

```python
# Process text with neural system
neural_result = engine.neural_system.process("Climate change is affecting global ecosystems")

# Extract symbolic information
symbols = engine.neural_to_symbolic_translator.extract_symbols(neural_result)

# Add to symbolic system
for symbol in symbols:
    engine.symbolic.add_symbol(symbol, layer=3)

# Perform hybrid reasoning
result = engine.hybrid_reason(
    query="How will climate change affect agricultural production?",
    symbolic_steps=["decompose", "structure"],
    neural_steps=["elaborate", "evaluate"]
)
```

## Domain-Specific Examples

### Scientific Discovery

Example demonstrating the use of the Cognitive Engine for scientific discovery:

- Analyzing scientific literature
- Finding potential knowledge gaps
- Generating hypotheses
- Designing experiments
- Evaluating results

```python
# Analyze scientific domain
domain_knowledge = engine.analyze_domain("quantum_physics")

# Identify knowledge gaps
gaps = engine.identify_knowledge_gaps(domain_knowledge)

# Generate hypotheses
hypotheses = engine.generate_hypotheses(gaps[0])

# Design experiments
experiments = engine.design_experiments(hypotheses[0])
```

### Creative Generation

Example showing how to use the Cognitive Engine for creative generation:

- Cross-domain analogical mapping
- Pattern-based generation
- Concept blending
- Evaluation of creative outputs

```python
# Create analogical mapping
mapping = engine.create_analogical_mapping(
    source_domain="music",
    target_domain="visual_art"
)

# Generate creative concepts
concepts = engine.generate_concepts_from_mapping(mapping)

# Blend concepts
blended_concept = engine.blend_concepts([concepts[0], concepts[2]])

# Evaluate creativity
creativity_score = engine.evaluate_creativity(blended_concept)
```

## Advanced Integration Examples

### Web Research Integration

Example demonstrating web research capabilities:

- Searching for information
- Processing search results
- Extracting structured knowledge
- Integrating with existing knowledge

```python
# Research a topic
research_results = engine.research_topic(
    "recent advances in fusion energy",
    depth=2
)

# Extract knowledge
knowledge = engine.extract_knowledge_from_research(research_results)

# Integrate with existing knowledge
engine.integrate_knowledge(knowledge)
```

### Continuous Learning

Example showing continuous learning capabilities:

- Learning from new information
- Adapting to feedback
- Evolving symbolic structures
- Performance improvement over time

```python
# Enable continuous learning
engine.enable_continuous_learning()

# Process a series of queries
for query in queries:
    result = engine.process(query)
    
    # Provide feedback
    engine.provide_feedback(
        response_id=result['id'],
        feedback_score=calculate_score(result)
    )

# Evaluate learning progress
learning_metrics = engine.evaluate_learning_progress()
```

## Creating Your Own Examples

To create your own examples:

1. Import the necessary modules:
   ```python
   from cognitive_engine import HybridCognitiveEngine
   from cognitive_engine.fractal import FractalSystem, FractalNode
   from cognitive_engine.memory import PervasiveMemory
   # Import other needed modules
   ```

2. Initialize the engine:
   ```python
   engine = HybridCognitiveEngine()
   ```

3. Set up your specific components or data:
   ```python
   # Create symbols, unipixels, etc.
   ```

4. Implement your example functionality:
   ```python
   # Your custom logic here
   ```

5. Add proper error handling and documentation:
   ```python
   # Add docstrings, comments, and try/except blocks
   ```

## Running the Examples

From the repository root, follow the [installation guide](../installation.md).
Run the four offline examples with the same Python interpreter. They need
no API key or model download.

```sh
python -m examples.pattern_finding
python -m examples.reasoning
python -m examples.multi_agent
python -m examples.advanced_integration
```

The [smoke tests](../../tests/test_audit_remediation.py) exercise each entry
point with its default client and a caller-supplied offline client.
