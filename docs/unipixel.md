# Unipixel

A Unipixel is a fundamental unit (an object-process) that can live at any layer
of the fractal system. It stores properties and beliefs, can hold executable
behaviors, and participates in a directed graph managed by `UnipixelRegistry`.

## Components

- **`Unipixel`** — one node with `id`, `name`, `layer`, `properties`,
  `behaviors`, `parent_id`, `children_ids`, `connected_ids`, and Active
  Inference fields (`beliefs`, `observations`, `prediction_errors`,
  `free_energy`).
- **`UnipixelRegistry`** — creates, retrieves, connects, and serializes
  Unipixels across layers.

## Creating and Inspecting Unipixels

```python
from cognitive_engine.unipixel import UnipixelRegistry

registry = UnipixelRegistry()

pixel = registry.create_unipixel(
    name="concept_detector",
    layer=3,
    properties={
        "domain": "language",
        "function": "concept_detection",
        "activation_threshold": 0.7
    }
)

retrieved = registry.get_unipixel(pixel.id)
print(retrieved.name, retrieved.layer, retrieved.properties)
```

## Properties, Beliefs, and Observations

`update()` merges new properties. `update_beliefs()` merges beliefs and
`add_observation()` appends an observation and recalculates free energy.

```python
from cognitive_engine.unipixel import Unipixel

pixel = Unipixel(name="temperature_sensor", layer=1)
pixel.update({"unit": "celsius"})

pixel.update_beliefs({"temperature": 22.5, "confidence": 0.9})
pixel.add_observation({"temperature": 23.1})

print(pixel.properties, pixel.beliefs)
print(pixel.observations, pixel.free_energy)
```

## Behaviors

A behavior is a callable attached to a Unipixel and executed by name:

```python
from cognitive_engine.unipixel import Unipixel

pixel = Unipixel(name="counter", layer=1)
pixel.add_behavior("increment", lambda value=0: value + 1)

print(pixel.execute("increment", 4))
```

## Connections and Hierarchy

```python
from cognitive_engine.unipixel import UnipixelRegistry

registry = UnipixelRegistry()

sensor = registry.create_unipixel(name="sensor", layer=1)
processor = registry.create_unipixel(name="processor", layer=2, parent_id=sensor.id)
concept = registry.create_unipixel(name="concept", layer=3, parent_id=processor.id)

registry.connect_unipixels(sensor.id, processor.id, relationship_type="feeds")
registry.connect_unipixels(processor.id, concept.id, relationship_type="represents")

print([child.name for child in registry.get_children(sensor.id)])
print([node.name for node in registry.get_connected(sensor.id)])
print([pixel.name for pixel in registry.get_by_layer(2)])
```

`Unipixel.add_child()` and `Unipixel.connect()` expose the same links directly
on a node. `connect_unipixels()` returns `False` when either ID is unknown.

## Serialization

```python
import json
from cognitive_engine.unipixel import UnipixelRegistry

registry = UnipixelRegistry()
registry.create_unipixel(name="leaf", layer=1)

payload = registry.to_json()
restored = UnipixelRegistry()
restored.from_json(payload)

print(len(restored.unipixels))
```

## Layer Guidance

The layer number is an application convention, not an enforced hierarchy. The
`LayerFunction` enum in `cognitive_engine.mmm` defines the conventional names:

| Layer | Function |
|---|---|
| 0 | Perception |
| 1 | Recognition |
| 2 | Memory |
| 3 | Abstraction |
| 4 | Reasoning |
| 5 | Planning |
| 6 | Reflection |

## Integration

- `HybridCognitiveEngine.create_unipixel()` creates registered Unipixels and
  returns a summary dictionary.
- `MagicalMathModel.find_patterns()` consumes element IDs and can use the
  registry to detect hierarchy patterns.
- `HybridCognitiveEngine.process()` stores results in `PervasiveMemory`; it does
  not automatically create Unipixels.

```python
from cognitive_engine.engine import HybridCognitiveEngine

engine = HybridCognitiveEngine()
created = engine.create_unipixel(name="dog_concept", layer=3, properties={"category": "animal"})
print(created["id"], created["message"])
```

## References

- Active Inference and Free Energy Principle
- Hierarchical predictive processing
- Object-oriented patterns for stateful units
