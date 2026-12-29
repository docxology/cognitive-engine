#!/usr/bin/env python3
"""Follow a small directed graph and pass the result to an offline reasoning client.

The edges are assumptions in a teaching example. Traversal establishes reachability,
not a causal estimate or a prediction.
"""

from cognitive_engine import HybridCognitiveEngine
from cognitive_engine.fractal import BindingMechanism


def setup_knowledge_base(engine):
    """Register roots before binding them so both endpoints are indexed."""
    nodes = {
        name: engine.symbolic.create_root(name)
        for name in ("emissions", "warming", "ice melt", "sea level rise")
    }
    bindings = BindingMechanism(engine.symbolic)
    for source, relation, target in (
        ("emissions", "contributes_to", "warming"),
        ("warming", "can_raise", "sea level rise"),
        ("ice melt", "can_raise", "sea level rise"),
    ):
        bindings.create_binding(nodes[source].id, nodes[target].id, relation)
        engine.memory.store(source, f"{relation} {target}")
    return nodes, bindings


def _offline_client(prompt):
    return "Offline graph example. The supplied relations determine the reachable nodes."


def main(llm_client=_offline_client):
    engine = HybridCognitiveEngine(config={"llm_client": llm_client})
    nodes, bindings = setup_knowledge_base(engine)

    def follow(relations):
        ids = bindings.reason_with_bindings(nodes["emissions"].id, relations)
        return [engine.symbolic.get_node(node_id).name for node_id in ids]

    route = ["contributes_to", "can_raise"]
    effects = follow(route)
    control = follow(route[::-1])
    predecessors = [
        engine.symbolic.get_node(edge.source_id).name
        for edge in bindings.get_bindings_by_relation("can_raise")
        if edge.target_id == nodes["sea level rise"].id
    ]
    reasoning = engine.reason(f"Which path from emissions reaches {effects}?")
    print("Reachable:", effects)
    print("Reversed relation order:", control)
    print("Direct predecessors:", predecessors)
    print(reasoning["conclusion"])
    return {
        "effects": effects,
        "reversed_effects": control,
        "predecessors": predecessors,
        "conclusion": reasoning["conclusion"],
    }


if __name__ == "__main__":
    main()
