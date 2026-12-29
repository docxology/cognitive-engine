#!/usr/bin/env python3
"""Find shared roles across domains and inspect parent-child patterns offline."""

from cognitive_engine import HybridCognitiveEngine
from cognitive_engine.mmm import PatternType


def create_knowledge_domains(engine):
    """Create three parent-child chains in adjacent registry layers."""
    domains = {}
    for domain, names in (
        ("biology", ("organ", "tissue", "cell")),
        ("physics", ("molecule", "atom", "particle")),
        ("social", ("community", "family", "individual")),
    ):
        pixels = []
        for layer, name in enumerate(names):
            pixel = engine.create_unipixel(
                name=name,
                layer=layer,
                properties={"domain": domain},
                parent_id=pixels[-1]["id"] if pixels else None,
            )
            pixels.append(pixel)
        domains[domain] = pixels
    return domains


def find_cross_domain_patterns(engine, domains):
    # The analogy detector compares textual tails. Registry UUIDs carry no role labels.
    roles = ("whole", "group", "part")
    labels = [
        f"{domain}:{roles[pixel['layer']]}"
        for domain, pixels in domains.items()
        for pixel in pixels
    ]
    return engine.mmm.find_patterns(labels, [PatternType.ANALOGY])


def find_hierarchical_structures(engine):
    ids = [
        pixel.id
        for layer in range(engine.symbolic.levels)
        for pixel in engine.unipixel_registry.get_by_layer(layer)
    ]
    return engine.mmm.find_patterns(ids, [PatternType.HIERARCHY])


def find_cross_layer_patterns(engine):
    # Use the layer pairs, never random IDs or accidental UUID token matches.
    return [
        pattern["layers"]
        for pattern in engine.find_cross_layer_patterns()["patterns"]
        if pattern["pattern_type"] == PatternType.HIERARCHY.value
    ]


def _offline_client(prompt):
    return "Offline example. Shared role labels are part of the input."


def main(llm_client=_offline_client):
    engine = HybridCognitiveEngine(config={"llm_client": llm_client})
    domains = create_knowledge_domains(engine)
    analogies = find_cross_domain_patterns(engine, domains)
    hierarchies = find_hierarchical_structures(engine)
    summary = {
        "shared_roles": sorted(pattern.metadata["tail"] for pattern in analogies),
        "parents": len(hierarchies),
        "layer_pairs": find_cross_layer_patterns(engine),
    }
    result = engine.process(summary)
    print("Pattern summary:", summary)
    print(result["neural_outputs"]["completion"])
    return summary


if __name__ == "__main__":
    main()
