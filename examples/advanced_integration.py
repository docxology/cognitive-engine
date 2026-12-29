#!/usr/bin/env python3
"""Combine symbolic parsing, layered records, pattern detection and memory.

The temperature anomalies below are synthetic teaching data in degrees Celsius.
No dataset is downloaded and no projection, code execution or ethics score is
produced.
"""

from statistics import fmean

from cognitive_engine import HybridCognitiveEngine
from cognitive_engine.mmm import PatternType


OBSERVATIONS = ((2020, 0.25), (2021, 0.50), (2022, 0.75))


def _offline_client(prompt):
    """Return a local annotation in the shape accepted by LLMInterface.process."""
    return {
        "completion": "Offline example using synthetic observations.",
        "insights": ["The sequence describes sampling years."],
    }


def initialize_engine(llm_client=_offline_client):
    return HybridCognitiveEngine(config={"llm_client": llm_client})


def create_climate_domain_knowledge(engine):
    series = engine.create_unipixel("temperature anomaly", layer=0)
    for year, value in OBSERVATIONS:
        engine.create_unipixel(
            name=f"year_{year}",
            layer=1,
            properties={"anomaly_c": value},
            parent_id=series["id"],
        )
    return engine.unipixel_registry.get_children(series["id"])


def analyze_climate_data(engine, observations):
    # The sequence detector checks the labels. Compute the mean from the values.
    sequences = engine.mmm.find_patterns(
        [reading.name for reading in observations], [PatternType.SEQUENCE]
    )
    return {
        "years": sequences[0].metadata["values"],
        "year_step": sequences[0].metadata["step"],
        "mean_anomaly_c": fmean(reading.properties["anomaly_c"] for reading in observations),
    }


def main(llm_client=_offline_client):
    engine = initialize_engine(llm_client)
    observations = create_climate_domain_knowledge(engine)
    analysis = analyze_climate_data(engine, observations)
    engine.memory.store("temperature", analysis, metadata={"synthetic": True})
    result = engine.process("Summarize the synthetic temperature series.")
    # Read back the exact record written by process, without exposing generated IDs.
    stored = engine.memory.storage.get(result["memory_id"])["value"]
    report = {
        **analysis,
        "context": stored["symbolic"]["memories"],
        "insights": stored["symbolic"]["neural_insights"],
        "annotation": stored["neural"]["completion"],
    }
    print("Synthetic temperature report:", report)
    return report


if __name__ == "__main__":
    main()
