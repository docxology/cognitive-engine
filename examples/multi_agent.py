#!/usr/bin/env python3
"""Exchange four local planning notes between engines with separate memories.

This is an in-process message-passing example. The suggestions are fixed inputs.
The example performs no policy evaluation or real-world action.
"""

from cognitive_engine import HybridCognitiveEngine
from cognitive_engine.memory import PervasiveMemory


def _offline_client(prompt):
    """Echo the supplied proposal so the communication path is visible offline."""
    return prompt.splitlines()[0].removeprefix("Input: ")


class CognitiveAgent:
    def __init__(self, name, expertise_domain, *, llm_client=_offline_client):
        self.name = name
        self.expertise_domain = expertise_domain
        self.engine = HybridCognitiveEngine(config={"llm_client": llm_client})
        self.private_memory = self.engine.memory
        self.message_queue = []

    def initialize_knowledge_base(self, note):
        self.engine.symbolic.create_root(self.expertise_domain, {"note": note})
        self.private_memory.store(self.expertise_domain, note)

    def analyze_problem(self, problem_statement):
        note = self.private_memory.retrieve(self.expertise_domain, k=1)[0]["value"]
        result = self.engine.process(f"{self.expertise_domain}: {note}\n{problem_statement}")
        return result["neural_outputs"]["completion"]

    def receive_message(self, sender, content):
        self.message_queue.append((sender, content))

    def process_messages(self):
        """Store incoming notes in this agent's memory and return their senders."""
        senders = []
        for sender, content in self.message_queue:
            self.private_memory.store(f"peer:{sender}", content)
            senders.append(sender)
        self.message_queue.clear()
        return senders


class AgentTeam:
    def __init__(self, team_name):
        self.name = team_name
        self.agents = {}
        self.shared_memory = PervasiveMemory()

    def add_agent(self, agent):
        self.agents[agent.name] = agent

    def broadcast_message(self, sender, content):
        for name, agent in self.agents.items():
            if name != sender:
                agent.receive_message(sender, content)

    def solve_problem(self, problem_statement):
        # Produce the independent proposals before sharing any of them.
        proposals = {
            name: agent.analyze_problem(problem_statement)
            for name, agent in self.agents.items()
        }
        records = []
        for name, content in proposals.items():
            records.append(self.shared_memory.store(name, content))
            self.broadcast_message(name, content)
        received = {
            name: agent.process_messages() for name, agent in self.agents.items()
        }
        notes = [self.shared_memory.storage.get(record) for record in records]
        return {
            "problem": problem_statement,
            "solution": "\n".join(note["value"] for note in notes),
            "received": received,
        }


def main(llm_client=_offline_client):
    team = AgentTeam("ClimateAgTeam")
    for name, domain, note in (
        ("ClimateExpert", "climate", "Map seasonal water availability."),
        ("AgricultureExpert", "agriculture", "Compare planting schedules."),
        ("EconomicsExpert", "economics", "Estimate the costs of each option."),
        ("PolicyExpert", "policy", "Collect local feedback before choosing a plan."),
    ):
        agent = CognitiveAgent(name, domain, llm_client=llm_client)
        agent.initialize_knowledge_base(note)
        team.add_agent(agent)

    result = team.solve_problem("How could a farm plan for a dry season?")
    print(f"{team.name} proposals for review")
    print(result["solution"])
    return result


if __name__ == "__main__":
    main()
