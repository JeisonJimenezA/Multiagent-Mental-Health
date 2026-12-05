"""LLM agents of the system.

Each agent has one narrow responsibility, one prompt file and one structured
output schema. The deterministic parts of the workflow (validation of quotes,
imputation, sums, escalation rules) live outside the agents.
"""

from mamh.agents.base import Agent, AgentError
from mamh.agents.coherence import CoherenceReviewer
from mamh.agents.evidence import EvidenceExtractor
from mamh.agents.safety import SafetyAgent
from mamh.agents.scoring import GAD7Agent, PHQ9Agent

__all__ = [
    "Agent",
    "AgentError",
    "CoherenceReviewer",
    "EvidenceExtractor",
    "GAD7Agent",
    "PHQ9Agent",
    "SafetyAgent",
]
