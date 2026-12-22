"""erp_agents: AI agents for the ERP we build in the ERP from Scratch series.

Book 4 (AI Agents from Scratch). The agents read the general ledger (book 1),
procure to pay (book 2) and order to cash (book 3), and they propose changes
that a person approves.
"""

from .agent import DEFAULT_SYSTEM, Agent, AgentResult, Step
from .audit import ActionLog, ApprovalQueue, Proposal, agent_action, agent_proposal
from .cassette import RecordingModel, ReplayModel, fingerprint
from .llm import (AnthropicModel, ChatModel, OllamaModel, OpenAICompatibleModel, Reply, ToolCall,
                  get_model, make_model)
from .standin import StandInModel
from .tools import Tool, ToolBox, as_text, to_jsonable, tool

__all__ = [
    "Agent", "AgentResult", "Step", "DEFAULT_SYSTEM",
    "ActionLog", "ApprovalQueue", "Proposal", "agent_action", "agent_proposal",
    "RecordingModel", "ReplayModel", "fingerprint",
    "AnthropicModel", "ChatModel", "OllamaModel", "OpenAICompatibleModel", "Reply", "ToolCall",
    "get_model", "make_model", "StandInModel",
    "Tool", "ToolBox", "as_text", "to_jsonable", "tool",
]
