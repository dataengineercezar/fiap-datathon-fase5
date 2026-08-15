"""Agent facade.

The production target is a ReAct agent with domain tools. This local facade
keeps a deterministic fallback for tests and offline demos.
"""

from __future__ import annotations

from dataclasses import dataclass

from datathon_fase5.agent.tools import ToolSpec, build_default_tools
from datathon_fase5.security.guardrails import InputGuardrail, OutputGuardrail


@dataclass
class RuleBasedAgent:
    tools: list[ToolSpec]
    input_guardrail: InputGuardrail
    output_guardrail: OutputGuardrail

    def run(self, question: str) -> str:
        validation = self.input_guardrail.validate(question)
        if not validation.is_valid:
            return validation.reason

        selected_tool = self.tools[0]
        for tool in self.tools:
            if tool.name in question.lower():
                selected_tool = tool
                break
        return self.output_guardrail.sanitize(selected_tool.function(question))


def create_datathon_agent(tools: list[ToolSpec] | None = None) -> RuleBasedAgent:
    return RuleBasedAgent(
        tools=tools or build_default_tools(),
        input_guardrail=InputGuardrail(),
        output_guardrail=OutputGuardrail(),
    )

