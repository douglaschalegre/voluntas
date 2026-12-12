"""Keep evidence gathering and structured BDI judgments separate from action."""

from typing import TYPE_CHECKING

from pydantic_ai.messages import ToolReturnPart

if TYPE_CHECKING:
    from voluntas.agent import BDI


async def deliberate(agent: "BDI", prompt: str, *, output_type, tools=()):
    """Only expose designated observation functions during deliberation."""
    with agent.override(tools=tools, toolsets=[]):
        return await agent.run(prompt, output_type=output_type)


def step_observations(result) -> str:
    """Provide bounded excerpts of actual returns from this attempt, excluding arguments."""
    messages = getattr(result, "new_messages", None)
    if not callable(messages):
        return ""
    excerpts = []
    for message in messages():
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and isinstance(part.content, str):
                excerpts.append(part.content[:2000])
    return "\n".join(excerpts[-4:])
