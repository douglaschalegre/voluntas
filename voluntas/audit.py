"""Compact evidence for humans. Never send audit metadata back to the model."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from voluntas.schemas import Belief

from pydantic_ai.messages import RetryPromptPart, ToolReturnPart


@dataclass(frozen=True)
class ToolObservation:
    """Optional ToolReturn metadata supplied by a tool that knows its outcome."""

    status: Literal["OK", "FAILED", "TIMEOUT"]
    summary: str
    effects: tuple[str, ...] = ()


def statement(value: object) -> str:
    """Keep a domain statement intact on a single selectable line."""
    return " ".join(str(value).split())


def brief(value: object, limit: int = 200) -> str:
    """Keep every record on one selectable line."""
    text = statement(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def log_operations(result) -> None:
    """Report only returned operations from this attempt, never raw tool payloads."""
    messages = getattr(result, "new_messages", None)
    if not callable(messages):
        return
    for message in messages():
        for part in message.parts:
            if isinstance(part, RetryPromptPart) and part.tool_name:
                print(f"  TOOL [RETRY] {part.tool_name}")
            elif isinstance(part, ToolReturnPart):
                observation = part.metadata
                if isinstance(observation, ToolObservation):
                    print(
                        f"  TOOL [{observation.status}] {part.tool_name} — {brief(observation.summary)}"
                    )
                    for effect in observation.effects:
                        print(f"    {brief(effect)}")
                else:
                    # Returning a value does not prove the operation succeeded.
                    print(f"  TOOL [RETURNED] {part.tool_name}")


def log_belief_changes(before: dict[str, object], beliefs: dict[str, "Belief"]) -> None:
    """Show changed values first, then new ones, in stable order within each group."""
    changes = []
    for name, belief in beliefs.items():
        if name in before and before[name] == belief.value:
            continue
        changes.append((name, belief.value))
    # Operational facts remain available in the belief set and verbose snapshots.
    selected = [
        (name, value)
        for name, value in changes
        if not name.lower().endswith(("_path", "_paths", "_filename"))
        and not (
            isinstance(value, str)
            and (
                re.fullmatch(r"\S+/\S+\.\w+", value)
                or re.search(
                    r"\b[\w.-]+\.(?:md|txt|csv|tsv|json|yaml|yml)\b", value, re.I
                )
            )
        )
    ]
    selected.sort(key=lambda item: item[0] not in before)
    displayed = selected[:3]
    for name, value in displayed:
        change = "UPDATED" if name in before else "NEW"
        if re.search(r"password|secret|api[_-]?key|token|credential", name, re.I):
            value = "[redacted]"
        text = statement(value)
        if not text.endswith((".", "!", "?")):
            text = f"{brief(name.replace('_', ' '), 60)} = {text}"
        print(f"BELIEF [{change}] {text}")
    if len(selected) > len(displayed):
        print(f"BELIEF [+{len(selected) - len(displayed)} more]")
