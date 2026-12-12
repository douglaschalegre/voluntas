"""Reconsideration-related schemas for the BDI agent.

This module contains data models for plan reconsideration and validity assessment.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from voluntas.schemas.plan_schemas import PlanStep

PlanReconsiderationAction = Literal[
    "continue",
    "repair_plan",
    "replace_plan",
    "fail_desire",
]


class ReconsiderResult(BaseModel):
    """Structured result of plan-level reconsideration assessment."""

    action: PlanReconsiderationAction
    reason: str | None = None
    plan_steps: list[PlanStep] | None = Field(
        default=None,
        description="Replacement Plan Steps for repair_plan or replace_plan actions.",
    )


class StepAssessmentResult(BaseModel):
    """A verdict about the current attempt, not the whole desire."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["SUCCEEDED", "INCOMPLETE", "BLOCKED"]
    reason: str = Field(
        min_length=1,
        description="Evidence for this verdict, including any specific blocker.",
    )


class DesireSatisfactionResult(BaseModel):
    """Judgment of satisfaction, separate from the desire's lifecycle state."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ACHIEVED", "UNSATISFIED"]
    reason: str = Field(
        min_length=1, description="Evidence of fulfillment or the unmet requirement."
    )


__all__ = [
    "DesireSatisfactionResult",
    "PlanReconsiderationAction",
    "ReconsiderResult",
    "StepAssessmentResult",
]
