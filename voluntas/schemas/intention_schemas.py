"""Intention-related schemas for the BDI agent.

This module contains data models for representing intentions as commitments to
desires, plus LLM output formats for intention generation.
"""

from pydantic import BaseModel, Field

from voluntas.schemas.plan_schemas import Plan
from voluntas.schemas.reconsider_schemas import StepAssessmentResult


class Intention(BaseModel):
    """Represents commitment to a Desire and owns the active executable Plan."""

    desire_id: str
    description: str | None = Field(
        default=None,
        description="High-level intention description (WHAT to achieve), separate from the executing Plan.",
    )
    last_step_assessment: StepAssessmentResult | None = None
    active_plan: Plan = Field(
        description="The executable strategy currently owned by this Intention."
    )


class PlanningDecision(BaseModel):
    """The single Desire and high-level Intention selected by planning."""

    desire_id: str = Field(
        description="The ID of the desire this intention relates to."
    )
    objective: str | None = Field(
        default=None,
        description="The selected desire as understood from the available beliefs.",
    )
    description: str = Field(
        description="The domain-specific commitment to achieve this desire."
    )


__all__ = [
    "Plan",
    "Intention",
    "PlanningDecision",
]
