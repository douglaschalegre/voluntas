from types import SimpleNamespace

import pytest
from pydantic_ai.messages import ModelRequest, ToolReturnPart

from voluntas.audit import ToolObservation, log_belief_changes, log_operations
from voluntas.execution import execute_intentions
from voluntas.schemas import (
    BeliefExtractionResult,
    DesireSatisfactionResult,
    DesireStatus,
    StepAssessmentResult,
)


def test_operations_only_report_current_evidence(capsys):
    parts = [
        ToolReturnPart("read", "private payload"),
        ToolReturnPart(
            "save",
            "private data",
            metadata=ToolObservation("FAILED", "exit 1", ("CREATED  partial.txt",)),
        ),
    ]
    log_operations(SimpleNamespace(new_messages=lambda: [ModelRequest(parts=parts)]))
    output = capsys.readouterr().out
    assert "TOOL [RETURNED] read" in output
    assert "TOOL [FAILED] save" in output
    assert "CREATED partial.txt" in output
    assert "private" not in output
    assert "OK" not in output


def test_beliefs_prioritize_revisions_and_bound_detail(capsys):
    values = dict(
        unchanged=1,
        report_path="answer/report.md",
        outputs="The packet requires report.md and budget.csv.",
        api_key="secret",
        scope="a\nb",
        other=5,
        budget=10,
    )
    log_belief_changes(
        {"unchanged": 1, "budget": 9},
        {k: SimpleNamespace(value=v) for k, v in values.items()},
    )
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 4
    assert "UPDATED] budget = 10" in out[0]
    assert "redacted" in out[1] and "secret" not in out[1]
    assert "scope = a b" in out[2]
    assert "+1 more" in out[3]


@pytest.mark.asyncio
async def test_unmet_desire_retains_intention(stub_agent, capsys):
    desire = stub_agent.add_desire(
        desire_id="d1", description="Create report", status=DesireStatus.ACTIVE
    )
    stub_agent.set_current_intention(
        desire_id="d1", step_descriptions=["Inspect inputs"]
    )
    stub_agent.queue_run_output("read the inputs")
    stub_agent.queue_run_output(StepAssessmentResult(status="SUCCEEDED", reason="read"))
    stub_agent.queue_run_output(BeliefExtractionResult(beliefs=[], explanation="none"))
    stub_agent.queue_run_output(
        DesireSatisfactionResult(status="UNSATISFIED", reason="Report missing")
    )
    await execute_intentions(stub_agent)
    output = capsys.readouterr().out
    assert "INTENTION [RETAINED]" in output
    assert "DESIRE [UNSATISFIED]" in output
    assert "PLAN" not in output
    assert "Report missing" in output
    assert desire.status == DesireStatus.ACTIVE
    assert "ACHIEVED" not in output


@pytest.mark.asyncio
async def test_observe_then_commit_with_unrestricted_executor(capsys):
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    from voluntas import BDI

    request = "Complete the work described in the supplied brief."
    observed = []
    calls = []

    def read_brief() -> str:
        observed.append("read")
        return "Book a venue with seating for 80."

    def choose_venue() -> str:
        observed.append("choose")
        return "Lake Hall confirmed."

    def respond(messages, info):
        calls.append(([t.name for t in info.function_tools], str(messages)))
        step = len(calls)
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("read_brief", {})])
        if step == 4:
            return ModelResponse(parts=[ToolCallPart("choose_venue", {})])
        if step == 5:
            return ModelResponse(parts=[TextPart("Booked the venue.")])
        results = {
            2: dict(
                beliefs=[
                    dict(
                        name="capacity",
                        value="Seating for 80 is required.",
                        certainty=1,
                    )
                ],
                explanation="Brief",
            ),
            3: dict(
                desire_id=agent.desires[0].id,
                objective="A venue for 80 is booked.",
                description="Secure seating for 80 participants.",
            ),
            6: dict(status="SUCCEEDED", reason="Venue booked."),
            7: dict(
                beliefs=[dict(name="venue", value="Lake Hall confirmed.", certainty=1)],
                explanation="Booking",
            ),
            8: dict(status="ACHIEVED", reason="Lake Hall confirmed the reservation."),
        }
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, results[step])]
        )

    agent = BDI(
        FunctionModel(respond), desires=[request], observation_tools=[read_brief]
    )
    agent.tool_plain(choose_venue)
    assert await agent.bdi_cycle() == "terminal"
    assert observed == ["read", "choose"]
    assert calls[0][0] == ["read_brief"]
    assert calls[2][0] == [] and "Seating for 80" in calls[2][1]
    assert calls[3][0] == ["choose_venue"] and request in calls[3][1]
    assert "Lake Hall confirmed." in calls[6][1]
    assert agent.desires[0].description == request
    assert request in calls[7][1]
    assert agent.beliefs.get("venue").value == "Lake Hall confirmed."
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "--- BDI Cycle 1 ---"
    assert all(
        line.startswith(("BELIEF ", "DESIRE ", "INTENTION ")) for line in lines[1:]
    )
    assert "DESIRE [ACTIVE] A venue for 80 is booked." in lines
    assert "INTENTION [ACTIVE] Secure seating for 80 participants." in lines


def test_belief_explanations_remain_complete_on_one_line(capsys):
    explanation = " ".join(["evidence"] * 32) + "\nThe request was deferred."
    log_belief_changes({}, {"scope": SimpleNamespace(value=explanation)})
    assert capsys.readouterr().out.splitlines() == [
        "BELIEF [NEW] " + explanation.replace("\n", " ")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verdict", "reason"),
    [
        ("INCOMPLETE", "Only a draft is available."),
        ("BLOCKED", "Required approval is unavailable."),
    ],
)
async def test_failed_attempt_and_recovery_use_intention_statuses(
    stub_agent, capsys, verdict, reason
):
    desire = stub_agent.add_desire(
        desire_id="d2", description="Write the report", status=DesireStatus.ACTIVE
    )
    intention = stub_agent.set_current_intention(
        desire_id=desire.id, step_descriptions=["Write report"]
    )
    for status, result in [
        (verdict, reason),
        ("SUCCEEDED", "Report written."),
    ]:
        stub_agent.queue_run_output(result)
        stub_agent.queue_run_output(StepAssessmentResult(status=status, reason=result))
        stub_agent.queue_run_output(
            BeliefExtractionResult(beliefs=[], explanation="none")
        )
    stub_agent.queue_run_output(
        DesireSatisfactionResult(status="ACHIEVED", reason="Report ready.")
    )
    await execute_intentions(stub_agent)
    out = capsys.readouterr().out
    assert (
        out.index(f"INTENTION [{verdict}] {reason}")
        < out.index("INTENTION [RETRYING]")
        < out.index("INTENTION [COMPLETED]")
    )
    assert len(stub_agent.run_calls) == 7
    assert f"{verdict}: {reason}" in stub_agent.run_calls[3]["prompt"]
    assert intention.last_step_assessment.status == "SUCCEEDED"
    assert desire.last_assessment.status == "ACHIEVED"
    assert "DESIRE [ACHIEVED] Report ready." in out
    assert "PLAN" not in out and "TOOL" not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("no_result", [True, False])
async def test_missing_desire_verdict_preserves_commitment_without_a_judgment(
    stub_agent, capsys, no_result
):
    from voluntas.state_transitions import complete_intention_and_update_desire

    desire = stub_agent.add_desire(
        desire_id="d", description="Write report", status=DesireStatus.ACTIVE
    )
    intention = stub_agent.set_current_intention(
        desire_id=desire.id, step_descriptions=["Write report"]
    )
    if no_result:
        stub_agent.queue_run_output(None)
    # An empty queue raises in the stub, exercising the error branch as well.
    assert not await complete_intention_and_update_desire(stub_agent, intention)
    captured = capsys.readouterr()
    assert captured.out.strip() == "INTENTION [RETAINED]"
    assert "Desire assessment" in captured.err
    assert desire.status == DesireStatus.ACTIVE
    assert desire.last_assessment is None
    assert stub_agent.active_intention is intention


@pytest.mark.asyncio
async def test_missing_step_verdict_does_not_imply_blockage(stub_agent, capsys):
    from voluntas.execution import analyze_step_outcome_and_update_beliefs

    intention = stub_agent.set_current_intention(
        desire_id="d", step_descriptions=["Choose a venue"]
    )
    stub_agent.queue_run_output(None)
    stub_agent.queue_run_output(BeliefExtractionResult(beliefs=[], explanation="none"))
    assert not await analyze_step_outcome_and_update_beliefs(
        stub_agent,
        intention.active_plan.current_step(),
        SimpleNamespace(output="pending"),
    )
    captured = capsys.readouterr()
    assert "INTENTION [" not in captured.out
    assert "Step assessment" in captured.err
    assert intention.last_step_assessment is None


@pytest.mark.parametrize(
    "schema,invalid",
    [
        (StepAssessmentResult, {"success": False}),
        (StepAssessmentResult, {"status": "RETRYING"}),
        (StepAssessmentResult, {"status": "BLOCKED", "reason": "  "}),
        (DesireSatisfactionResult, {"satisfied": True}),
        (DesireSatisfactionResult, {"status": "ACTIVE"}),
        (DesireSatisfactionResult, {"status": "ACHIEVED", "satisfied": False}),
    ],
)
def test_assessors_cannot_emit_lifecycle_states_or_conflicting_flags(schema, invalid):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        schema.model_validate({"reason": "Evidence", **invalid})
