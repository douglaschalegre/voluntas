# Voluntas

Voluntas is a BDI (Belief-Desire-Intention) agent framework built on top of
[Pydantic AI](https://ai.pydantic.dev/). It provides structured beliefs,
desires, intentions, adaptive planning, execution, reconsideration, usage
tracking.

## Installation

```bash
pip install voluntas
```

Or with uv:

```bash
uv add voluntas
```

The distribution name is `voluntas` and the Python import is also `voluntas`.

## Quick start

```python
import asyncio

from pydantic_ai.models.test import TestModel
from voluntas import BDI


async def main() -> None:
    agent = BDI(
        model=TestModel(),
        desires=["Prepare a concise project status report"],
        intentions=["Inspect the available project information"],
    )

    await agent.bdi_cycle()


asyncio.run(main())
```

For production use, replace `TestModel` with a model supported by Pydantic AI
and install any provider-specific dependencies required by that model.

## Public API

The main agent and commonly used schemas are available from the package root:

```python
from voluntas import (
    BDI,
    BDIUsageTracker,
    Belief,
    BeliefSet,
    Desire,
    DesireStatus,
    Intention,
    Plan,
)
```

The complete schema surface is available from `voluntas.schemas`:

```python
from voluntas.schemas import (
    BeliefExtractionResult,
    HighLevelIntentionList,
    ReconsiderResult,
)
```

## BDI lifecycle

Each cycle coordinates the following stages:

1. Update beliefs from the current context and action outcomes.
2. Deliberate over pending desires and their priorities.
3. Generate a high-level intention when no active intention exists.
4. Execute one intention step using Pydantic AI tools and toolsets.
5. Reconsider the remaining plan after failed or changed work.

The framework supports MCP servers through the Pydantic AI integration passed
to `BDI`. `BDIUsageTracker` aggregates usage across runs for a final execution
summary.

## Reading an execution trace

The default cycle report uses three labels. `BELIEF` records what the agent
takes to be true, including reported choices and their stated reasons.
`DESIRE` shows the goal as understood at deliberation time. `INTENTION`
describes the commitment adopted to pursue that goal. The original request
remains available to the executor and to the desire satisfaction check.
`ACHIEVED` is the agent's judgment. Verify artifacts separately.

### Migrating from 0.1.x to 0.2.0

The step and desire assessments return a validated `status` and a
nonempty `reason`. These replace the old `success` and `satisfied` response
fields. If you supply model responses in tests or integrations, return both
fields and use the status values below. No separate call generates trace labels.

- The step assessor returns `SUCCEEDED`, `INCOMPLETE` or `BLOCKED`.
  Only a concrete obstacle warrants `BLOCKED`. Partial work or insufficient
  evidence warrants `INCOMPLETE`. Both use the existing retry policy.
  The intention keeps its latest step assessment. Successful steps advance
  the plan and their verdict is visible in verbose mode.
- The desire assessor returns `ACHIEVED` or `UNSATISFIED`. An unsatisfied
  desire stays active while its intention is retained. The desire stores
  the latest assessment separately from its lifecycle status.
- The controller reports actual belief changes, activation, retries,
  retention and completion. Missing assessments are reported on stderr.
  They cannot establish success, a blockage or an unsatisfied desire.

Pass trusted read-only functions in `BDI(..., observation_tools=[...])` to
let the initial belief extraction inspect external instructions. This happens
on the first cycle when the belief set starts empty. The model may request
evidence before it chooses an intention. Registered execution tools are
available when the agent carries out the step. Structured judgments do not
use those tools.

After a step, the belief extractor receives the executor's report and up to
2,000 characters from each of its last four text tool returns. Each update
shows up to three changed beliefs, prioritizing revisions. File locations
and additional changes can remain in memory without appearing in the trace.
Review traces before sharing them as they may contain task data.

Set `verbose=True` for tool diagnostics, plan progress and state snapshots.
A tool may supply evidence without adding text to the model's response.

```python
from pydantic_ai.messages import ToolReturn
from voluntas import ToolObservation

# After a tool has confirmed that it created the file
return_value = ToolReturn(
    "Report saved",
    metadata=ToolObservation("OK", "Saved report", ("CREATED report.md",)),
)
```

Without this metadata, a tool return is labeled `RETURNED` in diagnostics.

## Development

Clone the repository and install development dependencies with uv:

```bash
uv sync --group dev
uv run lint
uv run tests
```

## License

Voluntas is released under the MIT license.
