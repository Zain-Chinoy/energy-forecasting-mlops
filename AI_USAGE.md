# AI Usage

## Tools used

| Tool | Used for |
|---|---|
| Claude Code (Anthropic) | In the final milestone it ran commands on a teammate's laptop (setup, tests, local demo, local commits) under written rules: no `git push`, no file edits, no printing of tokens. Pushes and pull requests were done by the teammate. |
| Claude (Anthropic) | Assistance was used for clarifying course concepts, reviewing dataset options, troubleshooting MLflow training and FastAPI endpoints, setting up testing and CI/CD configurations, and refining project documentation and presentation materials. |
| Gemini agent in Antigravity | Running the git commands to push the project to our GitHub repository |

## How we checked the output

- Pull requests were reviewed by a teammate other than the author in Milestones 1 and 2. In the final milestone some were merged first to meet the deadline and reviewed afterwards (see `CONTRIBUTION.md`).
- `pytest` (112 tests) and `ruff` run locally and in GitHub Actions on every push.
- Numbers quoted in the README (metrics, the 2020 demand drop of about 12%) were recomputed from the data, not taken from the AI's text. One earlier AI-written figure of 15% was wrong and was corrected.
- The `/explain` code is tested against a model whose Shapley values are known exactly, and contributions are tested to add up to the prediction.
- The AI environment could not build Docker images, so the first real Docker build was done by our CI and on our own machines.

## What we changed or decided ourselves

- Choosing the Panama dataset, the feature sets to compare, the Project Focus (MLflow experimentation and explainability) and Render as the platform.
- Running and deploying the service, recording the demo and writing our reflections.
- Final milestone examples of AI output we had to fix: AI-written training code failed our `ruff format` check in CI until we reformatted it; a test that listed the allowed feature columns still assumed the old feature list and failed when the new model was trained; our own expectation that all three temperature features would reach `alert` in a mixed demo run was wrong (the window held normal and hot requests, so one correctly stayed at `warning`); and README snippets pasted into the wrong place were caught and corrected before committing.
- _Each member: add one or two examples of your own where you changed, rejected or fixed AI output._

## Limits

AI-written code can look correct and still be wrong. We treated it like code from a classmate: read it, run it, test it, and only then merge it.
