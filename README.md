# Service recovery and revenue protection agent

December 2026. Agent building assignment, Dr Veronica Anochie.

A code-first agent for a telecom postpaid base. It finds customers likely to leave, works out why from network, billing and customer care records, fixes service before it discounts, and measures the result against a control group. The backend is a LangGraph state graph served by FastAPI. The frontend is a single-page web interface.

This is a vendor-independent build. It runs on your own machine with synthetic data and makes no claim to run on any commercial platform.

## What you need

- Python 3.12 or later. The build was tested on 3.12 and 3.13.
- A terminal, and an internet connection for the one-time package install.
- No API key. The default language model provider is `mock`, which runs offline.

## Quick start

Run every command from the repository root, the folder holding this file.

Windows, PowerShell:

Use `py -3.12 -m venv .venv` in place of `python -m venv .venv` if `python` is not on your path.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python -m uvicorn apps.service_recovery.main:app --port 8000
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first and try again. In Command Prompt, activate with `.venv\Scripts\activate`.

macOS and Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m uvicorn apps.service_recovery.main:app --port 8000
```

Open http://127.0.0.1:8000 in a browser. Stop the server with Ctrl+C.

## Try it in two minutes

1. On the **Run the agent** tab, select customer C-1048, set **Level 4**, and press **Run the agent**. The agent reads four systems, opens a priority 1 service recovery case, writes it to the mock CRM and reads it back to verify it. It offers no discount while the fault is open.
2. Select C-1002 at Level 4 and run it. The run pauses and asks for approval, because a commercial offer always needs a person. Press approve.
3. Select C-1010 and run it. A network record is missing, so the agent refuses to decide and refers the case to a person.
4. Open the **Evaluation set** tab and press **Run the evaluation set**. Expect 26 of 26 passed.
5. Open the **Audit trail**, **Value measurement** and **Follow-up** tabs to see what the agent recorded and how value is measured.

`WALKTHROUGH.md` lists every scenario, the failure paths to try, and where each design choice sits in the code.

## Use a real language model (optional)

The language model writes the explanation of each decision and nothing else. To use one, open `.env` and set:

```
LLM_PROVIDER=openai
OPENAI_API_KEY=your key
```

`anthropic` and `openai_compatible` (a local model behind an OpenAI-compatible server) are also supported. See `.env.example` for the variable names. Restart the server after editing `.env`. If the model call fails, the agent falls back to a fixed template, so a run never fails on the model. The `.env` file is excluded from the repository. Never commit a key.

## Run the tests

```
python -m pytest -q tests
```

Expect 47 passed.

## Troubleshooting

- **Port already in use.** Start the server on another port, for example `--port 8001`, and open that port in the browser.
- **Python not found, or `py -3.12` fails.** Run `py -0` to list installed versions and use any from 3.12 up, for example `py -3.13 -m venv .venv`. If none is listed, install Python 3.12 or later from python.org or with `winget install Python.Python.3.12`, then open a new terminal. The Microsoft Store shortcut that appears when `python` is missing is not an installation.
- **Module not found.** Activate the virtual environment and run the command from the repository root.
- **Start from a clean state.** Stop the server and delete `data/service_recovery.sqlite`. The app recreates it on the next start. To rebuild the synthetic data, run `python -m apps.service_recovery.data`.

## What the agent does

Detect, investigate, decide, approve, execute, follow up, measure.

1. **Detect.** A logistic regression model scores the probability that a customer leaves within 90 days of a snapshot date. Customers at or above 30% are in scope. Training uses only snapshots whose 90 day window has closed, and the test is out of time.
2. **Investigate.** The agent reads four systems, all read-only (CRM, network operations, billing, customer care), and classifies the driver as service, price, mixed, conflict or unexplained.
3. **Decide.** Fixed policy rules set eligibility and authority. Service recovery comes before any discount. An offer needs consent, a 90 day gap since the last offer, no open fault and a benefit to cost ratio of at least 1.5.
4. **Approve.** A person approves every commercial offer. The reviewer sees the eligible offers and amends the choice if needed.
5. **Execute.** The agent writes to a mock CRM case API under a unique reference, so a repeated write returns the same case. It retries once on a timeout, reads the case back to verify it, and escalates if the API stays down.
6. **Follow up.** After a case is written, the agent reads the evidence again, scores the customer with the same model and decides the next step. A fault fixed inside the service level closes the case when risk is below the threshold. Remaining price signals go to a person as a pricing review offer. A partial fix keeps the case on monitoring. A missed service level escalates to the network operations manager as priority 1 and writes an escalation case.
7. **Measure.** Expected value uses the lower bound of an 80% interval on uplift from a randomised holdout pilot. The app never claims revenue saved from a risk score.

Three coded gates check every decision: evidence sufficiency, factuality of every number in the text, and decision defensibility. Autonomy has five levels. Level 5 is capped at level 4 while regulated mode is on.

## Layout

```
core/                    reusable layers: graph, approval, audit, gates, autonomy, model access, UI shell
apps/service_recovery/
  data.py                synthetic customers, four systems, labelled history, named scenarios
  systems.py             read-only system tools and the CRM case API
  model.py               churn model and model card
  cohort.py              simulated randomised holdout pilot and uplift
  followup.py            resolution and reassessment: simulated field outcomes, rules, checks
  policy.py              driver diagnosis, offer eligibility, economics, rule checks
  spec.py                the app: wiring, narrative, action, evaluation set, extra endpoints
tests/                   47 tests
WALKTHROUGH.md           scenario guide, failure paths and design choices
```

The churn model, the customer data structures and the retention policy are replaceable. Orchestration, approval, audit, evaluation and tool integration are reusable.

## Limits

- The data is synthetic. Scores show the mechanism, not real churn rates.
- The pilot is simulated. The true effects belong to the simulator, and the agent reads only the measured result.
- The CRM is a mock backed by a SQLite table. No real system is touched.
- Follow-up outcomes and elapsed hours are simulated, because the mock systems are static. A person or the batch button triggers each check.
- Complaint-driven customers have no dedicated resolution route, and contract changes are out of scope.
- Figures in AED are illustrative assumptions, labelled as such in the app.
