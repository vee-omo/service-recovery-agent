# Walkthrough

December 2026. This guide takes you through the running app in about fifteen minutes. Start the app first, using the quick start in `README.md`, and open http://127.0.0.1:8000.

## 1. Check the setup

1. Run `python -m pytest -q tests`. Expect 47 passed.
2. Open the **Evaluation set** tab and press **Run the evaluation set**. Expect 26 of 26 passed. The set runs on a scratch store, so it leaves the work queue untouched.
3. Leave the language model provider on `mock` for the first pass. The text is deterministic and the run works offline.

## 2. Customer scenarios

Select a customer on the **Run the agent** tab, set the autonomy level and press **Run the agent**. The table shows the result at Level 4. At Levels 1 and 2 the agent informs or recommends and writes nothing. At Level 3 every action waits for approval.

| Customer | Situation | Result at Level 4 |
|---|---|---|
| C-1048 | Premium customer, fault open 110 hours | Opens a priority 1 service recovery case in the CRM. No discount while the fault is open |
| C-1006 | Premium customer, fault and bill shock | Opens a service recovery case. The price signal waits until the fault clears |
| C-1013 | SME customer, fault open 5 days | Opens a service recovery case |
| C-1002 | Bill shock, eligible for a credit | Pauses for approval. Level 4 does not change this, because an offer always needs a person |
| C-1015 | Bill dispute, two offers eligible | Pauses for approval. Choose the other offer, add a note and approve. The audit trail records the amendment |
| C-1003 | Bill shock, offered 40 days ago | No action. The 90 day gap has not passed |
| C-1004 | Bill shock, no marketing consent | No action. Consent is missing |
| C-1005 | Bill shock, low margin plan | No action. The benefit to cost ratio is below 1.5 |
| C-1007 | Care and network disagree | Escalates to a person. Neither source is trusted over the other |
| C-1008 | High risk, nothing explains it | Escalates to a person |
| C-1014 | Watch band customer | No action. Risk is below the 30% threshold |
| C-1009 | Low risk customer | No action |
| C-1010 | Network record missing | Refuses to decide and refers to a person |
| C-1011 | Billing record missing | Refuses to decide and refers to a person |
| C-1012 | CRM contract date blank | Refuses to decide and refers to a person |

You can also type any other customer ID from the synthetic base into the ID box.

## 3. Failure paths

- **CRM down.** Run C-1048 at Level 4 with **CRM fault** set to API down. The agent records each failure, writes nothing, and escalates the case to the retention team lead.
- **CRM timeout.** Run C-1048 with the fault set to timeout on first try. The agent retries once and creates one case. Run it again and the agent returns the existing case, with no duplicate.
- **Invented number.** Tick **Test the guard: model text with an invented number** and run any case. The factuality gate catches the invented figure and replaces the draft with the template. The audit trail logs the failed first pass.
- **Missing evidence.** C-1010, C-1011 and C-1012 show the sufficiency gate refusing to guess.

## 4. Follow-up

A case does not end when it is written. On the **Follow-up** tab, pick an open case, choose a simulated field outcome and the hours since the case opened, then run the check. Field outcomes are simulated, because the mock systems are static.

| Case | Outcome and hours | Result |
|---|---|---|
| C-1048 | Fixed, 20 hours | Closes. Risk falls from 76% to 13% |
| C-1006 | Fixed, 20 hours | The fault clears and price signals remain. A pricing review offer waits for approval. Risk falls from 93% to 55% |
| C-1002 | Still open, 100 hours | The service level is missed. The agent escalates as priority 1 and writes an escalation case |

A fall in risk is a monitoring signal. Value comes from the holdout comparison on the **Value measurement** tab.

## 5. Read the evidence

- **Portfolio.** The scored base and the action the agent proposes for each customer.
- **Value measurement.** The randomised holdout pilot: treated and control counts, churn in each arm, and the lower bound of the 80% interval used in every expected margin.
- **Model and monitoring.** The model card, calibration by score band, the gradient boosting challenger, and counts of gate failures, approvals and CRM failures.
- **Audit trail.** One row per step of every run, including each system read and each human decision.

## 6. How a decision is made

The graph runs intake, gather, sufficiency check, analyse, decide, narrate, gates, then a route. The route sends the run to approval, to act or to finalize. Approval is a LangGraph interrupt, so the run pauses and resumes with the reviewer's decision.

- **Evidence sufficiency.** A missing field or record means no recommendation.
- **Factuality.** Every number in the language model text must match a tool result. A failing draft is replaced by the template.
- **Decision defensibility.** Independent checks run on the decision: no action below the threshold, no offer while a fault is open, consent, cooldown, benefit to cost, the offer cap and the approval requirement.

Autonomy has five levels. Level 1 informs. Level 2 recommends. Level 3 queues every action for approval. Level 4 acts inside policy and queues the rest. Level 5 is capped at level 4 while regulated mode is on.

## 7. Design choices

- **Logistic regression.** Every score has readable contributions. A gradient boosting challenger is scored beside it (AUC 0.872 against 0.868, both out of time) and never scores a customer.
- **Service before price.** A discount to a customer with an open fault spends margin and leaves the cause in place.
- **Offers always need approval.** Level 4 gives autonomy inside policy, and a commercial commitment sits outside it.
- **A unique reference per case.** It is built from the customer, the case type and the fault or offer, so a repeated write returns the existing case.
- **Escalation on conflict.** When care reports a connectivity problem and the network shows none, the case goes to a person.
- **Rules and checks written separately.** A decision that breaks a rule is caught by the second set, even when it passes its own logic.
- **Plain JavaScript frontend.** The decision logic needs nothing a framework adds.

## 8. Where to look in the code

| To see | Open |
|---|---|
| The graph, the nodes and the approval interrupt | `core/graph.py` |
| The three gates | `core/gates.py` |
| Autonomy levels | `core/autonomy.py` |
| The audit store | `core/audit.py` |
| The language model layer and its template fallback | `core/llm.py` |
| Policy rules and offer economics | `apps/service_recovery/policy.py` |
| The CRM write, retry and read-back | `apps/service_recovery/spec.py` and `systems.py` |
| The churn model and its evaluation | `apps/service_recovery/model.py` |
| The holdout pilot and uplift | `apps/service_recovery/cohort.py` |
| Follow-up logic | `apps/service_recovery/followup.py` |
| The tests | `tests/` |

## 9. Limits

- The data, the pilot and the AED figures are synthetic and illustrative.
- Follow-up field outcomes and elapsed hours are simulated on static mock data.
- The CRM is a mock. No real operator system is connected.
- Complaint-driven customers have no dedicated route, and contract changes are out of scope.
- Pending approvals live in memory and do not survive a restart.
