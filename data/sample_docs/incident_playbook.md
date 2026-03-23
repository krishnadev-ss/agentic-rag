# Incident Response Playbook

## Severity Definitions

- P1: Production outage or critical business workflow unavailable for more than five minutes.
- P2: Material degradation with workaround available.
- P3: Minor defect or low-risk issue.

## Communication Standards

During a P1 incident, the incident commander must post updates every 30 minutes.
The status page must be updated within 20 minutes of incident confirmation.
Customer-facing summaries should only include verified facts and the current mitigation plan.

## Resolution Criteria

A P1 incident can be resolved when:

1. Error rate returns to baseline for 30 consecutive minutes.
2. Data integrity checks complete successfully.
3. Customer support confirms that the affected workflow is healthy.
