# Monitoring report: 2026-12-01T14:22:46+00:00

- Model: XGBoost (tuned) (registry version 1)
- Window: last 7 days, 3149 predictions, 2207 with known outcome, 1 invalid requests
- Reference: validation_v2.csv scored by the deployed model (142,659 customers)
- **Result: no alerts**

## Checks

| Check | Value | Threshold | Status | Detail |
|---|---|---|---|---|
| request_volume_change |  |  | skipped | previous window has only 0 predictions |
| invalid_request_rate | 0.0056 | 0.1 | OK | 1 of 180 requests rejected (0.6%); most common fields: {'has_tech_support': 1} |
| psi_contract | 0.0001 | 0.2 | OK | reference mean/share {one_year: 55%, two_year: 43%, month_to_month: 2%} -> current {one_year: 55%, two_year: 43%, month_to_month: 2%} |
| psi_customer_satisfaction | 0.002 | 0.2 | OK | reference mean/share 6.15 -> current 6.15 |
| psi_num_complaints | 0.0004 | 0.2 | OK | reference mean/share 0.71 -> current 0.72 |
| psi_num_service_calls | 0.0006 | 0.2 | OK | reference mean/share 1.77 -> current 1.79 |
| psi_late_payments | 0.0001 | 0.2 | OK | reference mean/share 0.40 -> current 0.42 |
| psi_num_services | 0.0011 | 0.2 | OK | reference mean/share 2.56 -> current 2.56 |
| psi_has_tech_support | 0.0 | 0.2 | OK | reference mean/share {0: 50%, 1: 50%} -> current {0: 50%, 1: 50%} |
| psi_has_online_security | 0.0 | 0.2 | OK | reference mean/share {0: 66%, 1: 34%} -> current {0: 66%, 1: 34%} |
| data_drift | 0.0 | 0 | OK | 0 of 8 inputs changed significantly (PSI > 0.2) |
| prediction_drift_psi | 0.0043 | 0.2 | OK | PSI of churn_probability = 0.004 |
| predicted_churn_rate | 0.235 | 0.1 | OK | 23.5% of customers predicted to churn vs 23.7% in the reference |
| roc_auc | 0.6701 | 0.6372 | OK | ROC-AUC 0.670 vs reference 0.687 on 2207 customers with known outcome |
| recall | 0.4515 | 0.3089 | OK | recall 0.451 vs reference 0.459 |
| pr_auc | 0.1685 |  | OK | PR-AUC 0.168 vs reference 0.202 (actual churn rate 9.3%) |
