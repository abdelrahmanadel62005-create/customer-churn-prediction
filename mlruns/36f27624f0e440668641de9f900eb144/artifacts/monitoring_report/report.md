# Monitoring report: 2026-12-01T14:20:36+00:00

- Model: XGBoost (tuned) (registry version 1)
- Window: last 7 days, 3060 predictions, 2132 with known outcome, 90 invalid requests
- Reference: validation_v2.csv scored by the deployed model (142,659 customers)
- **Result: ALERT (5)**

## Alerts

- invalid_request_rate: 90 of 180 requests rejected (50.0%); most common fields: {'late_payments': 23, 'num_complaints': 19, 'contract': 18}
- data_drift: 2 of 8 inputs changed significantly (PSI > 0.2): customer_satisfaction, num_complaints
- prediction_drift_psi: PSI of churn_probability = 0.517
- predicted_churn_rate: 50.5% of customers predicted to churn vs 23.7% in the reference
- roc_auc: ROC-AUC 0.528 vs reference 0.687 on 2132 customers with known outcome

## Checks

| Check | Value | Threshold | Status | Detail |
|---|---|---|---|---|
| request_volume_change |  |  | skipped | previous window has only 0 predictions |
| invalid_request_rate | 0.5 | 0.1 | ALERT | 90 of 180 requests rejected (50.0%); most common fields: {'late_payments': 23, 'num_complaints': 19, 'contract': 18} |
| psi_contract | 0.1785 | 0.2 | WARNING | reference mean/share {one_year: 55%, two_year: 43%, month_to_month: 2%} -> current {one_year: 49%, two_year: 40%, month_to_month: 12%} |
| psi_customer_satisfaction | 3.1546 | 0.2 | ALERT | reference mean/share 6.15 -> current 4.32 |
| psi_num_complaints | 0.9858 | 0.2 | ALERT | reference mean/share 0.71 -> current 1.75 |
| psi_num_service_calls | 0.0013 | 0.2 | OK | reference mean/share 1.77 -> current 1.78 |
| psi_late_payments | 0.0 | 0.2 | OK | reference mean/share 0.40 -> current 0.40 |
| psi_num_services | 0.0004 | 0.2 | OK | reference mean/share 2.56 -> current 2.58 |
| psi_has_tech_support | 0.0 | 0.2 | OK | reference mean/share {0: 50%, 1: 50%} -> current {0: 50%, 1: 50%} |
| psi_has_online_security | 0.0002 | 0.2 | OK | reference mean/share {0: 66%, 1: 34%} -> current {0: 65%, 1: 35%} |
| data_drift | 2.0 | 0 | ALERT | 2 of 8 inputs changed significantly (PSI > 0.2): customer_satisfaction, num_complaints |
| prediction_drift_psi | 0.5168 | 0.2 | ALERT | PSI of churn_probability = 0.517 |
| predicted_churn_rate | 0.5046 | 0.1 | ALERT | 50.5% of customers predicted to churn vs 23.7% in the reference |
| roc_auc | 0.5284 | 0.6372 | ALERT | ROC-AUC 0.528 vs reference 0.687 on 2132 customers with known outcome |
| recall | 0.5264 | 0.3089 | OK | recall 0.526 vs reference 0.459 |
| pr_auc | 0.2689 |  | OK | PR-AUC 0.269 vs reference 0.202 (actual churn rate 24.9%) |
