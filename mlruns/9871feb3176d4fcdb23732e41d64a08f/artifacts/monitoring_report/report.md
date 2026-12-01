# Monitoring report: 2026-12-01T14:22:59+00:00

- Model: XGBoost (tuned) (registry version 1)
- Window: last 7 days, 3130 predictions, 2181 with known outcome, 20 invalid requests
- Reference: validation_v2.csv scored by the deployed model (142,659 customers)
- **Result: ALERT (5)**

## Alerts

- invalid_request_rate: 20 of 180 requests rejected (11.1%); most common fields: {'late_payments': 5, 'has_tech_support': 4, 'num_complaints': 4}
- data_drift: 3 of 8 inputs changed significantly (PSI > 0.2): contract, customer_satisfaction, num_complaints
- prediction_drift_psi: PSI of churn_probability = 0.863
- predicted_churn_rate: 61.1% of customers predicted to churn vs 23.7% in the reference
- roc_auc: ROC-AUC 0.492 vs reference 0.687 on 2181 customers with known outcome

## Checks

| Check | Value | Threshold | Status | Detail |
|---|---|---|---|---|
| request_volume_change |  |  | skipped | previous window has only 0 predictions |
| invalid_request_rate | 0.1111 | 0.1 | ALERT | 20 of 180 requests rejected (11.1%); most common fields: {'late_payments': 5, 'has_tech_support': 4, 'num_complaints': 4} |
| psi_contract | 0.8738 | 0.2 | ALERT | reference mean/share {one_year: 55%, two_year: 43%, month_to_month: 2%} -> current {one_year: 39%, two_year: 31%, month_to_month: 31%} |
| psi_customer_satisfaction | 3.1534 | 0.2 | ALERT | reference mean/share 6.15 -> current 4.32 |
| psi_num_complaints | 0.8874 | 0.2 | ALERT | reference mean/share 0.71 -> current 1.70 |
| psi_num_service_calls | 0.0029 | 0.2 | OK | reference mean/share 1.77 -> current 1.70 |
| psi_late_payments | 0.0001 | 0.2 | OK | reference mean/share 0.40 -> current 0.41 |
| psi_num_services | 0.0006 | 0.2 | OK | reference mean/share 2.56 -> current 2.55 |
| psi_has_tech_support | 0.0 | 0.2 | OK | reference mean/share {0: 50%, 1: 50%} -> current {0: 50%, 1: 50%} |
| psi_has_online_security | 0.0 | 0.2 | OK | reference mean/share {0: 66%, 1: 34%} -> current {0: 66%, 1: 34%} |
| data_drift | 3.0 | 0 | ALERT | 3 of 8 inputs changed significantly (PSI > 0.2): contract, customer_satisfaction, num_complaints |
| prediction_drift_psi | 0.8629 | 0.2 | ALERT | PSI of churn_probability = 0.863 |
| predicted_churn_rate | 0.6112 | 0.1 | ALERT | 61.1% of customers predicted to churn vs 23.7% in the reference |
| roc_auc | 0.4919 | 0.6372 | ALERT | ROC-AUC 0.492 vs reference 0.687 on 2181 customers with known outcome |
| recall | 0.6018 | 0.3089 | OK | recall 0.602 vs reference 0.459 |
| pr_auc | 0.2501 |  | OK | PR-AUC 0.250 vs reference 0.202 (actual churn rate 25.0%) |
