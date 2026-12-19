# Airtel Care and Retention Desk

## How to run

Clone the repo in your local.

Execute below commands in given sequence.
1. python --version
2. python -m venv .venv
3. .venv\Scripts\activate
4. python -m pip install -r requirements.txt
5. python generate_data.py
6. python part_a_ingest.py
7. python part_a_clean.py
8. python build_db.py
9. python run_queries.py
10. python part_b_reconcile.py
11. python part_c_stats.py
12. pytest -q tests/test_charts.py
13. python part_d_model.py
14. python part_e_extract.py
15. python app.py
16. python part_e_queue.py

## Part A - Ingest, validate and clean.

## A-1 Ticket ingestion and audit

The ticket ingestion process handeled pagination, duplicates, rate limiting, timeouts and auth errors

Three important audit findings were duplicate subscriber records, missing tenure and missing monthly charges.

The raw export contained 30 exact duplicate rows and 20 stale duplicates of existing subscriber IDs. If left untreated, these duplicates would give certain subscribers disproportionate weight during model training. Missing tenure affected 90 records, while missing monthly charges affected 60 records. Both are important churn predictors, so leaving them unresolved could reduce the usable dataset or introduce inconsistent model inputs. The audit also identified 25 missing support-call values and 90 billing-total mismatches.

## A-2 Imputation

Three imputation stratagies used:

| Strategy | Mean absolute error (INR) |
| :--- | ---: |
| Global mean | 194.38 |
| Global median | 187.15 |
| Plan specific median | 50.25 |

Plan specific median was selected because the monthly charge was varying by plan which caused the means to be representive  withing the plan than the over all value.

Global mean could be prefered when the plan inforamation is unavailable,

## Part B - Relational DB and SQL

## B-1 Engine choice and UNION vs UNION ALL

DuckDB seemed to be better choice from the three options as it proved to be more efficient for larger q08 query. In current implementation the measured q07 times were approximately 0.0056 seconds for SQLite, 0.0057 seconds for pandas and 0.0058 seconds for DuckDB. For q08 the timings were 0.0162 secpnds for SQLite, 0.223 seconds for pandas and 0.008 for DuckDB.

UNION ALL returned 1501 records and UNION returned 1261 distinct records. That gave the difference of about 240 records. UNION ALL includes the duplicates while UNION does not include the duplicates resulting in distinct values.

## B-2 Constraints prevented

- Unknown plan: Unavailable plan ID was used. 
- Duplicate: Duplicated subscriber can inflate the numbers.
- Same phone number: Two subscribers with same phone number.
- Missing name: Subscriber record without name was present.
- Orphaned ticket: Ticket was assigned to a non existing subscriber.

## Part C - Statistical evidence

## C-1 Five tests

T1 - One-sample t-test: Average ticket resolution time
- H0: The mean ticket resolution time is 24 hours.
- H1: The mean ticket resolution time is different from 24 hours.
- Result: H0 was rejected because average resolution time was more that 24 hours.

T2 - Two-sample t-test: Weekday vs weekend
- H0: The mean resolution time of weekday and weekend tickets are same.
- H1: Two means resolution are different.
- Result: Failed to reject H0 no data that defins the difference between resolution time.

T3 - Paired t-test: Agent performance before and after training
- H0: The mean difference in agent performance before and after is zero.
- H1: The mean difference is not zero.
- Result: H0 was rejected as there was plenty of evidence in change in performance after training.

T4 - On way ANOVA: Resolution times across cities
- H0: Mean resolution time is equal among 4 cities.
- H1: Mean resolution time is different for atleast 1 city.
- Result: H0 was rejected as resolution is different between all the cities.

T5 = Chi square test: City and tickets
- H0: Ticket line and city are independent
- H1: Ticket line and city are linked
- Result: H0 was rejected because distribution of tickets were different across cities

## C-2 Error rates

| Sample size | Type I error rate (true mean = 24) | Power (true mean = 28)|
| :--- | :---: | ---: |
| 40 tickets | 0.068(6.8%) | 0.260(26%) |
| 160 tickets | 0.055(5.5%) | 0.89(89.15%) |

## C-3 Charts

Average resolution time - Bar chart
- Audiance: Managers for resolution time comparision

Resolution time distribution - Histogram
- Audiance: Support manager for ticket resolution pattern

Subcriber corelation = Heatmap
- Audiance: Model training team

## Part D - Churn model, leakage check and outreach threshold

### D-1 Train/Test Split

The subscriber data set contains 2388 records with 331 churned uses. The data was split usinf 80:20 train/test split with random-state=42.

- Training: 1910
- Test: 478
- Training churns: 265
- Test churns: 66

### D-2 Data leakage investigation

A single-feature ROC-AUC scan was performed on the nine numeric candidate features and two potential leakage features: retention_offer_declined and cancellation_reason.

Leakage candidates flagged:

| Feature | ROC-AUC | Status |
| :---: | :---: | :---: |
| Retention offer declined | 0.923 | Flagged |
| Cancellation reason | 1.00 | Flagged |

Including these features could tilt model towards information that will not be available during the prediction.

### D-3 Modal comparision

16 model configurations were compared with the help of 5 fold stratified cross-validations on training data.

Logistic regression achieved the highest mean cross-validation ROC-AUC of approximately 0.878 and an F1-score of approximately 0.545.

Gradient boosting with a learning rate of 0.1 was a close alternative, achieving a mean ROC-AUC of approximately 0.870 and an F1-score of approximately 0.518.

## D-4 Class imbalance

Logestic regression strategies used:

| Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| No correction | 0.885 | 0.657 | 0.348 | 0.455 | 0.860 |
| Class-weight balanced | 0.791 | 0.373 | 0.758 | 0.500 | 0.860 |
| SMOTE | 0.793 | 0.374 | 0.742 | 0.497 | 0.857 |

Class weighting ans SMOTE substantially improved churn recall compared with unadjusted model, although both reduced precission and accurace.

The choice of strategy will depend on the objective.

## D-5 Outreach threshold, model interpretation and risk scoring

The outreach threshold was selected using the assignment's fixed business economics:

Contact cost: INR 500 per subscriber.

Retention success rate: 35% of contacted churners.

Value of a retained subscriber: INR 4,800.

The threshold analysis evaluated 13 values from 0.10 to 0.70.

The maximum net value was achieved at a threshold of 0.30, producing a net value of INR 27,160. The F1-optimal threshold was 0.25, with an F1-score of approximately 0.544 and a net value of INR 26,700.

## Part E - Care assistant

## E-1 Retires

First attempt accepted 230 tickets and 70 were rejected. Second attempt fetched 293 and rejected 7 and increased the mean attempt from 1 to 1.23. So max attempt of 2 can be accepted.

Third attempt did not improve the attempt

## E-2 Retrival grid

I selected article chunks, k=3 and threshold=0.30. This configuration produced 19 correct answers, zero wrong answers, 11 over-refusals, 10 correct refusals and zero hallucinations. It was the highest-scoring zero-wrong-answer configuration under the assignment's selection rule.

## E-3 Guard rails

The order followed is:

- Empty input
- Length limit
- Blocked keywords
- Repeated characters
- Default allow

## E-4 Priority queue

Urgency only queue orders tickets by urgency, time of creation adn ticket id.
The risk queue orders tickets by urgency, risk band and time of creation.

# Decision memo

## Recommendation: pilot a risk-aware care-assistant workflow for retention outreach, with human oversight.

Use the logistic regression model, which achieved cross-validated AUC of 0.878 and F1 of 0.545. Set the outreach threshold to 0.30: on the test set it produced a net value of ₹27,160 under the assumed ₹500 contact cost and 35% retention rate. Use two extraction attempts, which accepted 293 of 300 tickets, and article-level retrieval with k=3 and threshold 0.30, which produced 19 correct answers and zero wrong answers in the evaluation.

For the care team, prioritise urgent tickets by churn risk. The risk-aware queue achieved a 60.87% churn rate among distinct subscribers, a 4.39× lift over the 13.86% base rate. Keep a separate urgency/SLA process so low-risk customers with urgent service issues are not neglected.

# Trade off ledger

| Alternatives compared | Measured numbers and file | Choice | What it costs |
| :--- | :--- | :--- | :--- |
| A-2: Global mean, global median, plan-specific median imputation | MAE: ₹194.38, ₹187.15 and ₹50.25 respectively. outputs/imputation_experiment.csv | Plan-specific median | Requires reliable plan-level groups; small groups may produce unstable estimates. |
| B-1: SQLite, pandas and DuckDB | q08: 0.0162s, 0.2239s and 0.0086s respectively. outputs/engine_comparison.csv | DuckDB for large analytical workloads | Adds a separate analytical engine; small-dataset timings do not prove performance at 100 million rows. |
| C-2: Samples of 40 versus 160 tickets | Type I error: 6.85% versus 5.55%; power at 28 hours: 26.00% versus 89.15%. outputs/error_rates.csv | 160 tickets | Requires 120 additional tickets per study. |
| C-4: IQR multipliers 1.0, 1.5 and 3.0 | Flags 254, 160 and 34 tickets respectively. outputs/outliers.csv | IQR 1.5 | Still requires manual review of 160 tickets; the stricter rule may miss less extreme cases. |
| D-2: Logistic regression, decision tree and random forest | Logistic regression CV AUC 0.878, F1 0.545; unlimited decision tree AUC 0.671 and train accuracy 1.000; RF100 AUC 0.851 and train accuracy 1.000. outputs/model_comparison.csv | Logistic regression | Gives up some model flexibility for interpretability and lower overfitting risk. |
| D-3: No imbalance correction, class weighting and SMOTE | Recall: 0.348, 0.758 and 0.742; accuracy: 0.885, 0.791 and 0.793. outputs/imbalance_comparison.csv | Class-weighted logistic regression for retention outreach | Lower accuracy and precision; more non-churners may be contacted. |
| D-4: Net-value threshold versus F1 threshold | Threshold 0.30 gives ₹27,160; F1-optimal 0.25 gives ₹26,700. Doubled contact cost makes 0.70 best at ₹8,880. outputs/threshold_table.csv, outputs/chosen_threshold.json | Threshold 0.30 at ₹500 per contact | F1-optimal selection loses ₹460; the chosen threshold depends on the assumed contact economics. |
| E-1: One, two or three extraction attempts | Accepted: 230, 293 and 293; mean attempts: 1.0000, 1.2333 and 1.2567. outputs/extraction_tradeoff.csv | Two attempts | Adds retry cost but leaves seven malformed responses rejected. |
| E-2: Article versus window retrieval and different thresholds | Selected article, k=3, threshold 0.30: 19 correct, 0 wrong, 11 over-refusals; Hit@1 0.70. outputs/retrieval_eval.csv, outputs/rag_choice.json | Article chunks, k=3, threshold 0.30 | Sacrifices answer coverage to eliminate wrong answers in the evaluation set. |
| E-4: Urgency-only versus risk-aware queue | Churn rate: 12.00% versus 60.87%; risk-aware lift 4.39; urgency-only queue contains 17 Low-band tickets. outputs/queue_evaluation.json | Risk-aware queue for retention outreach | Some lower-risk tickets wait longer, and repeated tickets mean only 23 distinct subscribers appear in the risk-aware queue. |