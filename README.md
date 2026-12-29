# Employee Attrition Prediction Using a Voting Classifier

Can combining Random Forest, Gradient Boosting and XGBoost help identify employees who leave? This project compares three voting strategies with the individual classifiers using a binary target, `Attrition` (Yes = 1, No = 0).

**Key finding:** All three standard voting methods achieved 85.37% test accuracy, but each detected only 8 of 47 departures. Gradient Boosting alone achieved the highest test F1 score.

## Run in Google Colab

1. Download [Employee_Attrition_Voting_Classifier.ipynb](Employee_Attrition_Voting_Classifier.ipynb) and have `HR_Employee_Attrition (1).csv` ready on your computer.
2. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**. Select the notebook.
3. Choose **Runtime → Run all**. A CPU runtime is sufficient.
4. In **Section 2**, click **Choose Files** and select the CSV. If you already uploaded it through the **Files** sidebar, the notebook automatically loads it when exactly one CSV matches `*Attrition*.csv` in the working directory.
5. Check that the output shows `(1470, 35)`. The comparison table, confusion matrices and ROC curves appear in **Section 9**.

If Colab starts a fresh runtime, upload the CSV again. To run locally in Jupyter, place the CSV beside the notebook and start Jupyter in that directory. Install the dependencies with the following command.

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn "scikit-learn>=1.2" xgboost
```

## Dataset

The supplied CSV contains **1,470 employee records** and **35 columns**, with no missing values. Of these employees, 237 left (16.12%) and 1,233 stayed (83.88%). The predictors cover demographics, job role, tenure, overtime, satisfaction, compensation and performance.

The notebook removes three constant columns (`EmployeeCount`, `StandardHours` and `Over18`) and the unique identifier `EmployeeNumber`. This leaves 30 predictors before one-hot encoding.

## Method

1. **Split the data.** Stratified sampling with random seed 42 allocates 882 records to training, 294 to validation and 294 to testing.
2. **Explore the training set.** Plot feature distributions, group-level attrition rates and numeric correlations. In the training set, 26.9% of employees who worked overtime left, compared with 11.7% of those who did not. This association alone cannot establish why they left.
3. **Prepare features.** A scikit-learn pipeline standardises numeric features and one-hot encodes categories. Each cross-validation fold fits its own preprocessing steps.
4. **Tune the models.** GridSearchCV compares four parameter combinations per classifier using three stratified folds and average precision.
5. **Select a voting method.** Rank the ensembles by validation F1 and break ties using validation ROC-AUC. Evaluate the selected method and comparison models on the held-out test set.

| Voting method | How it predicts attrition |
| --- | --- |
| Hard voting | At least two of the three classifiers predict Yes. |
| Simple soft voting | The mean probability of Yes exceeds 0.50. |
| Weighted soft voting | The weighted mean probability of Yes exceeds 0.50. Weights are proportional to cross-validation average precision. |

The fitted weights were 30.83% for Random Forest, 34.28% for Gradient Boosting and 34.90% for XGBoost, rounded independently. For hard voting, ROC-AUC uses the fraction of Yes votes as the ranking score.

## Test results

Precision, recall and F1 refer to employees who left. The baseline predicts that everyone stays.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always No | 84.01% | 0.00% | 0.00% | 0.0000 | 0.5000 |
| Random Forest | 84.69% | 62.50% | 10.64% | 0.1818 | 0.7848 |
| Gradient Boosting | 86.05% | 68.75% | 23.40% | **0.3492** | 0.7774 |
| XGBoost | 85.37% | 66.67% | 17.02% | 0.2712 | 0.7837 |
| Hard voting | 85.37% | 66.67% | 17.02% | 0.2712 | 0.6066 |
| Simple soft voting | 85.37% | 66.67% | 17.02% | 0.2712 | 0.7895 |
| Weighted soft voting | 85.37% | 66.67% | 17.02% | 0.2712 | **0.7896** |
| Simple soft voting at 0.40 | 85.71% | 66.67% | 21.28% | 0.3226 | 0.7895 |

### What changed when the threshold was lowered?

All three ensembles tied on validation F1 (0.4375). Simple soft voting won the tie on validation ROC-AUC. A separate validation experiment selected a threshold of 0.40 for this model.

| Simple soft voting threshold | Departures detected | Departures missed | False alarms |
| --- | ---: | ---: | ---: |
| 0.50 | 8 | 39 | 4 |
| 0.40 | 10 | 37 | 5 |

The lower threshold detected two additional departures at the cost of one extra false alarm. Even with this adjustment, the ensemble missed most departures. The high baseline accuracy explains why recall and F1 matter in this project.

## Limitations and next steps

These results come from one split with only 47 departures in the test set. The dataset gives no time horizon for a prediction or reason for leaving. Before considering operational use, evaluate on a later cohort, compare class-weighted models and check error rates across demographic groups. Use the findings to guide voluntary feedback and workload reviews. Avoid using individual predictions for promotion or disciplinary decisions.
