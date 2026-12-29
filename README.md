# Employee Attrition Prediction Using Voting Classifier

## 1. Project Overview

This project uses machine learning to predict whether an employee will leave an organisation. It combines Random Forest, Gradient Boosting and XGBoost through a Voting Classifier.

The objective is to compare three voting methods and find out whether combining models helps detect more departures than the individual classifiers.

## 2. Problem Statement

Employee turnover increases recruitment and training costs. HR teams can use patterns in overtime, tenure and job satisfaction to identify workplace issues worth investigating.

Only 16.12% of employees in the dataset left. A model that predicts everyone will stay would achieve nearly 84% accuracy while missing every departure. The challenge is to identify employees who leave while keeping false alarms manageable.

## 3. Dataset Description

**Dataset** — HR Employee Attrition (`HR_Employee_Attrition (1).csv`)

The dataset contains 1,470 records and 35 columns with no missing values. Of these employees, 237 left and 1,233 stayed.

### Features

| Feature | Description |
| --- | --- |
| Age | Employee's age in years |
| Gender, MaritalStatus | Demographic information |
| Education, EducationField | Education level and field of study |
| DistanceFromHome | Distance between home and work |
| Department, JobRole, JobLevel | Department, position and seniority |
| BusinessTravel, OverTime | Travel frequency and overtime status |
| JobInvolvement, JobSatisfaction | Involvement in and satisfaction with the job |
| EnvironmentSatisfaction, RelationshipSatisfaction | Ratings of the workplace and professional relationships |
| WorkLifeBalance | Work-life balance rating |
| MonthlyIncome | Monthly earnings |
| DailyRate, HourlyRate, MonthlyRate | Recorded pay rates |
| PercentSalaryHike, StockOptionLevel | Salary increase and stock option level |
| PerformanceRating, TrainingTimesLastYear | Performance rating and training frequency |
| NumCompaniesWorked, TotalWorkingYears | Number of employers and total work experience |
| YearsAtCompany, YearsInCurrentRole | Time with the organisation and in the current role |
| YearsSinceLastPromotion, YearsWithCurrManager | Time since promotion and time with the current manager |

**Target variable** — `Attrition` (Yes = 1, No = 0).

The notebook removes three constant columns (`EmployeeCount`, `StandardHours` and `Over18`) and the unique identifier `EmployeeNumber`. This leaves 30 predictors before one-hot encoding.

## 4. Concepts Used

- Supervised binary classification
- Exploratory data analysis (EDA)
- Data cleaning and feature selection
- One-hot encoding and feature scaling
- Stratified sampling and cross-validation
- Hyperparameter tuning
- Ensemble learning and decision threshold selection

## 5. Algorithms Used

- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier

The **Voting Classifier** combines these three models using the following methods.

| Voting method | How it predicts attrition |
| --- | --- |
| Hard voting | At least two of the three classifiers predict Yes. |
| Simple soft voting | The mean probability of Yes exceeds 0.50. |
| Weighted soft voting | The weighted mean probability of Yes exceeds 0.50. Weights are proportional to cross-validation average precision. |

## 6. Implementation Workflow

1. Load the CSV and check for missing values, duplicates and constant columns.
2. Encode the target and remove the four uninformative columns.
3. Split the data into training (60%), validation (20%) and test (20%) sets using stratified sampling and random seed 42.
4. Explore feature distributions, correlations and attrition rates in the training set.
5. Build a pipeline to standardise numeric features and encode categorical variables.
6. Tune each classifier using GridSearchCV with three stratified folds.
7. Calculate voting weights from cross-validation scores and train all three ensembles.
8. Select the voting method by validation F1, breaking ties with ROC-AUC.
9. Compare probability thresholds on the validation set.
10. Evaluate the models on 294 unseen test records using classification metrics, confusion matrices and ROC curves.

## 7. Evaluation Metrics

- **Accuracy** measures the proportion of all predictions that were correct.
- **Precision** measures the proportion of flagged employees who actually left.
- **Recall** measures the proportion of actual departures the model detected.
- **F1-score** combines precision and recall using their harmonic mean.
- **ROC-AUC** measures how well the model ranks employees who left above those who stayed.

### Test Results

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

For hard voting, ROC-AUC uses the fraction of Yes votes as the ranking score. Simple soft voting won the validation tie on ROC-AUC. A separate validation experiment selected 0.40 as its alternative threshold.

## 8. Tech Stack

| Purpose | Tools |
| --- | --- |
| Programming language | Python |
| Data analysis | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost |
| Development environment | Google Colab, Jupyter Notebook |

## 9. Installation and Usage

### Google Colab

1. Download [Employee_Attrition_Voting_Classifier.ipynb](Employee_Attrition_Voting_Classifier.ipynb) and have `HR_Employee_Attrition (1).csv` ready on your computer.
2. Open [Google Colab](https://colab.research.google.com/) and choose **File → Upload notebook**. Select the notebook.
3. Choose **Runtime → Run all**. A CPU runtime is sufficient.
4. In **Section 2**, click **Choose Files** and select the CSV. If you already uploaded it through the **Files** sidebar, the notebook automatically loads it when exactly one CSV matches `*Attrition*.csv` in the working directory.
5. Check that the output shows `(1470, 35)`. The comparison table, confusion matrices and ROC curves appear in **Section 9**.

### Local Jupyter Notebook

Clone the repository and enter the project directory.

```bash
git clone https://github.com/Saquib2901/Employee-Attrition-Prediction-Using-Voting-Classifier.git
cd Employee-Attrition-Prediction-Using-Voting-Classifier
```

Place the CSV beside the notebook if it is missing. Install the dependencies and launch Jupyter.

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn "scikit-learn>=1.2" xgboost
jupyter notebook
```

Open `Employee_Attrition_Voting_Classifier.ipynb` and run the cells sequentially.

## 10. Project Structure

```text
Employee-Attrition-Prediction-Using-Voting-Classifier/
├── README.md
├── Employee_Attrition_Voting_Classifier.ipynb
└── HR_Employee_Attrition (1).csv
```

## 11. Future Improvements

- Compare class weighting and resampling techniques to improve recall.
- Evaluate the models on employees from a later period.
- Check whether error rates differ across demographic groups.
- Investigate the relationship between overtime and attrition using additional workplace data.

## 12. Conclusion

All three standard voting methods achieved **85.37% accuracy** but detected only **8 of 47 departures**. Lowering the simple soft voting threshold from 0.50 to 0.40 detected two more departures and raised one additional false alarm.

Gradient Boosting alone achieved the highest test F1-score (0.3492). On this split, combining the models did not improve F1. The low recall limits the usefulness of these predictions for individual retention decisions.
