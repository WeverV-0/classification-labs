# Classification labs

Labs from the university course "Classification and clustering methods in data mining" (Taras Shevchenko National University of Kyiv, 2nd year).

## Lab 2. Customer churn: decision tree vs Naive Bayes

Task: predict which customers of a telecom company will leave, and compare two different models on the same data.

Data: Telco Customer Churn, 7043 customers, 19 features, 26.5% of customers left. The split is 70/30, all parameters are chosen by 5-fold cross-validation on the training part.

### Results

Test set, 2113 customers. Always predicting "stays" gives 0.735 accuracy.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Tree, no limits | 0.720 | 0.473 | 0.465 | 0.469 | 0.639 |
| Tree, pruned | **0.802** | 0.653 | 0.544 | 0.593 | 0.833 |
| Tree, depth 3 | 0.788 | **0.692** | 0.360 | 0.474 | 0.820 |
| Naive Bayes, mixed | 0.772 | 0.556 | 0.709 | **0.623** | 0.830 |
| Naive Bayes, mixed, log(TotalCharges) | 0.769 | 0.551 | 0.704 | 0.618 | **0.838** |
| Gaussian Naive Bayes on all features | 0.738 | 0.505 | **0.765** | 0.608 | 0.827 |

### What I found

- A tree without limits memorizes the training data: 0.998 accuracy on train, 0.721 on test. This is worse than always predicting "stays".
- Contract type is the most important feature. The highest churn, 70%, is among customers with a month-to-month contract, fiber optic internet and tenure up to 14.5 months.
- The Naive Bayes independence assumption does not hold here: tenure and TotalCharges have a correlation of 0.95 among customers who left. The probabilities become too confident, but the ranking of customers is still good.
- The pruned tree and Naive Bayes have almost the same AUC. The tree is more precise, Naive Bayes finds more of the customers who leave. The choice depends on what costs more: missing a customer or contacting one who was going to stay.
- On small samples (up to 500 customers) Naive Bayes is better, from 1000 the tree is better.

### Limitations

All results come from one split with `random_state=42`, so differences below 1 percentage point should be treated as noise.

Full report (in Ukrainian): [reports/lab2_report.pdf](reports/lab2_report.pdf)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook lab2_churn_tree_vs_bayes.ipynb
```

The dataset is downloaded automatically from Kaggle: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). It is not included in this repository.
