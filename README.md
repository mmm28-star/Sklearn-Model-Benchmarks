# Sklearn Model Benchmarks

A small set of notebooks that benchmark common scikit-learn models on three standard datasets. The aim is to see how the choice of metric changes which model looks best, especially when classes are imbalanced.

## What is inside

- `notebooks/BreastCancer.ipynb`: balanced classification. Logistic Regression, SVM, Random Forest and Gradient Boosting, scored on accuracy, precision, recall, F1, ROC-AUC and training time.
- `notebooks/PimaDiabetes.ipynb`: imbalanced classification (65% / 35%). The same models trained twice, once with defaults and once with class weights, and compared on precision, recall, F1, ROC-AUC and PR-AUC.
- `notebooks/CaliforniaHousing.ipynb`: regression. Linear Regression, SVR, Random Forest and Gradient Boosting, scored on MAE, MSE, RMSE and R2.

## Running it

```
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the cells from top to bottom. The diabetes and housing notebooks fetch their data online, so the first run needs a connection.

## Main observations

- On the breast cancer data, Logistic Regression and the RBF SVM tied on every metric with 112 of 114 test rows correct, and Logistic Regression trained fastest.
- On California housing, Random Forest had the lowest error (RMSE 0.506, R2 0.805) and Linear Regression the highest (RMSE 0.746, R2 0.576). Training time for Random Forest was about 12 seconds against a few milliseconds for the linear model.
- On the diabetes data, class weighting raised recall for all four models, for example Logistic Regression from 0.519 to 0.704, and lowered precision for all four. Accuracy alone would have hidden this trade-off, which is why the notebook also reports PR-AUC.

## Limitations

- Single 80/20 split with a fixed seed, no cross-validation.
- No hyperparameter search.
- Zeros in several diabetes columns are left as they are.
- Results are for these datasets only and should not be treated as general rankings of the models.

## Cross-validation check

On the breast cancer data, 5-fold stratified cross-validation (accuracy, mean and standard deviation) gives: Logistic Regression 0.974 ± 0.017, SVM (RBF) 0.977 ± 0.016, Random Forest 0.956 ± 0.012, Gradient Boosting 0.947 ± 0.018. The two leading models are within one standard deviation of each other, so the single-split tie is not a real difference.

## Possible next steps

- Replace the single split with repeated cross-validation.
- Tune the Random Forest and Gradient Boosting settings with a small grid search.
- Compare class weighting with SMOTE on the diabetes data.
