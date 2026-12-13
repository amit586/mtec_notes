# Week 10: Linear regression and evaluating predictions

Beginner-friendly MTech final-exam notes with worked examples, corrected lecture code, coding practice, MCQs and offline plots.

## 1. What this week covers

The lecture notebook `LinearRegression.ipynb` loads Iris data, examines numerical features, applies mean-centered range scaling, encodes classes, builds a linear regressor using a matrix equation, and asks you to implement inference and evaluation.

Some notebook code is incomplete or incorrect. These notes explain the intended ideas and provide working replacements, while identifying those differences explicitly. The related Assignment 4 take-home uses genuine continuous house prices as the target; its workflow is covered as an extension.

| Priority | Topic | What to practice |
|---|---|---|
| Highest | Prediction equation, intercept, design matrix and least squares | Write correct shapes and inference code |
| Highest | Regression versus classification; residuals and metrics | Choose meaningful evaluation and explain signs |
| High | Preprocessing, splitting and fair model comparisons | Preserve labels and avoid leakage |
| High | Notebook bugs and singular/collinear inputs | Correct parameter handling and use a stable solver |
| Assignment extension | Ames cleaning, log target, group errors and one-hot features | Follow the specified data/metric conventions |

Read the small three-point example before the full Iris model. Run Python blocks in order in a fresh notebook. For local file examples, use `Lectures/Week 10` as the working directory. The HTML includes plots, a line-fitting control and a binary-classification threshold demonstration.

## 2. Regression versus classification

**Regression** predicts a numerical quantity, such as a house's price or a flower's petal width. **Classification** predicts a category, such as a flower's species.

A linear regressor returns a real-valued prediction. It does not automatically turn that value into a class, and its output is not automatically a probability.

The lecture assigns numeric codes to three Iris species and regresses those codes. That demonstrates matrix fitting, but it imposes arbitrary numerical order/distances on categories. Swapping the category codes can change the fit even though the classification problem has not changed.

Therefore we distinguish:

- **Lecture reproduction:** fit the supplied encoded labels and understand the mathematics/code.
- **Proper regression example:** predict continuous petal width from measurements.
- **Classification evaluation:** first specify a discrete decision rule, then compute confusion counts.

For a category problem, an appropriate classifier is usually the better modeling choice. The assignment's permitted model is `LinearRegression`, so follow its rules for its continuous price target.

## 3. A straight-line model: slope and intercept

For one feature, the prediction is `y_hat = b + m*x`. The slope m is the predicted change in y for one-unit increase in x. The intercept b is the prediction at x=0.

```python
import numpy as np

x = np.array([1.,2.,3.])
m,b = 1.5,0.
pred = b+m*x
print(pred) # [1.5 3. 4.5]
```

The feature's units matter. If x is centimetres and y is centimetres, slope is output centimetres per input centimetre. If y is dollars and x is square feet, slope has dollars-per-square-foot units.

An intercept can be mathematically useful even when x=0 is outside observed data and lacks a sensible real-world interpretation. Predictions far outside training ranges are **extrapolation** and can be unreliable.

For several features, `y_hat = b + w1*x1 + ... + wd*xd`. There is one intercept for one scalar target, not one unrelated bias per feature. A coefficient describes a change holding the other modeled features fixed; it is not automatically a causal effect.

## 4. Why we need least squares

Real data rarely lies exactly on one straight line. We need a rule for choosing among many candidate lines. Ordinary least squares minimizes the sum of squared residuals.

A **residual** is `actual − predicted`: `e_i = y_i − y_hat_i`. Positive means underprediction, negative means overprediction. Some optimization code uses predicted−actual instead; squared loss is the same, but signs in formulas must remain consistent.

For x=[1,2,3] and y=[2,2,5], the line with m=1.5,b=0 gives:

| x | Actual y | Predicted | Residual | Squared residual |
|---:|---:|---:|---:|---:|
| 1 | 2 | 1.5 | 0.5 | 0.25 |
| 2 | 2 | 3 | −1 | 1 |
| 3 | 5 | 4.5 | 0.5 | 0.25 |

SSE=1.5 and MSE=SSE/3=0.5. Minimizing SSE or MSE gives the same parameters when the sample count is fixed.

Squaring prevents positive and negative errors from cancelling and penalizes large mistakes strongly. A mean residual near zero does not prove accuracy: errors −10 and +10 have mean zero but large magnitude.

![Least-squares line and vertical residuals](Week_10_Figures/01_small_fit.png)

**Memory tip:** prediction is on the line; residual is the vertical gap from prediction to the actual point.

## 5. Solve a one-feature example by hand

For a line with an intercept and a nonconstant x:

```text
m = sum((x−mean(x))*(y−mean(y))) / sum((x−mean(x))**2)
b = mean(y) − m*mean(x)
```

For x=[1,2,3], mean(x)=2; for y=[2,2,5], mean(y)=3. Centered x is [−1,0,1], and centered y is [−1,−1,2]. Their product sums to 3; squared centered x sums to 2. Therefore m=3/2=1.5 and b=3−1.5*2=0.

```python
def fit_line(x,y):
    x = np.asarray(x,dtype=float)
    y = np.asarray(y,dtype=float)
    if x.ndim!=1 or y.shape!=x.shape or x.size==0:
        raise ValueError('Need matching, nonempty 1-D arrays')
    denominator = np.sum((x-x.mean())**2)
    if denominator==0:
        raise ValueError('A unique slope requires varying x')
    slope = np.sum((x-x.mean())*(y-y.mean()))/denominator
    intercept = y.mean()-slope*x.mean()
    return intercept,slope

x = np.array([1.,2.,3.]);y = np.array([2.,2.,5.])
b,m = fit_line(x,y)
print(b,m) # 0.0 1.5
```

The two-point formula `(y2−y1)/(x2−x1)` defines a line through those two points. It is not the general best-fit formula for several noisy points. A constant feature cannot identify a unique intercept/slope decomposition without another convention.

With a fitted intercept, the least-squares line passes through the training point `(mean(x),mean(y))`. This is a property of the training fit, not a claim that unseen residuals have mean zero.

## 6. Design matrix: include the intercept using ones

For X with n samples and d features, add a first column of ones to form the **design matrix** D. Let beta contain the intercept first, then the d slopes.

```python
X = np.array([[1.],[2.],[3.]])
D = np.column_stack([np.ones(len(X)),X])
beta = np.array([0.,1.5])
print(D) # [[1. 1.], [1. 2.], [1. 3.]]
print(D@beta) # [1.5 3. 4.5]
```

| Quantity | Shape | Meaning |
|---|---|---|
| X | `(n,d)` | Original features |
| Ones column | `(n,1)` | Bias feature |
| D | `(n,d+1)` | Design matrix |
| beta | `(d+1,)` | Intercept followed by slopes |
| y / prediction | `(n,)` | One target/prediction per sample |
| D.T@D | `(d+1,d+1)` | Square Gram matrix |
| D.T@y | `(d+1,)` | Right side of normal equations |

A one-feature scikit-learn input still needs two dimensions: use `x[:,None]` or `df[['petal_length']]`. `df['petal_length']` gives a 1-D Series and is not the same input shape.

For one new sample with d features, use shape `(1,d)`. A bare `(d,)` array is ambiguous across APIs and often rejected by model prediction methods.

## 7. Normal equations and a stable numerical implementation

Least squares minimizes `||y−D@beta||²`. The optimal normal equations are:

`D.T@D@beta = D.T@y`.

If D has independent columns, the theoretical closed form is `beta = inv(D.T@D)@D.T@y`. The **inverse is essential** in that formula; omitting it is not a harmless notation change.

The normal equations arise because the residual is orthogonal to the design columns at an optimum: `D.T@(y−D@beta)=0`. Differentiating squared loss gives the same condition.

Do not form the inverse as your default computational strategy. `np.linalg.lstsq` directly solves the least-squares problem and also handles rank-deficient designs using a minimum-norm solution [D1].

```python
def fit_ols(X,y):
    X = np.asarray(X,dtype=float)
    y = np.asarray(y,dtype=float)
    if X.ndim!=2 or X.shape[0]==0 or y.shape!=(X.shape[0],):
        raise ValueError('Need a nonempty (n,d) feature matrix and (n,) target')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Values must be finite; handle missing data first')
    D = np.column_stack([np.ones(len(X)),X])
    beta,_,_,_ = np.linalg.lstsq(D,y,rcond=None)
    return float(beta[0]),beta[1:]

def predict_ols(X,params):
    X = np.asarray(X,dtype=float)
    intercept,weights = params
    weights = np.asarray(weights,dtype=float)
    if X.ndim!=2 or weights.ndim!=1 or X.shape[1]!=len(weights):
        raise ValueError('Feature columns must match the weight vector')
    return X@weights+intercept

X = np.array([[1.],[2.],[3.]])
y = np.array([2.,2.,5.])
params = fit_ols(X,y)
print(params) # (0.0 approximately, array([1.5]))
print(predict_ols(X,params)) # [1.5 3. 4.5]
```

The solver's returned residual-summary array can be empty in rank-deficient or non-overdetermined cases; that does not prove perfect fit. Calculate predictions and residuals yourself when needed.

`D.T@D` squares the condition-number ratio of D when full rank, so normal-equation computations can amplify numerical problems. QR/SVD-based least squares is preferable for demanding cases; Week 8/9 explains the relevant matrix ideas.

## 8. Rank, collinearity and coefficient interpretation

If one feature is twice another, their coefficients cannot be uniquely identified: many combinations give the same prediction. With an intercept, a constant feature duplicates the ones column too.

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
y = np.array([3.,6.,9.])
params = fit_ols(X,y)
assert np.allclose(predict_ols(X,params),y)
D = np.column_stack([np.ones(len(X)),X])
print(np.linalg.matrix_rank(D)) # 2, smaller than its 3 columns
```

`inv(D.T@D)` fails mathematically for this singular design, while lstsq still provides a solution. A unique set of coefficients and a useful set of predictions are different questions.

Near-collinear features can cause unstable coefficients even without exact singularity. Large positive and negative slopes can offset each other. Do not equate a large raw coefficient with the most important feature without considering units, dependencies and the model context.

Least-squares fitting does not require normally distributed targets. Statistical assumptions matter for uncertainty estimates and interpretation, but the numerical minimization can be performed without them. Regression association alone does not establish causality.

## 9. Load the local Iris dataset correctly

The lecture's `/content/iris.data` path is for Google Colab. The supplied file is next to these notes; use the local name from the Week 10 working directory.

```python
import pandas as pd

columns = ['sepal_length','sepal_width','petal_length','petal_width','class']
df = pd.read_csv('iris.data',names=columns)
numeric_columns = columns[:-1]
print(df.shape) # (150,5)
print(df['class'].value_counts().to_dict())
# 50 each: Iris-setosa, Iris-versicolor, Iris-virginica
print(df.isna().sum().sum()) # 0
```

This file has no header, so explicitly supplying names prevents the first observation from being treated as column headings. The four measurements are in centimetres. `iris.names` documents the dataset and historical discrepancies with other Iris versions; use the provided local data consistently for reproduction.

Numerical means from the file are approximately `[5.8433,3.0540,3.7587,1.1987]`. pandas' default variances are sample variances, approximately `[.6857,.1880,3.1132,.5824]`.

```python
print(df[numeric_columns].mean().round(4).tolist())
# [5.8433,3.054,3.7587,1.1987]
print(df[numeric_columns].var().round(4).tolist())
# [.6857,.188,3.1132,.5824]
```

## 10. The notebook's normalization is mean-centered range scaling

Its formula is `(x−mean(x))/(max(x)−min(x))`. That is different from both standardization and ordinary min–max scaling.

| Method | Formula | Key property for nonconstant training feature |
|---|---|---|
| Lecture scaling | `(x−mean)/range` | Mean zero; resulting range spans 1 |
| Min–max | `(x−min)/range` | Minimum 0 and maximum 1 |
| Z-score | `(x−mean)/std` | Mean 0 and std 1 under matched convention |

```python
x = np.array([1.,2.,4.,5.])
scaled = (x-x.mean())/np.ptp(x)
print(scaled) # [-.5 -.25 .25 .5]
```

Mean-centered range scaling does not always produce the interval [−.5,.5]; that happens here because the mean is the midrange. For skewed values, the interval is asymmetric around zero.

The notebook loops over the text class column too. Its broad exception prints a message and implicitly returns None, which then replaces the class column in n_df. Select numerical columns explicitly and preserve labels instead:

```python
numeric = df[numeric_columns]
means = numeric.mean()
ranges = numeric.max()-numeric.min()
safe_ranges = ranges.where(ranges!=0,1)
n_df = df.copy()
n_df[numeric_columns] = (numeric-means)/safe_ranges
assert n_df['class'].equals(df['class'])
print(n_df[numeric_columns].iloc[0].round(6).tolist())
# [-.206481,.185833,-.399774,-.416111]
```

The guard maps centered constant columns to zero. For future samples, reuse the training means/ranges; recomputing them changes the coordinate system.

![Three different feature-scaling methods](Week_10_Figures/02_scaling_methods.png)

## 11. Reproduce the encoded-label lecture model carefully

The lecture mapping is **versicolor→0, setosa→1, virginica→2**. This is not the alphabetical encoding used in some earlier examples.

```python
mapping = {'Iris-versicolor':0,'Iris-setosa':1,'Iris-virginica':2}
y_class = df['class'].map(mapping).to_numpy()
assert not pd.isna(y_class).any()
X_class = n_df[numeric_columns].to_numpy()
params_class = fit_ols(X_class,y_class)
pred_class_score = predict_ols(X_class,params_class)
print(np.round(params_class[0],6)) # 1.0
print(np.round(params_class[1],6))
# [-.081194,1.533451,-1.264260,2.471362]
```

The intercept is 1 because the normalized features have training mean zero and the balanced encoded target has mean 1. These are **full-data training** results, not held-out performance estimates.

The predictions are continuous scores approximating arbitrary class codes. MSE on these scores measures error in that coding system, not classification accuracy. Rounding, thresholding or nearest-code selection requires an explicit rule and still does not fix the modeling limitation.

For a transparent reproduction-only rule:

```python
codes = np.array([0,1,2])
predicted_code = codes[np.argmin(np.abs(pred_class_score[:,None]-codes[None,:]),axis=1)]
print(predicted_code.shape) # (150,)
```

This chooses the closest valid code; tied distances choose the first code here. It is a demonstration rule, not a recommended three-class regression classifier or a probability model.

![Encoded-label scores and a demonstration-only confusion matrix](Week_10_Figures/07_encoded_label_demo.png)

## 12. Correct the notebook's parameter and inference bugs

The notebook builds beta=[intercept,w1,w2,w3,w4] but returns `(W[0:],W[1:])`. The first item is the **whole vector**, not the intercept. A correct return is `(float(W[0]),W[1:])`.

Its inference expression `X_test*params[0]+params[1]` also fails to sum across feature contributions. It may raise a broadcasting error, or in other shapes return a table rather than one prediction per sample.

Correct inference is:

```python
intercept,weights = params_class
correct = X_class@weights+intercept
assert correct.shape==(150,)
assert np.allclose(correct,(X_class*weights).sum(axis=1)+intercept)
```

Other notebook details:

- The comments omit or confuse the inverse in the normal-equation formula; use the derivation in section 7.
- The `y_pred` calculated inside regressor is not returned or evaluated.
- The text-class normalization silently overwrites labels in n_df; preserve them as in section 10.
- Deleting the class column from df changes the original DataFrame; keep a separate target/feature selection instead.
- The comment about pairwise distances is unrelated to fitting this ordinary least-squares model.
- No train/test split is performed before fitting, so results cannot establish generalization.

**Memory tip:** return one bias and one weight vector; predict with dot-product-plus-bias.

## 13. A proper continuous-target Iris example

Predict petal width from petal length, using one measured number to predict another. This is a genuine regression task.

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_width = df[['petal_length']]
y_width = df['petal_width']
X_train,X_test,y_train,y_test = train_test_split(
    X_width,y_width,test_size=.3,random_state=42
)
model = LinearRegression()
model.fit(X_train,y_train)
pred_test = model.predict(X_test)
print(X_train.shape,X_test.shape) # (105,1) (45,1)
```

scikit-learn's `coef_` stores slopes; `intercept_` is separate. With its default fit_intercept=True, do not add a ones column yourself merely to duplicate the intercept [D2].

```python
custom = fit_ols(X_train.to_numpy(),y_train.to_numpy())
assert np.allclose(predict_ols(X_test.to_numpy(),custom),pred_test)
```

The full-data, one-feature fit on this local file has slope about .4164 and intercept about −.3665, but the held-out split fits different coefficients. Do not mix full-data parameters with test-split results.

![Continuous-target Iris fit and held-out residuals](Week_10_Figures/03_iris_regression.png)

## 14. Regression metrics: MAE, MSE, RMSE and R²

For residuals e=actual−predicted:

| Metric | Formula | Units / interpretation |
|---|---|---|
| MAE | mean(abs(e)) | Target units; average absolute mistake |
| MSE | mean(e²) | Squared target units; emphasizes large errors |
| RMSE | sqrt(MSE) | Target units; also emphasizes large errors |
| R² | `1−SSE/SST`, SST=sum((y−mean(y))²) | Relative to the evaluated target's mean baseline |

For the three-point example, MAE=2/3≈.6667, MSE=.5, RMSE≈.7071, and R²=1−1.5/6=.75.

```python
def regression_metrics(y_true,y_pred):
    y_true = np.asarray(y_true,dtype=float)
    y_pred = np.asarray(y_pred,dtype=float)
    if y_true.ndim!=1 or y_pred.shape!=y_true.shape or len(y_true)==0:
        raise ValueError('Need matching, nonempty 1-D arrays')
    error = y_true-y_pred
    mse = np.mean(error**2)
    sst = np.sum((y_true-y_true.mean())**2)
    r2 = np.nan if len(y_true)<2 or sst==0 else 1-np.sum(error**2)/sst
    return {'mae':float(np.mean(np.abs(error))), 'mse':float(mse),
            'rmse':float(np.sqrt(mse)), 'r2':float(r2)}

metrics = regression_metrics([2,2,5],[1.5,3,4.5])
print({k:round(v,4) for k,v in metrics.items()})
# {'mae':.6667,'mse':.5,'rmse':.7071,'r2':.75}
```

Lower MAE/RMSE is better; higher R² is better. R² can be negative if predictions are worse in squared error than always using the **evaluated set's own mean**. It is not confined to [0,1] and is not classification accuracy [D3].

For constant targets, the usual R² formula is undefined; the custom helper returns NaN. scikit-learn has documented finite-result handling for some constant-target cases, so do not assume this helper matches every API edge case.

RMSE≥MAE for the same nonempty errors. RMSE is more affected by a few large mistakes. Compare metrics only on the same target scale and evaluation samples.

```python
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
assert np.isclose(metrics['mae'],mean_absolute_error([2,2,5],[1.5,3,4.5]))
assert np.isclose(metrics['rmse'],root_mean_squared_error([2,2,5],[1.5,3,4.5]))
assert np.isclose(metrics['r2'],r2_score([2,2,5],[1.5,3,4.5]))
```

## 15. Training, validation, test and a baseline

Training data chooses model parameters. Validation data helps compare choices. Test data is reserved for final evaluation of the selected procedure. A seed makes a random split reproducible; it does not automatically make it representative.

A baseline that predicts the **training target mean** is a simple comparison. Do not fit the baseline using the test mean.

```python
baseline_pred = np.full(len(y_test),y_train.mean())
baseline_metrics = regression_metrics(y_test.to_numpy(),baseline_pred)
model_metrics = regression_metrics(y_test.to_numpy(),pred_test)
assert model_metrics['rmse']<baseline_metrics['rmse'] # true for this specified example
```

R²'s denominator uses the evaluated y's mean, while your baseline prediction uses the training mean. Therefore that baseline's held-out R² is not necessarily exactly zero.

Preprocessing statistics must normally be fitted on training data and reused. Do not use test targets to choose features, tune thresholds or set an imputation value. Also preserve alignment: X and y must refer to the same rows in the same order.

OLS with an intercept makes the **training** residual sum approximately zero. It does not promise mean-zero residuals in each subgroup or in held-out data.

## 16. Does normalization improve ordinary least squares?

For an unregularized linear model with an intercept, an invertible per-feature affine rescaling preserves the set of possible fitted predictions. Exact-arithmetic least-squares fits therefore have the same predictions on consistently transformed data, though coefficients change units.

For the lecture scaling z=(x−mu)/range, a fitted normalized coefficient wz corresponds to raw coefficient `wx=wz/range`. The raw intercept is `bz−wx@mu`.

```python
Xraw = df[numeric_columns].to_numpy()
mu = Xraw.mean(axis=0)
span = np.ptp(Xraw,axis=0)
Xs = (Xraw-mu)/span
raw_params = fit_ols(Xraw,y_class)
scaled_params = fit_ols(Xs,y_class)
assert np.allclose(predict_ols(Xraw,raw_params),predict_ols(Xs,scaled_params))
raw_w = scaled_params[1]/span
raw_b = scaled_params[0]-raw_w@mu
assert np.allclose(predict_ols(Xraw,(raw_b,raw_w)),predict_ols(Xs,scaled_params))
```

Scaling can still help numerical conditioning and coefficient comparison. It matters differently for regularized/constrained models, gradient-based optimization, noninvertible transforms or rounding. Those are not reasons to claim automatic predictive improvement for the lecture's ordinary full-rank OLS fit.

## 17. Classification counts: specify the positive class

TP, FP, TN and FN require **discrete predicted classes**, not raw regression scores. For binary classification:

| | Predicted positive | Predicted negative |
|---|---|---|
| Actual positive | TP | FN |
| Actual negative | FP | TN |

- Precision = TP/(TP+FP): among predicted positives, how many are correct?
- Recall = TP/(TP+FN): among actual positives, how many were found?
- Accuracy = (TP+TN)/total.
- F1 = 2TP/(2TP+FP+FN).

```python
def binary_counts(y_true,y_pred,positive=1):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim!=1 or y_pred.shape!=y_true.shape:
        raise ValueError('Need matching 1-D class arrays')
    actual = y_true==positive
    predicted = y_pred==positive
    return {'tp':int(np.sum(actual&predicted)),
            'fp':int(np.sum(~actual&predicted)),
            'tn':int(np.sum(~actual&~predicted)),
            'fn':int(np.sum(actual&~predicted))}

actual = np.array([1,1,0,0,1,0])
predicted = np.array([1,0,1,0,1,0])
counts = binary_counts(actual,predicted)
print(counts) # {'tp':2,'fp':1,'tn':2,'fn':1}
# Precision=recall=F1=2/3; accuracy=4/6.
```

For three classes, this helper treats the selected class as positive and all others as negative: **one-vs-rest** counts. There is not one universal multiclass TP count without a class/aggregation convention.

scikit-learn's confusion matrix has actual classes on rows and predicted classes on columns. With labels=[0,1], it is `[[TN,FP],[FN,TP]]` [D4].

Zero denominators need a policy such as returning 0 or NaN; state the convention. A dataset with no predicted positives makes precision undefined under the mathematical fraction.

![Binary threshold changes confusion counts](Week_10_Figures/04_threshold_metrics.png)

Lowering a binary threshold generally increases both predicted positives and recall; it can increase false positives. A higher threshold may improve precision at the expense of recall, but precision need not change monotonically on every small finite sample. Tune a threshold using validation data, not the final test set.

## 18. Assignment extension: Ames house-price preprocessing

Assignment 4 take-home uses `ames_housing.csv`, a numerical sale-price target and scikit-learn LinearRegression. It is a different task from the lecture's encoded Iris classes.

Its prescribed cleaning order is:

1. Drop Order and PID identifiers.
2. Lowercase column names and replace spaces and `/` with `_`.
3. Remove houses with gr_liv_area **above** 4000; keep exactly 4000.
4. Fill lot_frontage with the median after the row filter.
5. Fill garage_yr_blt from the same house's year_built.
6. Fill other text missing values with the string `"None"` and other numerical missing values with 0, following the dataset-specific assignment policy.

Count the requested missing values after filtering but **before** filling. The string `"None"` is not Python None or an actual missing value. Do not transfer the “missing means no feature” rule to arbitrary datasets.

```python
def clean_ames(df_raw):
    clean = df_raw.drop(columns=['Order','PID']).copy()
    clean.columns = clean.columns.str.lower().str.replace(' ','_',regex=False).str.replace('/','_',regex=False)
    clean = clean.loc[clean['gr_liv_area']<=4000].copy()
    median_frontage = clean['lot_frontage'].median()
    clean['lot_frontage'] = clean['lot_frontage'].fillna(median_frontage)
    clean['garage_yr_blt'] = clean['garage_yr_blt'].fillna(clean['year_built'])
    numeric = clean.select_dtypes(include='number').columns
    text = clean.select_dtypes(exclude='number').columns
    clean[numeric] = clean[numeric].fillna(0)
    clean[text] = clean[text].fillna('None')
    return clean,median_frontage
```

This helper follows the assignment's clean-before-split instructions. In a general model-evaluation pipeline, learn statistical imputations from training data; following the assignment for graded reproduction and designing a leakage-controlled pipeline are distinct purposes.

The actual source file is also present under `DA5301W-Assignment-4/TakeHome`. These notes illustrate the workflow without inventing graded answers or requiring a download.

## 19. Assignment split and model comparisons

Build y from saleprice and X from every numerical column except saleprice. Accidentally including the target among features leaks the answer.

First hold out 15% test data. From the remaining 85%, hold out a fraction .15/.85 for validation. The intended proportions are 70/15/15, with small rounding differences from integer sample counts.

```python
def split_ames(df_clean):
    y = df_clean['saleprice']
    X = df_clean.select_dtypes(include='number').drop(columns=['saleprice'])
    X_temp,X_test,y_temp,y_test = train_test_split(X,y,test_size=.15,random_state=5301)
    X_train,X_val,y_train,y_val = train_test_split(X_temp,y_temp,test_size=.15/.85,random_state=5301)
    return X_train,X_val,X_test,y_train,y_val,y_test
```

Do not split the remaining data with .15 again: that produces about 12.75% validation overall, not 15%. Use the exact random_state and preserve original row indices for group analysis.

The assignment compares a training-mean baseline, living-area-only regression, all-numeric regression and log-price regression. Evaluate Exercise 3 on validation, and Exercise 5 on test as specified. More features can reduce training SSE but do not guarantee better held-out error.

Use the allowed scikit-learn model/metrics and required variable names in the graded notebook. It asks for stored floats rounded to four decimals; do not casually round coefficients before producing predictions unless a question requires that.

## 20. Log-price regression: transform back before scoring

Fit a model to `log(y_train)`, predict log values, then apply exp to obtain positive dollar predictions. All target prices must be positive for np.log.

```python
# Small explanatory example, independent of Ames.
X = np.array([[0.],[1.],[2.]])
prices = np.array([100.,200.,400.])
log_model = LinearRegression().fit(X,np.log(prices))
back = np.exp(log_model.predict(X))
assert np.allclose(back,prices)
```

A one-unit feature change multiplies the predicted price by exp(coefficient); its percentage change is `100*(exp(coefficient)−1)`, holding other features fixed. For a small coefficient, 100*coefficient is an approximation, not an exact formula.

The assignment scores MAE/RMSE/R² on the **back-transformed dollar predictions**, not on log-space predictions. Dollar and log-space errors have different units/objectives.

Exp of a predicted conditional mean log price is not automatically an unbiased estimate of conditional mean price. Retransformation can introduce bias; advanced corrections are outside the required assignment. Use the assignment's specified exp rule for its answers.

![A log-linear price relationship](Week_10_Figures/05_log_price.png)

## 21. Group gaps, residual bias and one-hot encoding

The assignment's **price gap** is highest minus lowest group mean price, among eligible groups. Its **quality gap** uses group means of overall_qual. These are descriptive associations, not proof that the grouping feature causes price or quality.

The notebook uses MIN_GROUP=100 and determines eligible groups from **df_clean**, even when evaluating test errors. Do not silently use the test subgroup count for that particular rule.

For a group's mean error e=actual−predicted:

- Positive mean: the model underprices that group on average.
- Negative mean: it overprices that group on average.
- Near zero mean: average signed errors cancel; absolute error may still be large.

One transparent bias measure is the range of group mean errors. It is zero when group means match and grows with their separation; it is a chosen disparity metric, not a universal fairness theorem.

```python
def bias_metric(y_true,y_pred,group):
    y_true = np.asarray(y_true,dtype=float)
    y_pred = np.asarray(y_pred,dtype=float)
    group = np.asarray(group)
    if y_true.ndim!=1 or y_pred.shape!=y_true.shape or group.shape!=y_true.shape:
        raise ValueError('Need matching 1-D arrays')
    if len(y_true)==0:
        return np.nan
    means = pd.Series(y_true-y_pred).groupby(group).mean()
    return float(means.max()-means.min())

print(bias_metric([100,100,100,100],[95,95,90,90],['a','a','b','b'])) # 5.0
print(bias_metric([100,100,100,100],[95,95,95,95],['a','a','b','b'])) # 0.0
```

For the helper, a single observed group gives range zero; the assignment's interpretation concerns two or more groups. Filter eligible groups before calling it. An empty eligible set needs an explicit policy.

Retrieve group labels for test houses in test order using `df_clean.loc[X_test.index,'neighborhood']`. Losing that alignment can produce plausible but incorrect group results.

One-hot features let a linear model fit group-specific offsets. The assignment bonus encodes **only neighborhood and sale_condition**, reuses the same train/val/test row indices, and does not split again.

All dummy columns plus an intercept introduce dependencies. A least-squares solver can still produce predictions, but coefficients may not be unique. Dropping a reference category is a common general approach; the bonus explicitly asks for get_dummies defaults, so follow its instructions for reproduction.

![Group mean errors: underprediction and overprediction](Week_10_Figures/06_group_errors.png)

Lower overall RMSE does not guarantee smaller differences between subgroup mean errors. Likewise a small group-error range does not guarantee low overall error.

## 22. Coding practice: try before opening the answers

### A. Fit and predict a small line

Fit x=[1.,2.,3.] and y=[2.,2.,5.]. Predict at x=4 and compute training MSE.

<details>
<summary>Solution</summary>

```python
X = np.array([[1.],[2.],[3.]])
y = np.array([2.,2.,5.])
params = fit_ols(X,y)
print(predict_ols([[4.]],params)) # [6.]
print(regression_metrics(y,predict_ols(X,params))['mse']) # .5 approximately
```

Prediction at 4 is beyond the training range; the numerical answer does not certify reliable extrapolation.

</details>

### B. Fix a multi-feature prediction

For X=[[1.,2.],[3.,4.]], intercept=5 and weights=[2.,−1.], return one prediction per row.

<details>
<summary>Solution</summary>

```python
X = np.array([[1.,2.],[3.,4.]])
pred = predict_ols(X,(5.,np.array([2.,-1.])))
print(pred) # [5. 7.]
assert pred.shape==(2,)
```

The first row is 5+1*2+2*(−1)=5. Multiplying elementwise without summing gives feature contributions, not final predictions.

</details>

### C. Implement confusion counts for a chosen class

For actual=[0,1,2,1] and predicted=[0,2,2,1], compute one-vs-rest counts for positive class 1.

<details>
<summary>Solution</summary>

```python
print(binary_counts([0,1,2,1],[0,2,2,1],positive=1))
# {'tp':1,'fp':0,'tn':2,'fn':1}
```

Class 2 is negative in this one-vs-rest calculation. It is not treated as an ordered numerical amount.

</details>

### D. Show that mean-zero errors can still be inaccurate

For actual=[10.,10.] and predicted=[0.,20.], calculate mean error, MAE and RMSE.

<details>
<summary>Solution</summary>

```python
actual = np.array([10.,10.]);predicted = np.array([0.,20.])
print((actual-predicted).mean()) # 0.0
metrics = regression_metrics(actual,predicted)
print(metrics['mae'],metrics['rmse']) # 10.0 10.0
```

R² is undefined under the custom helper because actual targets are constant. Bias and accuracy are different measures.

</details>

### E. Handle a singular design

Fit X=[[1.,2.],[2.,4.],[3.,6.]] to y=[3.,6.,9.]. Verify predictions and explain why coefficients are not unique.

<details>
<summary>Solution</summary>

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
y = np.array([3.,6.,9.])
params = fit_ols(X,y)
assert np.allclose(predict_ols(X,params),y)
assert np.linalg.matrix_rank(np.column_stack([np.ones(3),X]))<3
```

Any weight pair satisfying w1+2*w2=3 with intercept 0 produces these predictions. Lstsq chooses a particular minimum-norm solution.

</details>

### F. Interpret and measure group error differences

Actual prices are 100 for four houses. Predictions are [110,110,90,90], with groups [a,a,b,b]. Compute group mean errors and their range.

<details>
<summary>Solution</summary>

```python
actual = np.full(4,100.)
predicted = np.array([110.,110.,90.,90.])
groups = np.array(['a','a','b','b'])
means = pd.Series(actual-predicted).groupby(groups).mean()
print(means.to_dict()) # {'a':-10.0,'b':10.0}
print(bias_metric(actual,predicted,groups)) # 20.0
```

The model overprices a and underprices b. Overall mean error is zero despite this group difference.

</details>

## 23. MCQs and output questions

Choose one answer. Regression targets are continuous unless a question explicitly describes the encoded-label demonstration.

| # | Question | Options |
|---|---|---|
| 1 | Linear regression directly outputs? | A a class label always; B a numerical prediction; C a probability always; D an eigenvector |
| 2 | One scalar-target model with d features has how many intercepts? | A d; B one; C n; D zero always |
| 3 | In y_hat=b+m*x, m means? | A value at x=0; B predicted change per unit x; C squared error; D sample count |
| 4 | Residual defined as actual−predicted is positive when? | A overprediction; B underprediction; C exact fit; D classification correct |
| 5 | Minimizing SSE versus MSE for fixed n gives? | A different slopes always; B same optimal parameters; C only the same intercept; D no solution |
| 6 | For n samples,d features, design matrix with bias has shape? | A (n,d+1); B (d,n+1); C (n+1,d); D (d+1,d+1) |
| 7 | Parameter beta has shape? | A (n,); B (d+1,); C (n,d); D (d,d) |
| 8 | Correct prediction with separate bias and weights? | A X*weights+b without reduction; B X@weights+b; C weights@X+b always; D X+b/weights |
| 9 | Normal equations are? | A D@D.T@beta=y; B D.T@D@beta=D.T@y; C beta=D.T@D@y; D beta=D+y |
| 10 | Explicit inverse closed form requires? | A independent design columns; B all labels alphabetical; C only two samples; D negative variance |
| 11 | Preferred general NumPy least-squares method here? | A inverse every time; B np.linalg.lstsq; C elementwise division; D np.sort |
| 12 | A feature exactly twice another causes? | A unique coefficients necessarily; B dependent columns; C extra rank; D zero predictions always |
| 13 | Lecture scaling formula? | A (x−min)/range; B (x−mean)/range; C x/std; D (x−mean)/std |
| 14 | Lecture scaling guarantees for nonconstant feature? | A always [−.5,.5]; B mean zero and range width 1; C std 1; D all positive |
| 15 | Lecture class mapping setosa→? | A 0; B 1; C 2; D −1 |
| 16 | Regressing arbitrary class codes is problematic because? | A matrices cannot hold integers; B it imposes artificial distances/order; C three classes cannot be stored; D intercepts disappear |
| 17 | Full-data centered-feature Iris encoded model intercept? | A 0; B 1; C 2; D 150 |
| 18 | Why is notebook W[0:] wrong as an intercept? | A it returns nothing; B it returns the whole coefficient vector; C it transposes W; D it deletes slopes |
| 19 | One-feature sklearn input should have shape? | A (n,); B (n,1); C (1,n) always; D scalar |
| 20 | MAE units are? | A squared target units; B target units; C no units always; D feature units |
| 21 | MSE units are? | A target units; B squared target units; C percentages always; D feature units |
| 22 | RMSE versus MAE on same errors? | A RMSE≥MAE; B RMSE always smaller; C always identical; D incomparable |
| 23 | R² can be? | A only [0,1]; B negative; C only positive integers; D always accuracy |
| 24 | Held-out training-mean baseline R² is? | A always exactly zero; B not necessarily zero; C always one; D undefined always |
| 25 | Precision is? | A TP/(TP+FN); B TP/(TP+FP); C TN/(TN+FN); D FP/total |
| 26 | Recall is? | A TP/(TP+FN); B TP/(TP+FP); C TN/total; D FN/(FN+TP) |
| 27 | sklearn binary confusion matrix labels=[0,1] is? | A [[TP,FP],[FN,TN]]; B [[TN,FP],[FN,TP]]; C [[TN,FN],[FP,TP]]; D always diagonal |
| 28 | Three-class TP/FP counts require? | A a selected class or aggregation convention; B rounding raw features; C sorted prices; D no labels |
| 29 | A train/validation/test split uses validation mainly to? | A fit final targets into X; B compare choices; C provide guaranteed unbiased coefficients; D replace training |
| 30 | For overall 70/15/15 after first 15% test, second holdout fraction? | A .15; B .15/.85; C .70; D .85/.15 |
| 31 | Log-price predictions are scored in assignment after? | A squaring them; B np.exp back to dollars; C rounding to classes; D taking another log |
| 32 | Positive group mean actual−predicted price error means? | A overpricing; B underpricing; C no disparity; D perfect accuracy |
| 33 | Group means [−10,+10] have range? | A 0; B 10; C 20; D −20 |
| 34 | Does affine feature scaling automatically improve unregularized OLS predictions? | A always; B no, consistent invertible scaling preserves the model span; C only if d=4; D only for labels |
| 35 | Including saleprice among price-predicting features is? | A normal intercept handling; B target leakage; C required by OLS; D validation |

<details>
<summary>Answers and explanations</summary>

1. **B** — real-valued prediction, not automatically a class/probability.
2. **B** — one additive bias for the scalar output.
3. **B** — slope is change per feature unit.
4. **B** — actual exceeds predicted.
5. **B** — division by fixed n does not change the minimizer.
6. **A** — add one ones column.
7. **B** — bias plus d slopes.
8. **B** — dot product combines feature contributions.
9. **B** — correct normal-equation shapes.
10. **A** — full column rank makes the Gram matrix invertible.
11. **B** — stable least-squares solving without explicitly forming an inverse.
12. **B** — coefficients may be nonunique.
13. **B** — mean-centered range scaling.
14. **B** — endpoint symmetry is not guaranteed.
15. **B** — setosa is 1 in this notebook's mapping.
16. **B** — categories have no inherent numeric spacing.
17. **B** — centered features and target mean 1.
18. **B** — use W[0] for the scalar bias.
19. **B** — one column, n rows.
20. **B** — absolute residual keeps target units.
21. **B** — squaring changes the units.
22. **A** — RMS of absolute errors is at least their mean.
23. **B** — worse than evaluated-mean squared-error baseline can give negative R².
24. **B** — training mean can differ from held-out mean.
25. **B** — correct among predicted positives.
26. **A** — found among actual positives.
27. **B** — actual rows, predicted columns.
28. **A** — one-vs-rest or macro/micro conventions must be specified.
29. **B** — evaluate choices without using the final test set for tuning.
30. **B** — .85*(.15/.85)=.15 overall.
31. **B** — the requested metrics use dollar predictions.
32. **B** — the model predicted too little on average.
33. **C** — maximum minus minimum is 10−(−10).
34. **B** — coefficients/conditioning change, but the fitted linear-function set does not.
35. **B** — the answer is being supplied as an input.

</details>

## 24. Common mistakes and last revision

- Keep regression predictions distinct from discrete labels and probabilities.
- Preserve the notebook's exact Iris mapping when reproducing it.
- Use a scalar intercept, a d-element weight vector and an (n,d) input.
- The first design column is ones; scikit-learn already fits an intercept by default.
- `X*weights` is only a table of contributions; sum or use @ to predict.
- Least squares fits all samples together, not just a two-point slope.
- The Gram inverse requires rank; use lstsq instead of assuming it exists.
- Mean-centered range scaling is not z-score or min–max scaling.
- Do not normalize a text class column and silently overwrite labels.
- Scaled coefficients are in scaled units; fit/apply the same transform consistently.
- Training fit metrics do not establish held-out performance.
- R² is not accuracy and may be negative; constant-target edge cases require care.
- Signed mean error can cancel even when MAE/RMSE are large.
- TP/FP/precision/recall require a positive class and a decision rule.
- A train-mean baseline differs from R²'s evaluated-mean reference.
- Log predictions must be exponentiated before dollar metrics in the assignment.
- Keep the same row indices for predictions, subgroup labels and one-hot comparisons.
- Assignment MIN_GROUP eligibility uses df_clean counts; do not substitute another rule.
- Store four-decimal answers as requested without prematurely rounding computation inputs.

**Memory sheet:** model=b+weighted sum; fit minimizes squared residuals; residual=actual−predicted; bias positive means underprediction; precision asks “predicted positives,” recall asks “actual positives”; matrix solver shapes determine inference.

Suggested revision: derive the three-point line and metrics by hand, write fit/predict helpers from memory, correct the two notebook bugs, then solve the six coding tasks and MCQs. Finish by explaining why scaling can change coefficients without improving the exact OLS predictions.

## 25. Sources and scope

Course materials used:

- `Lectures/Week 10/LinearRegression.ipynb`
- `Lectures/Week 10/iris.data` and `iris.names`
- `Assignment/DA5301W-Assignment-4/TakeHome/DA5301W_Assignment_4_TakeHome.pdf`
- `Assignment/DA5301W-Assignment-4/TakeHome/regression_takehome.ipynb`

The guide's full-data encoded Iris coefficients were checked using the supplied local file. The continuous-target Iris split, hand-worked line, scaling examples and classification-threshold plots are explanatory additions. Ames is labeled as an assignment extension rather than a claim about everything taught in Week 10.

Official reference addresses for numerical/API checks:

```text
[D1] numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
[D2] scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
[D3] scikit-learn.org/stable/modules/model_evaluation.html
[D4] scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
```

Prefix with `https://` when opening them. The notebook's inverse-based fitting code is explained but replaced with direct least squares for the working examples. A range of subgroup mean errors is one explicitly defined bias metric satisfying the assignment's qualitative checks; it is not presented as its only possible valid definition.
