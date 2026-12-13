# Week 11: SVMs, fairness and MLOps

Beginner-friendly MTech exam notes with worked examples, complete small programs, MCQs, coding practice and offline visuals.

## 1. The three parts of this week

Week 11 contains `SVM_week_11.ipynb`, `FairML.ipynb`, `loan_fairness.csv`, and the 32-slide `Why_MLOps_Case_Study_final.pptx`. The related Assignment 4 in-class applies a linear SVM and fairness checks to Census Income.

These notes explain the reasoning behind the equations and pictures. You can study from them without opening the slides. SVM is the main coding topic; fairness and MLOps add interpretation, preprocessing, metrics and scenario questions.

| Part | Main questions | Exam focus |
|---|---|---|
| SVM | Where is the boundary? Why prefer a wide margin? What does a kernel change? | Scores, distances, hinge loss, updates, shapes, multiclass inference |
| Fairness | Do errors/selection rates differ by group? Are historical decisions valid labels? | Group metrics, proxies, reweighing, cautious interpretation |
| MLOps | How does a trained model work for real users over time? | Input contracts, packaging, serving, monitoring and diagnosis |

Start with sections 2–9, then kernels and multiclass models, then fairness and MLOps. The code blocks run in order from a fresh notebook. Local examples assume the working directory is `Lectures/Week 11`; Iris is read from the supplied Week 10 folder.

The fairness notebook only sets up the data and scenario. Its training/metric workflow below is an explanatory extension, clearly distinguished from completed lecture output. MLOps code demonstrates preprocessing with synthetic arrays; it does not deploy services or download CIFAR.

## 2. Regression recap: a score is not a class

Week 10's regressor predicts a continuous value `f(x)=x@w+b`. A classifier needs a rule turning scores into labels.

The SVM notebook first shows regression on Iris class IDs 0,1,2, with rounding/clipping and boundaries at scores .5 and 1.5. This is a demonstration, not an ideal categorical model: numeric class IDs impose artificial ordering and spacing.

This week's alphabetic mapping is **setosa=0, versicolor=1, virginica=2**. It differs from Week 10's mapping. Check the actual map instead of reusing the previous y array.

`np.rint` uses ties-to-even: .5 rounds to 0, 1.5 to 2. The score cutoffs describe the regions away from exact ties; define a tie rule if a question asks about boundary points.

For binary SVM, labels are usually **−1 and +1**. Score f(x)>0 favors +1; f(x)<0 favors −1. The notebook uses `np.where(score>=0,1,-1)`, so exact zero is assigned +1. `np.sign(0)` instead returns 0: those are different conventions.

## 3. A linear decision boundary

For two features, the boundary is `w0*x0+w1*x1+b=0`. It is a line in 2-D and a hyperplane in higher dimensions. w points perpendicular to it; b shifts its position.

```python
import numpy as np

X = np.array([[1.,1.],[3.,4.],[0.,0.]])
w = np.array([3.,4.]);b = -5.
scores = X@w+b
predicted = np.where(scores>=0,1,-1)
print(scores)    # [2. 20. -5.]
print(predicted) # [1 1 -1]
```

The dot product adds feature contributions. `X*w+b` would produce a table without summing, repeating Week 10's inference mistake.

Shapes: X=(N,d), w=(d,), b=scalar, scores=(N,), y=(N,). Accidentally using y=(N,1) with scores=(N,) can broadcast into an N×N table instead of one margin per sample.

If w1≠0, plotting can solve `x1=−(w0*x0+b)/w1`. If w1=0, the boundary may be vertical; use contours or draw the vertical line rather than dividing by zero. If w=0, there is no meaningful normal direction or geometric distance formula.

## 4. Score, signed distance and margin are different

For nonzero w, the signed perpendicular distance is `d(x)=(x@w+b)/||w||`. Its sign indicates the side, and its magnitude is geometric distance.

```python
norm = np.linalg.norm(w)
distance = scores/norm
print(distance) # [.4 4. -1.], because ||[3,4]||=5
```

Multiplying both w and b by the same positive number changes scores but leaves the boundary, predictions and signed distances unchanged. It does not leave hinge loss unchanged, because hinge loss uses the score scale.

The canonical margin boundaries are f(x)=−1 and f(x)=+1. Each is distance 1/||w|| from f=0, so total margin width is **2/||w||**. For w=[3,4], width=.4; .2 is the half-width.

![Boundary, signed distance and canonical margin](Week_11_Figures/01_margin_geometry.png)

**Memory tip:** score chooses a side; dividing by ||w|| gives distance; the two margin lines are ±1 in score units.

## 5. Hinge loss: correct is not always good enough

Define the **label-adjusted score**, often called functional margin, as `m_i=y_i*f(x_i)`. A negative-class point with a negative score can have positive m_i because the two signs match.

Hinge loss is `max(0,1−m_i)`:

| y | f(x) | y*f(x) | Prediction meaning | Hinge loss |
|---:|---:|---:|---|---:|
| +1 | 2 | 2 | Correct, beyond margin | 0 |
| +1 | .4 | .4 | Correct, inside margin | .6 |
| +1 | −.3 | −.3 | Wrong side | 1.3 |
| −1 | −2 | 2 | Correct, beyond margin | 0 |
| −1 | .5 | −.5 | Wrong side | 1.5 |

```python
y = np.array([1,1,1,-1,-1])
f = np.array([2.,.4,-.3,-2.,.5])
losses = np.maximum(0,1-y*f)
print(losses) # [0. .6 1.3 0. 1.5]
print(losses.mean()) # .68
```

At m=1, hinge loss is zero; at m=0, loss is 1. An exact zero-score prediction depends on the chosen tie convention, so do not call every point with m=0 strictly on the wrong side. It lies on the boundary.

Hinge loss is not simply the fraction of classification mistakes. Correct points inside the margin can contribute loss. A larger loss reflects a bigger margin violation.

![Hinge loss as a function of label-adjusted score](Week_11_Figures/02_hinge_loss.png)

## 6. Perceptron versus SVM

The notebook's perceptron updates a point when `y*f(x)<=0`:

`w ← w+y*x`, `b ← b+y`.

For x=[2,1], y=+1, starting w=[0,0],b=0, the updated w is [2,1] and b=1. The point's new score is 2*2+1*1+1=6. A negative-class point uses the opposite direction to push its score downward.

A perceptron searches for a separating boundary but does not directly choose the widest margin. On finite linearly separable data, the usual perceptron has a convergence guarantee; nonseparable data can keep producing updates. A finite epoch cap is practical, not a proof of success.

**Notebook clarification:** its reporting method calls mean hinge loss “perceptron loss,” but its updates trigger only at m<=0. That is not the same as minimizing hinge loss with threshold 1. Standard perceptron loss is often written max(0,−m), while SVM hinge loss is max(0,1−m). Keep the update rule and reported diagnostic distinct.

A point with m=.4 is correctly classified: the notebook perceptron does not update it, but the SVM hinge objective still penalizes it.

## 7. The SVM objective balances violations and width

The hand-coded linear SVM uses:

`J(w,b) = lambda/2 * ||w||² + mean(max(0,1−y*(X@w+b)))`.

The first term penalizes large weights. Under the canonical score margin, smaller ||w|| corresponds to wider margin. The second term penalizes incorrect/inside-margin points. Bias b is not regularized in this stated objective.

Large lambda makes weight shrinkage more important. Small lambda gives margin violations relatively more importance. Choosing the widest imaginable margin alone, such as w≈0, would not be useful if it classifies everything poorly; both terms matter.

Soft-margin SVM permits violations rather than requiring perfect separation. A wrong point can remain inside or beyond the opposing margin if fitting it would cost too much relative to regularization.

The notebook's `y*f<=1.05` red rings are **margin-violation/near-margin candidates**, not an exact extraction of an optimized SVC's support vectors. A library's `support_vectors_` comes from its fitted optimization. Points on the margin can also have zero hinge loss.

## 8. Work through one batch update

Let V contain samples with `y_i*f_i<1`. A chosen subgradient gives:

```text
w_new = (1−eta*lambda)*w + eta/N * sum(y_i*x_i for i in V)
b_new = b + eta/N * sum(y_i for i in V)
```

The **N in the denominator is the full training size**, not the number of violators, because the objective averages loss over all N samples. Even with no violators, the regularizer still shrinks w; b stays unchanged.

```python
X = np.array([[-2.,0.],[-1.,0.],[1.,0.],[2.,0.]])
y = np.array([-1,-1,1,1])
w = np.zeros(2);b = 0.;eta=.5;lam=.01
violators = y*(X@w+b)<1 # all four points initially
w_new = (1-eta*lam)*w + eta*(X[violators].T@y[violators])/len(y)
b_new = b + eta*y[violators].sum()/len(y)
print(w_new,b_new) # [.75 0.] 0.0
```

Initially, every score is zero and each hinge loss is 1. After the update, the two outer points have functional margin 1.5 and the two inner points .75. The next update uses only the inner two as hinge violators.

At m=1, hinge loss is nondifferentiable. The code chooses no hinge contribution there using `<1`, a valid subgradient convention. Do not confuse this with the broader `<=1` rule often used to describe margin candidates.

## 9. A complete small LinearSVM

```python
class LinearSVM:
    def __init__(self,lr=.5,lam=.01,epochs=1000):
        self.lr,self.lam,self.epochs = lr,lam,epochs

    def fit(self,X,y):
        X = np.asarray(X,dtype=float)
        y = np.asarray(y)
        if X.ndim!=2 or len(X)==0 or y.shape!=(len(X),):
            raise ValueError('Need X=(N,d), y=(N,)')
        if not np.isfinite(X).all() or not np.isin(y,[-1,1]).all():
            raise ValueError('Need finite features and labels -1/+1')
        self.w = np.zeros(X.shape[1]);self.b = 0.
        self.loss_history = []
        for _ in range(self.epochs):
            margins = y*(X@self.w+self.b)
            V = margins<1
            self.w = (1-self.lr*self.lam)*self.w + self.lr*(X[V].T@y[V])/len(y)
            self.b += self.lr*y[V].sum()/len(y)
            self.loss_history.append(self.loss(X,y))
        return self

    def decision_function(self,X):
        return np.asarray(X,dtype=float)@self.w+self.b

    def predict(self,X):
        return np.where(self.decision_function(X)>=0,1,-1)

    def loss(self,X,y):
        margin = np.asarray(y)*self.decision_function(X)
        return .5*self.lam*(self.w@self.w)+np.maximum(0,1-margin).mean()

model = LinearSVM(epochs=1).fit(X,y)
assert np.allclose(model.w,[.75,0.])
assert np.allclose(model.predict(X),y)
print(round(model.loss(X,y),7)) # .1278125: regularized objective after one update
```

The notebook records loss **before** each update. This teaching version records it **after** each update, so its first history value differs. Compare the same parameter state if checking exact loss numbers.

A fixed learning rate and finite iterations do not guarantee an exact optimizer or monotonically decreasing loss. Parameter tuning, stopping rules and numerical checks matter. The implementation is a learning example, not a replacement for a tested library solver.

## 10. Iris setup, scaling and split

```python
from pathlib import Path
import pandas as pd

columns = ['sepal_length','sepal_width','petal_length','petal_width','class']
df = pd.read_csv(Path('../Week 10/iris.data'),names=columns)
features = columns[:-1]
class_names = sorted(df['class'].unique())
class_to_id = {name:i for i,name in enumerate(class_names)}
df['label'] = df['class'].map(class_to_id)
shuffled = df.sample(frac=1,random_state=42).reset_index(drop=True)
n = len(shuffled)
train = shuffled.iloc[:int(.70*n)].copy()
val = shuffled.iloc[int(.70*n):int(.85*n)].copy()
test = shuffled.iloc[int(.85*n):].copy()
print(len(train),len(val),len(test)) # 105 22 23, due to integer cuts

# Fit scaling on training data, then reuse it.
mu = train[features].mean()
span = train[features].max()-train[features].min()
span = span.where(span!=0,1)
X_train = ((train[features]-mu)/span).to_numpy()
X_val = ((val[features]-mu)/span).to_numpy()
X_test = ((test[features]-mu)/span).to_numpy()
y_train = train['label'].to_numpy()
y_test = test['label'].to_numpy()
```

This preserves the lecture's shuffled row splits but improves its preprocessing order: the notebook normalizes the full dataset **before** splitting. Its raw numerical results may therefore differ from this train-only-scaled workflow.

For robust model evaluation, train preprocessing on training data. Use validation for choices and reserve the test set for final reporting. The notebook plots test loss during training; monitoring it for demonstration is different from using it to choose epochs/hyperparameters.

The split is not stratified. A stratified split can help preserve class proportions, but changing the split changes the exact experiment. State which procedure you use.

## 11. Binary Iris SVM and scikit-learn comparison

Setosa is +1, all other species are −1. The notebook's two features are normalized petal length and petal width.

```python
petal_indices = [features.index('petal_length'),features.index('petal_width')]
X2_train = X_train[:,petal_indices]
X2_test = X_test[:,petal_indices]
y_bin = np.where(y_train==class_to_id['Iris-setosa'],1,-1)
y_bin_test = np.where(y_test==class_to_id['Iris-setosa'],1,-1)
svm2 = LinearSVM().fit(X2_train,y_bin)
assert svm2.predict(X2_test).shape==(23,)
```

![Iris SVM boundary, margin and loss history](Week_11_Figures/03_iris_svm.png)

```python
from sklearn.svm import SVC

sk_linear = SVC(kernel='linear',C=1).fit(X2_train,y_bin)
print(sk_linear.coef_.shape) # (1,2), for this binary linear kernel
print(sk_linear.intercept_.shape) # (1,)
```

C in SVC weights loss relative to regularization: larger C penalizes violations more strongly; smaller C emphasizes regularization. It runs in the opposite qualitative direction to larger lambda in the hand objective.

For matching unweighted objective conventions, `C=1/(N*lambda)` converts the hand objective to `0.5||w||²+C*sum(hinge)`. N=105,lambda=.01 gives C≈.9524, near but not identical to 1. Different optimizers, stopping and settings can still yield different coefficients. Do not claim every hand-coded result must match SVC exactly [D1].

SVC decision scores are not probabilities. Probability estimates require a separate probability/calibration configuration, and confident outputs can still be wrong on shifted data.

## 12. One-vs-rest for three classes

Train one binary model for each class k, with +1 for class k and −1 for all others. Each model produces a score. Select the largest score, not the first positive sign.

```python
def fit_ovr(X,y,n_classes=3,**settings):
    return [LinearSVM(**settings).fit(X,np.where(y==k,1,-1))
            for k in range(n_classes)]

def predict_ovr(models,X):
    scores = np.column_stack([model.decision_function(X) for model in models])
    return np.argmax(scores,axis=1),scores

ovr = fit_ovr(X_train,y_train,epochs=500)
pred_ovr,scores_ovr = predict_ovr(ovr,X_test)
print(scores_ovr.shape,pred_ovr.shape) # (23,3) (23,)
```

Even if all three scores are negative, argmax still selects the largest. If several are positive, it still chooses the maximum. Exact ties choose the first index under NumPy argmax.

The notebook's manual multiclass approach is OvR. Multiclass SVC internally trains **one-vs-one** classifiers; three classes need three pairs, and K classes need K(K−1)/2 pairs. Its output decision_function can be arranged in an OvR-like shape without changing the underlying training strategy [D1].

Do not confuse binary labels −1/+1 with multiclass IDs 0/1/2. Each OvR model gets its own transformed binary labels.

## 13. Reading 4-D visualizations

The notebook cannot draw all four features directly. Its binary SVM plot uses signed distance to the boundary horizontally and a high-variance direction perpendicular to w vertically. The boundary appears at horizontal coordinate 0; margins are ±1/||w||.

Its OvR plot uses the top two SVD directions around the training mean. Background predictions are evaluated on the actual 2-D **slice** reconstructed inside the original 4-D feature space.

Projected sample markers may not lie on that slice: their hidden dimensions are discarded. A point's projected location can therefore appear over a background region that disagrees with its true 4-D prediction. The picture is a view, not a full proof of 4-D separation or classification accuracy.

Always preserve the same training mean/directions for projected test points. Choosing a separate test projection produces a different coordinate system.

## 14. Nonlinear separation and the kernel idea

The notebook builds a positive inner blob and a negative surrounding ring. No single straight line separates an entire inner region from its surrounding ring. A curved boundary can.

An RBF kernel measures similarity: `K(x,z)=exp(−gamma*||x−z||²)`. Identical points give 1. More distant points have smaller similarity. Larger gamma makes similarity decrease more quickly, giving more local influence.

```python
def rbf_kernel(A,B,gamma):
    A = np.asarray(A,dtype=float);B = np.asarray(B,dtype=float)
    if A.ndim!=2 or B.ndim!=2 or A.shape[1]!=B.shape[1] or gamma<0:
        raise ValueError('Need two feature-compatible matrices and gamma>=0')
    dist2 = (A*A).sum(axis=1)[:,None] + (B*B).sum(axis=1)[None,:] - 2*A@B.T
    return np.exp(-gamma*np.maximum(dist2,0))

A = np.array([[0.,0.],[1.,0.]])
K = rbf_kernel(A,A,1.)
print(np.round(K,3)) # [[1. .368], [.368 1.]]
```

The shape is `(number of A points, number of B points)`. Clipping tiny negative squared distances to zero handles rounding. K on the same dataset is symmetric with diagonal 1 for an ordinary RBF kernel.

The kernel trick uses feature-space inner products without constructing the potentially very large feature representation explicitly. An RBF SVM can have a nonlinear boundary in the original coordinates while remaining a linear separator in its implicit feature space.

![Linear versus RBF separation of the ring dataset](Week_11_Figures/04_ring_kernels.png)

## 15. Kernel scores and the hand-coded RBF model

The lecture represents a feature-space weight vector as a combination of training features. Its scores are `K_new_train@alpha+b`, where alpha has one coefficient per training point.

Its regularizer is `lambda/2 * alpha.T@K_train@alpha`, and its hinge term uses those kernel scores. The update is:

```text
alpha ← (1−eta*lambda)*alpha + eta/N * (y*violator_mask)
b ← b + eta/N * sum(y[violators])
```

The notebook's alpha contains **signed expansion coefficients**, with labels folded into the update. Do not interpret it directly as the nonnegative constrained dual multipliers of a textbook C-SVC derivation. The hand-coded procedure and library optimization are different implementations.

Shapes to remember: training K=(N,N), alpha=(N,), new/train K=(M,N), new scores=(M,). Prediction still requires stored training points in this representation.

### A small version of the lecture kernel model

```python
class KernelSVM:
    def __init__(self,gamma=1.,lr=1.,lam=.001,epochs=500):
        self.gamma,self.lr,self.lam,self.epochs=gamma,lr,lam,epochs
    def fit(self,X,y):
        X=np.asarray(X,dtype=float);y=np.asarray(y)
        if X.ndim!=2 or len(X)==0 or y.shape!=(len(X),) or not np.isin(y,[-1,1]).all():
            raise ValueError('Need X=(N,d) and binary -1/+1 labels')
        self.X_fit=X.copy();self.K_fit=rbf_kernel(X,X,self.gamma)
        self.alpha=np.zeros(len(X));self.b=0.;self.loss_history=[]
        for _ in range(self.epochs):
            margins=y*(self.K_fit@self.alpha+self.b);V=margins<1
            self.alpha=(1-self.lr*self.lam)*self.alpha+self.lr*y*V/len(y)
            self.b+=self.lr*y[V].sum()/len(y)
            self.loss_history.append(self.loss(X,y))
        return self
    def decision_function(self,X):
        return rbf_kernel(X,self.X_fit,self.gamma)@self.alpha+self.b
    def predict(self,X):
        return np.where(self.decision_function(X)>=0,1,-1)
    def loss(self,X,y):
        margins=np.asarray(y)*self.decision_function(X)
        return .5*self.lam*(self.alpha@self.K_fit@self.alpha)+np.maximum(0,1-margins).mean()

small_X=np.array([[-1.,0.],[1.,0.]])
small_y=np.array([-1,1])
kernel_model=KernelSVM(epochs=10).fit(small_X,small_y)
assert kernel_model.predict(small_X).shape==(2,)
```

This keeps the notebook's signed-coefficient update and records loss after each update, as in the teaching LinearSVM. It is not a claim that it exactly matches libsvm or has converged in ten epochs.

An N×N kernel uses O(N²) storage. Even if predictions use only selected support vectors in a fitted SVC, building a full educational kernel matrix is not free. The lecture's gamma='scale' uses `1/(d*X.var())`; zero variance needs handling. Feature scaling changes distances, so it affects RBF kernels strongly.

Very large gamma can yield highly local boundaries; very small gamma can make similarities nearly uniform. C and gamma should be chosen using validation, not by inspecting final test accuracy repeatedly.

## 16. Classification metrics and loss comparisons

For a multiclass confusion matrix C, rows are actual and columns predicted. For class k: TP=C[k,k], FP=sum(column k)−TP, FN=sum(row k)−TP, TN=total−TP−FP−FN.

```python
def class_counts(cm,k):
    cm = np.asarray(cm)
    tp = int(cm[k,k]);fp = int(cm[:,k].sum()-tp)
    fn = int(cm[k,:].sum()-tp);tn = int(cm.sum()-tp-fp-fn)
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn}

cm = np.array([[8,2,0],[1,7,2],[0,1,9]])
print(class_counts(cm,1)) # {'tp':7,'fp':3,'fn':3,'tn':17}
```

Precision=TP/(TP+FP) asks what fraction of predicted positives are correct; recall=TP/(TP+FN) asks what fraction of actual positives are found. F1=2TP/(2TP+FP+FN), while accuracy is correct predictions divided by all predictions. Macro averaging gives each class equal weight; weighted averages account for support. A majority-class baseline can have high accuracy but recall 0 for the minority class.

Mean hinge loss differs from the hand model's regularized J. The notebook's sklearn report uses `hinge_loss`, excluding the weight penalty, while its custom LinearSVM reports J. Those numbers are not directly the same objective even if the predictions agree.

Avoid calculating macro averages from already rounded per-class metrics if exact comparison matters; average full-precision values, then round for display. Use an explicit zero-division convention where needed.

## 17. Fairness: start with the right target

The loan scenario has historical decisions `past_approved` and outcome `repaid`. Predicting human approval copies past decisions; predicting repayment aims at a different target. A high-accuracy model of historical decisions can reproduce their biases.

```python
loans = pd.read_csv('loan_fairness.csv')
print(loans.shape) # (10000,12)
print(loans['group'].value_counts().to_dict()) # {'A':6930,'B':3070}
rates = loans.groupby('group')[['past_approved','repaid']].mean()
print(rates.round(3))
# A: past_approved .605, repaid .665
# B: past_approved .225, repaid .556
```

The notebook describes groups as roughly 70%/30%; actual counts are 69.3%/30.7%. Historical approval rates differ more than observed repayment rates in this supplied dataset. That is an empirical observation, not proof of the cause or a complete fairness judgment.

![Loan dataset: historical approval and observed repayment rates](Week_11_Figures/05_loan_rates.png)

In real lending data, outcomes can be selectively observed: denied applicants may never have received a loan whose repayment could be recorded. The supplied CSV contains repaid for all rows; that convenience does not solve the general selective-label problem.

Do not use applicant_id as a meaningful predictor. Dropping group alone does not eliminate proxies such as neighborhood or correlated financial/history features. Excluding past_approved in the explanatory model below avoids feeding the historical decision back as a shortcut.

## 18. Compare group rates and errors

Demographic parity compares positive-selection rates `P(pred=1|group)`. Equal opportunity compares true-positive rates `P(pred=1|actual=1,group)`. Equalized odds compares both TPR and FPR across groups [D2].

These criteria answer different questions. Equal selection does not imply equal error rates, and differing selection rates do not by themselves establish unfair treatment. Target quality, context, measurement and the harms of different errors matter.

```python
def group_metrics(y_true,y_pred,groups):
    y_true=np.asarray(y_true);y_pred=np.asarray(y_pred);groups=np.asarray(groups)
    if y_true.ndim!=1 or y_pred.shape!=y_true.shape or groups.shape!=y_true.shape:
        raise ValueError('Need matching 1-D arrays')
    result={}
    for group in np.unique(groups):
        mask=groups==group;t=y_true[mask];p=y_pred[mask]
        pos=t==1;neg=t==0
        result[str(group)]={'n':int(mask.sum()),'selection':float((p==1).mean()),
            'tpr':float((p[pos]==1).mean()) if pos.any() else np.nan,
            'fpr':float((p[neg]==1).mean()) if neg.any() else np.nan,
            'accuracy':float((t==p).mean())}
    return result

y=np.array([1,1,0,0,1,1,0,0])
p=np.array([1,1,1,0,1,0,0,0])
groups=np.array(['A']*4+['B']*4)
metrics=group_metrics(y,p,groups)
print(metrics['A']['selection'],metrics['B']['selection']) # .75 .25
print(metrics['A']['tpr'],metrics['B']['tpr']) # 1.0 .5
```

Missing actual positives or negatives makes the corresponding rate undefined; represent that deliberately. Small group counts make estimates uncertain. Do not choose a favorable fairness metric after seeing results and call the model universally fair.

## 19. An explanatory loan-model workflow

The fairness notebook imports logistic regression and a scaling pipeline, but stops before fitting/evaluation. The following completes a **teaching example**, not a reproduction of saved lecture model output.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

loan_features=['age','income','employment_years','credit_history_years',
               'debt_to_income','loan_amount','late_payments']
Xl=loans[loan_features];yl=loans['repaid']
Xlt,Xle,ylt,yle=train_test_split(Xl,yl,test_size=.3,random_state=42,stratify=yl)
loan_model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
loan_model.fit(Xlt,ylt)
loan_pred=loan_model.predict(Xle)
loan_groups=loans.loc[Xle.index,'group'].to_numpy()
loan_metrics=group_metrics(yle.to_numpy(),loan_pred,loan_groups)
assert len(loan_pred)==3000
```

StandardScaler is fitted only inside the training pipeline. Group labels are retrieved in the same row order as Xle. The group feature is retained for evaluation even when not fed into the model.

A common threshold change can alter selection/error gaps. Group-specific thresholds and other mitigations require context-specific justification; these notes do not present them as an automatic fairness fix.

![Explanatory loan model: held-out group metrics](Week_11_Figures/06_loan_model_groups.png)

## 20. Census assignment: feature selection and reweighing

Assignment 4 in-class uses Census Income, with >50K labeled 1. It prescribes cleaning spaces, replacing ?, numerical conversion, dropping missing/duplicate rows, dropping income/fnlwgt/education from predictors, one-hot encoding, stratified 70/15/15 splits and train-fitted scaling of numerical columns only.

The model is `SVC(kernel='linear',C=1)`. Accuracy, precision, recall and F1 refer to >50K. An always-0 baseline can look accurate because most incomes are <=50K, but it finds no >50K cases.

Its fairness measure compares **predicted selection rates**, not Week 10's group mean price errors. One valid gap is max(selection rates)−min(selection rates).

The assignment drops protected features and proxies above the specified training-analysis threshold, including each feature's one-hot columns. Use the exact `<feature>_` prefix rather than accidentally dropping similarly named unrelated features. Feature removal is an intervention to evaluate, not a guarantee that all proxy information disappears.

Reweighing assigns training samples weight `P(group)*P(label)/P(group,label)`. Rare combinations relative to independence receive more weight. Calculate these probabilities from the training set and pass sample_weight to fitting.

```python
def reweigh(groups,y):
    groups=np.asarray(groups);y=np.asarray(y)
    if groups.ndim!=1 or y.shape!=groups.shape or len(y)==0:
        raise ValueError('Need matching nonempty 1-D arrays')
    weights=np.empty(len(y),dtype=float)
    for group in np.unique(groups):
        for label in np.unique(y):
            joint=(groups==group)&(y==label)
            if joint.any():
                weights[joint]=(groups==group).mean()*(y==label).mean()/joint.mean()
    return weights

groups=np.array(['A']*4+['B']*4);y=np.array([1,1,1,0,1,0,0,0])
weights=reweigh(groups,y)
print(np.round(weights,3)) # [.667 .667 .667 2. 2. .667 .667 .667]
```

This changes training influence, not the observed labels. It cannot remove every fairness issue, and very small joint cells can lead to large weights. The assignment compares main, fair-feature and fair-feature-plus-reweighing models on the same test rows, using exact provided constants and four-decimal stored answers.

## 21. MLOps: why notebook accuracy is not the finish line

The 32-slide PawPrint case study follows a cat/dog classifier from notebook to users, packaging, client/server deployment, monitoring and incident diagnosis.

The training images are 32×32 RGB, flattened into **32*32*3=3072** features. The case uses 10,000 cat/dog training images and 2,000 test images from the same source. Those consistent shapes silently enforce an input contract.

Real users submit different sizes, formats, channels and compositions. A model can learn its benchmark yet fail through shape errors, incompatible preprocessing, slow service or shifted inputs. Model quality and service reliability are related but different dimensions.

An input contract should specify shape, channel order, dtype/range, preprocessing, feature ordering and output/class interpretation. Validation can catch malformed inputs, but cannot guarantee that a valid-shaped photo resembles training examples.

![The PawPrint model-to-service workflow](Week_11_Figures/07_mlops_flow.png)

## 22. Resizing, padding and training–serving skew

A 24×24 RGB image can be padded with four pixels on each edge to become 32×32×3. It invents 1024−576=448 pixel locations, **43.75%** of the output image, usually filled with black under constant zero padding.

```python
thumbnail=np.ones((24,24,3),dtype=np.uint8)*128
padded=np.pad(thumbnail,((4,4),(4,4),(0,0)))
print(padded.shape) # (32,32,3)
print(448/1024*100) # 43.75
```

A 3840×2160 RGB photo has 24,883,200 scalar channel values, 8100 times 3072. Resizing makes the shape valid while losing fine detail or distorting aspect ratio. “99.99% fewer values” is a storage-count reduction, not a measurement that exactly that fraction of semantic information disappeared.

For a small exact block-average example:

```python
image=np.arange(12*12,dtype=float).reshape(12,12)
small=image.reshape(3,4,3,4).mean(axis=(1,3))
print(small.shape) # (3,3), each output is the mean of a 4×4 block
print(small[0,0]) # 19.5
```

Directly squeezing a 16:9 image into a square changes object proportions. Aspect-preserving resize plus crop/pad avoids squeezing but introduces its own tradeoffs. The training pipeline should include the same transformations used at serving.

**Training–serving skew** means the serving representation/distribution differs from what the model learned. A shape-valid, confidently wrong answer can be harder to notice than an exception.

![Padding and downsampling examples](Week_11_Figures/08_preprocessing.png)

## 23. Packaging and serving: responsibilities

Package the trained preprocessing/model pipeline with code, pinned dependency versions, an input interface and tests of representative cases. A container packages the runtime; it does not retrain or automatically improve the model.

The slide's Dockerfile uses a Python base image, installs requirements, copies the model/preprocessing/prediction files and sets an entry point. These are case-study examples, not recommendations to install its old pinned versions today.

Pinning supports reproducibility, but a container does not guarantee bit-identical results across all hardware, randomness and external state. Model files created with scikit-learn are not supported across arbitrary library versions. Only load trusted pickle/joblib artifacts [D3].

In the client/server design, a client uploads bytes and shows the answer; an inference server validates, decodes, transforms and predicts. An HTTP endpoint lets several clients share one model, update it independently and scale server replicas separately.

The output contract needs a documented class order. Using `['cat','dog'][argmax]` assumes the trained model's class order matches that list; verify model.classes_ rather than assuming it for every persisted model.

A probability output is a model estimate, not a certificate of correctness or an out-of-distribution detector. A cat/dog-only model can still pick one label for a non-cat/dog image unless the system adds appropriate handling.

## 24. Monitoring, observability and incident diagnosis

Monitor both service and model behavior:

| Signal | Question it helps answer | Caveat |
|---|---|---|
| p50/p95 latency | How fast are typical/slow requests? | An average can hide slow tails |
| Error rate by reason | Are decode/channel/timeouts failing? | Wrong answers may not raise errors |
| Input sizes/formats | Did the traffic mix change? | Drift is a warning, not direct accuracy measurement |
| Label mix/confidence | Did predictions change? | Confident outputs can be wrong |
| Reviewed accuracy | Are labeled production predictions correct? | Selective user corrections may be biased |

Prometheus collects numerical metrics as time series, commonly scraping /metrics; Grafana queries/visualizes them in dashboards. Counters count events; histograms summarize distributions such as latency. A p95 estimate from histogram buckets depends on bucket design and observation volume [D4].

Monitoring tracks known health questions. Observability combines metrics, logs and traces to investigate what happened and why. Container stdout can be retained/aggregated; the slide's concern is that isolated print statements without durable collection are not enough, not that logs can never support charts or alerts.

For PawPrint: rising 4K traffic plus latency suggests decoding/resizing work; channel errors suggest RGBA/format issues; changing label mix with no exceptions may suggest training–serving skew. These are hypotheses to test, not causes proven by one correlated curve.

![Illustrative production signals over time](Week_11_Figures/09_monitoring.png)

The case study names tools by the questions they answer:

| Tool | Role in the illustrated lifecycle |
|---|---|
| Git / DVC | Track code and data/artifact versions |
| MLflow | Track training runs, parameters, metrics and model artifacts |
| Docker | Package the runtime and application |
| Docker Compose / CI/CD | Coordinate services and automate tested delivery |
| Prometheus / Grafana | Collect time-series metrics and display them |
| Airflow | Orchestrate a repeatable workflow, including retraining steps |

These tools do not replace the classifier or its evaluation. Version data/code/model together, track training runs, package, deploy, monitor and retrain when justified. Rollback is useful when a new version violates agreed reliability/quality thresholds. Automated retraining is not a substitute for checking data quality and evaluation.

## 25. Answers to the slide's discussion questions

**Client or server resizing?** Client resizing can reduce upload bandwidth and server work, but varied clients can apply inconsistent transforms. Server preprocessing centralizes the contract but pays upload/decode costs. A practical design can use client size reduction plus authoritative server validation/canonical transformation, with matching training preprocessing.

**No true production labels: how detect falling accuracy?** You cannot directly measure accuracy without reliable labels. Monitor input drift, label/confidence changes, service failures and feedback as warning signals; collect representative labeled audits or delayed ground truth to estimate actual accuracy. User complaints alone are not an unbiased test set.

**New model version: which panel first, and when rollback?** Compare service error/latency, input-conditioned behavior and reliable labeled quality against the old version and agreed thresholds. Canary comparisons help separate a model change from a traffic change. Roll back for a confirmed serious regression; do not declare success from a healthy latency panel while prediction quality deteriorates.

These answers are reasoned extensions to the case study, not a claim that one policy fits every product.

## 26. Coding practice

### A. Scores, distances and predictions

For w=[3.,4.],b=−5 and X=[[1.,1.],[0.,0.]], calculate score, signed distance and label using score>=0 for +1.

<details><summary>Solution</summary>

```python
X=np.array([[1.,1.],[0.,0.]]);w=np.array([3.,4.]);b=-5.
f=X@w+b
print(f,f/np.linalg.norm(w),np.where(f>=0,1,-1)) # [2. -5.] [.4 -1.] [1 -1]
```

</details>

### B. Correct predictions can still have hinge loss

For y=[1,−1] and scores=[.5,−.2], calculate per-point hinge and mean hinge.

<details><summary>Solution</summary>

```python
y=np.array([1,-1]);f=np.array([.5,-.2])
hinge=np.maximum(0,1-y*f)
print(hinge,hinge.mean()) # [.5 .8] .65
```

Both signs are correct, but both functional margins are below 1.

</details>

### C. One SVM batch update

Redo the four-point update from section 8 and verify w=[.75,0],b=0 after one epoch.

<details><summary>Solution</summary>

```python
X=np.array([[-2.,0.],[-1.,0.],[1.,0.],[2.,0.]])
y=np.array([-1,-1,1,1])
m=LinearSVM(lr=.5,lam=.01,epochs=1).fit(X,y)
assert np.allclose(m.w,[.75,0]) and np.isclose(m.b,0)
```

The denominator is 4, even on later updates with fewer violators.

</details>

### D. OvR prediction when all scores are negative

Choose classes for scores [[−2,−.3,−1],[.2,.1,.5]].

<details><summary>Solution</summary>

```python
scores=np.array([[-2.,-.3,-1.],[.2,.1,.5]])
print(np.argmax(scores,axis=1)) # [1 2]
```

Argmax always chooses the largest available score, independent of its sign.

</details>

### E. RBF kernel matrix

Compute an RBF kernel for points [[0.,0.],[1.,0.]] at gamma=1 and check symmetry/diagonal.

<details><summary>Solution</summary>

```python
X=np.array([[0.,0.],[1.,0.]])
K=rbf_kernel(X,X,1.)
assert np.allclose(K,K.T) and np.allclose(np.diag(K),1)
assert np.isclose(K[0,1],np.exp(-1))
```

</details>

### F. Selection gap versus equal opportunity

Use the eight-row example from section 18; compute the selection-rate gap and TPR gap.

<details><summary>Solution</summary>

```python
y=np.array([1,1,0,0,1,1,0,0]);p=np.array([1,1,1,0,1,0,0,0])
g=np.array(['A']*4+['B']*4)
r=group_metrics(y,p,g)
print(abs(r['A']['selection']-r['B']['selection'])) # .5
print(abs(r['A']['tpr']-r['B']['tpr'])) # .5
```

The numerical gaps happen to match here; they condition on different populations and need not match generally.

</details>

### G. Reweighing a rare combination

In groups A,A,A,A,B,B,B,B with labels 1,1,1,0,1,0,0,0, explain the B,+1 weight.

<details><summary>Solution</summary>

P(B)=.5,P(+1)=.5,P(B,+1)=1/8, so weight=.25/.125=2. An A,+1 sample gets .25/(3/8)=2/3.

```python
g=np.array(['A']*4+['B']*4);y=np.array([1,1,1,0,1,0,0,0])
assert np.isclose(reweigh(g,y)[4],2)
```

</details>

### H. Check an image input contract

How many features are in 32×32 RGB, grayscale and RGBA images? Why is a valid shape not sufficient?

<details><summary>Solution</summary>

```python
print(32*32*3,32*32,32*32*4) # 3072 1024 4096
```

Only the first matches the case-study RGB input count. Shape validity still says nothing about object composition, colors or training-distribution match.

</details>

## 27. MCQs and output questions

| # | Question | Options |
|---|---|---|
| 1 | Binary SVM training labels in the hand code? | A 0/1; B −1/+1; C 0/1/2; D any strings directly |
| 2 | For X=(N,d),w=(d,), score shape? | A (N,d); B (N,); C (d,); D scalar always |
| 3 | Signed distance is? | A f*||w||; B f/||w||; C |f| only; D f² |
| 4 | Total canonical margin width? | A 1/||w||; B 2/||w||; C ||w||²; D 2||w|| |
| 5 | y=−1,f=−2 gives hinge? | A 3; B 1; C 0; D −1 |
| 6 | y=+1,f=.4 gives hinge? | A 0; B .4; C .6; D 1.4 |
| 7 | y=+1,f=−.3 gives hinge? | A .3; B .7; C 1.3; D 0 |
| 8 | Correct sign guarantees zero hinge? | A yes; B no; C only if N=1; D only if features are scaled |
| 9 | Notebook perceptron updates at? | A y*f<1; B y*f<=0; C all points always; D only support_vectors_ |
| 10 | Larger lambda in the hand objective means? | A less weight regularization; B stronger weight regularization; C no bias changes ever; D zero hinge always |
| 11 | Batch hinge update denominator? | A number of violators; B full N; C feature count; D class count |
| 12 | No hinge violators with positive lambda: weights? | A may still shrink; B must stay unchanged; C always double; D become all ones |
| 13 | At exact m=1, `<1` mask chooses? | A no hinge gradient contribution; B full update; C negative loss; D undefined prediction |
| 14 | Larger SVC C qualitatively means? | A more emphasis on violations; B stronger relative regularization; C gamma increases; D fewer classes |
| 15 | Matching C for J=lambda/2||w||²+mean hinge? | A N*lambda; B 1/(N*lambda); C lambda; D N/lambda |
| 16 | OvR with K classes trains? | A one model; B K binary models; C K² regression models; D K−1 models |
| 17 | SVC multiclass training normally uses? | A OvR internally always; B OvO; C one regressor; D no pairwise models |
| 18 | Scores [−2,−.3,−1] choose class? | A none; B 0; C 1; D 2 |
| 19 | Eigen/SVD slice plots of 4-D models are? | A full proof of 4-D accuracy; B limited views; C equivalent to all original dimensions; D always exact boundaries for projected samples |
| 20 | RBF identical-point similarity? | A 0; B 1; C −1; D gamma |
| 21 | Larger gamma makes RBF influence? | A more local; B more uniform; C negative; D linear always |
| 22 | Kernel matrix for M new,N training points? | A (N,N) always; B (M,N); C (N,M) always; D (M,) |
| 23 | Full training kernel storage? | A O(N); B O(N²); C O(log N); D O(d) |
| 24 | sklearn hinge_loss equals regularized J automatically? | A yes; B no; C only for 3 classes; D includes all penalties always |
| 25 | TP for multiclass class k is? | A row sum; B C[k,k]; C column sum; D total |
| 26 | Demographic parity compares? | A positive selection rates; B only TPR; C only input means; D signed distances |
| 27 | Equal opportunity compares? | A FPR only; B TPR; C all predicted scores; D group sizes |
| 28 | Equalized odds compares? | A TPR and FPR; B accuracy only; C selection only; D historical approvals only |
| 29 | Removing protected group from features guarantees fairness? | A yes; B no, proxies remain; C only if SVM; D only if scaled |
| 30 | Reweighing uses probabilities from? | A final test predictions; B training group/label data; C arbitrary class codes; D image dimensions |
| 31 | Correct repaid target differs from past_approved because? | A they have identical meaning; B one is outcome, one historical decision; C approval is always numerical noise; D repayment cannot be modeled |
| 32 | 32×32 RGB feature count? | A 1024; B 3072; C 4096; D 32 |
| 33 | 24×24 padded to 32×32 invented pixel fraction? | A 25%; B 43.75%; C 75%; D 100% |
| 34 | A container guarantees model fairness/accuracy? | A yes; B no; C only with pinned versions; D only with Docker Compose |
| 35 | Training–serving skew means? | A same data representation everywhere; B serving data/preprocessing differs from training; C training loss zero; D no server replicas |
| 36 | Prometheus versus Grafana roles? | A both train SVMs; B metric time-series collection versus visualization; C image resize versus classification; D label encoding versus SVD |
| 37 | p95 latency means roughly? | A average time; B a 95th-percentile latency estimate; C 95% accuracy; D maximum always |
| 38 | No reliable production labels: can directly measure accuracy? | A yes from confidence; B no; C yes from latency; D yes from label mix alone |
| 39 | Healthy service error rate proves predictions correct? | A yes; B no, wrong outputs may be silent; C only for binary models; D only on weekends |
| 40 | At score=0, np.where(score>=0,1,−1) returns? | A −1; B 0; C +1; D NaN |

<details><summary>Answer key with short explanations</summary>

1. **B** — labels multiply scores in hinge loss.
2. **B** — one score per sample.
3. **B** — normalize the boundary's normal vector.
4. **B** — two half-widths of 1/||w||.
5. **C** — y*f=2, beyond the margin.
6. **C** — max(0,1−.4).
7. **C** — max(0,1+.3).
8. **B** — inside-margin correct points still have loss.
9. **B** — this differs from the SVM margin-1 update.
10. **B** — larger penalty on ||w||².
11. **B** — the objective averages over all training points.
12. **A** — regularization remains active.
13. **A** — a valid subgradient convention at the kink.
14. **A** — violations receive greater relative weight.
15. **B** — rescale the objective by 1/lambda.
16. **B** — one class versus the remainder each time.
17. **B** — output shape does not change underlying OvO training.
18. **C** — −.3 is the largest score.
19. **B** — omitted dimensions and slice/projected-point differences matter.
20. **B** — exp(−gamma*0)=1.
21. **A** — similarity decays faster with distance.
22. **B** — similarities to all stored training points.
23. **B** — N by N entries.
24. **B** — sklearn's metric omits the model penalty.
25. **B** — actual k and predicted k coincide.
26. **A** — selection proportion conditional on group.
27. **B** — positive outcomes correctly selected.
28. **A** — both conditional error-rate dimensions.
29. **B** — correlated variables can reveal group.
30. **B** — training information determines weights.
31. **B** — reproducing decisions is different from predicting repayment.
32. **B** — 32*32*3.
33. **B** — (1024−576)/1024.
34. **B** — packaging changes execution environment, not correctness guarantees.
35. **B** — valid shape can still hide a distribution mismatch.
36. **B** — recorder/store and dashboard roles in the case study.
37. **B** — about 95% of observed requests lie below that percentile, subject to estimation.
38. **B** — proxy signals warn, labels establish correctness.
39. **B** — exceptions and classification mistakes are distinct.
40. **C** — explicit zero-score tie rule.

</details>

## 28. Common mistakes and source notes

Remember: scores are not probabilities; distances divide by ||w||; hinge penalizes margin violations, not just mistakes; lambda and C have opposite qualitative roles; OvR uses argmax; kernels require shape/scaling care; fairness needs clearly chosen targets/metrics; packaging does not prevent data shift; monitoring without trustworthy labels cannot directly measure accuracy.

Important corrections to the supplied materials:

- FairML's setup text is accidentally in a code cell and is not runnable Python prose.
- SVM normalization occurs before splitting in the notebook; train-only scaling is used here.
- Perceptron reporting uses hinge loss despite a different update rule.
- Hand training objective and sklearn hinge metric exclude/include different penalties.
- Margin-ring candidates are not guaranteed to equal exact library support vectors.
- Some 4-D projected markers are compared with predictions on a slice; that is not a complete visual classification test.
- MLOps case-study versions are historical examples, not current installation recommendations.
- Logs can be centrally retained; isolated notebook/container printouts lack that collection by themselves.
- Case-study confidence and shape validity do not prove production accuracy.

Primary sources: `SVM_week_11.ipynb`, `FairML.ipynb`, `loan_fairness.csv`, `Why_MLOps_Case_Study_final.pptx`, and Assignment 4's in-class PDF/notebook. The temporary PowerPoint lock file is not lecture content. The fairness completion, hand-worked datasets, uncertainty caveats and discussion answers are explanatory extensions.

Official reference addresses for checks:

```text
[D1] scikit-learn.org/stable/modules/svm.html
[D2] fairlearn.org/v0.15/user_guide/assessment/common_fairness_metrics.html
[D3] scikit-learn.org/stable/model_persistence.html
[D4] prometheus.io/docs/practices/histograms/
```

Prefix with `https://` when opening them. All diagrams work offline in the HTML. The code is for study and reproducible examples, not an automatically deployed loan-decision system or production service.
