# Week 9: Visualizing data, PCA and SVD

Beginner-friendly MTech final-exam notes with worked examples, coding practice, MCQs, memory tips and figures reproduced from the lecture's data.

## 1. What this week is about

The lecture notebook is `Visualization-PCA-SVD_PostLecture.ipynb`. It starts with matrix transformations, uses projections to explain principal component analysis (PCA), applies PCA to the Wine dataset, and then introduces singular value decomposition (SVD) and low-rank image approximation.

Three questions tie the week together:

1. How does a matrix move vectors and reshape a circle?
2. How can we describe a sample using fewer features while preserving useful variation?
3. How can we approximate a large matrix using a few important pieces?

PCA answers the second question by finding high-variance directions in centered data. SVD answers the third by decomposing any real matrix into orthogonal directions and nonnegative scale factors. They are closely connected, but they are not interchangeable names for the same step.

| Priority | Topics | What to practice |
|---|---|---|
| Highest | Centering, covariance, projection, PCA steps and shapes | Compute a tiny PCA example by hand and in NumPy |
| Highest | SVD factors, V versus Vt, full/reduced shapes | Reconstruct square and rectangular matrices correctly |
| High | Explained variance, standardization, loadings | Explain the Wine results without being misled by units |
| High | Low-rank reconstruction and storage counts | Calculate image approximation shapes and compression ratios |
| Supporting | Geometry, numerical caveats and plotting helpers | Read plots and avoid common coding/MCQ traps |

Read sections 2–8 slowly before attempting full Wine PCA. Run examples in order; later examples and practice solutions reuse earlier functions. The HTML contains the same notes, offline plots and interactive projection/image-rank controls.

## 2. A matrix is also a transformation

Week 8 treated a matrix as a table of numbers. A 2×2 matrix can also map every 2-D vector to a new vector by multiplication.

```python
import numpy as np

v = np.array([1.,0.])
w = np.array([1.,1.])/np.sqrt(2)
B = np.array([[2.,0.],[0.,2.]])
A = np.array([[2.,1.],[1.,2.]])
print(B@v) # [2. 0.]: same direction, twice as long
print(A@v) # [2. 1.]: direction changes
print(A@w) # approximately [2.121 2.121] = 3*w
```

The unit circle contains vectors of length 1 in every direction. Applying B makes a circle of radius 2. Applying A makes an ellipse: some directions stretch more than others.

![Unit circle, uniform scaling and deformation](Week_9_Figures/01_transformations.png)

The plot uses equal x/y scale so a circle actually looks circular. With unequal plotting scales, you could mistake a circle for an ellipse even without a matrix transformation.

**Memory tip:** the columns of a transformation matrix tell you where the coordinate basis vectors land: A@[1,0] is column 0, and A@[0,1] is column 1.

## 3. Eigenvectors reveal simple directions

An eigenvector v is a nonzero vector satisfying `A@v = lambda*v`. Its direction stays on the same line; lambda gives its scaling, including a possible sign reversal.

For the symmetric lecture matrix A=[[2,1],[1,2]], [1,1] has eigenvalue 3 and [1,−1] has eigenvalue 1. Those perpendicular directions are the ellipse's axes for this positive-definite example.

```python
values,V = np.linalg.eigh(A)
print(values) # [1. 3.], ascending
assert np.allclose(A@V,V*values)
assert np.allclose(V.T@V,np.eye(2))
assert np.allclose(A,V@np.diag(values)@V.T)
```

`V[:,i]` is the eigenvector corresponding to values[i]. `eigh` is designed for real symmetric/Hermitian matrices; do not pass a general nonsymmetric matrix and assume the same guarantees.

In this case `A=V@Lambda@V.T`: change to the perpendicular eigenvector coordinates, scale along them, then change back. Eigenvector signs may flip between valid answers. Multiplying an eigenvector by −1 does not make the direction wrong.

A general nonsymmetric matrix need not have a full orthonormal eigenvector basis. Some can be diagonalized, but not with the simple orthogonal `V.T` inverse used here. This is why the later SVD section matters.

## 4. Dimensionality reduction: one number instead of two

Suppose each sample has two measurements. To plot/store/model it with one number, we need a rule mapping each 2-D point to a single score.

Keeping only feature 0 is one option; keeping only feature 1 is another. But correlated features may vary mainly along a tilted direction. A tilted coordinate can retain more variation than either original coordinate alone.

We first center the data so its mean is at the origin. Then a line direction u can summarize each point by its signed position along that line.

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
mean = X.mean(axis=0) # [2.,4.]
Xc = X-mean
print(Xc) # [[-1. -2.], [0. 0.], [1. 2.]]
```

One principal direction describes this perfectly because the points lie on one line. The original two measurements were not two independent directions of variation.

Dimensionality reduction can lose information. PCA seeks a particular kind of retention—variance and least-squares reconstruction quality—not every possible notion of usefulness.

## 5. Projection: scores versus projected points

A unit direction u has length 1. For a centered sample x, the dot product `x@u` is its signed scalar score along u. Multiplying that score by u gives the projected point back in the original feature coordinates.

```python
x = np.array([2.,1.])
u = np.array([1.,1.])/np.sqrt(2)
score = x@u
projected = score*u
print(round(score,3)) # 2.121: one coordinate along the line
print(projected)     # [1.5 1.5]: a 2-D point on the line
```

The projected point is the closest point on the line in Euclidean distance. The leftover vector `x-projected=[.5,−.5]` is perpendicular to u: its dot product with u is zero.

For several samples:

```python
Xc = np.array([[-1.,-2.],[0.,0.],[1.,2.]])
u = np.array([1.,2.])/np.sqrt(5)
scores = Xc@u             # (3,): one number per sample
projected = np.outer(scores,u) # (3,2): points in original coordinates
assert np.allclose(projected,Xc)
```

**Do not confuse:** scores are the reduced representation; projected points are its reconstruction in the original coordinate system. The notebook's `show_projection` draws centered original points and their reconstructed projections, not just the one-dimensional scores.

Normalize u before projecting. A zero direction cannot be normalized. Without unit length, `(x@u)*u` is not the correct orthogonal projection; divide by u@u or normalize first.

## 6. Centering and covariance: where PCA begins

For X with n samples and d features:

```text
X:       (n,d)
mean:    (d,)
Xc:      (n,d), formed as X-mean
C:       (d,d), formed as Xc.T@Xc/(n-1)
```

Center **each column**, not each row. Each feature's mean is subtracted from all samples of that feature. The covariance matrix compares features; it is not an n×n comparison between samples.

For the tiny line dataset:

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
Xc = X-X.mean(axis=0)
C = Xc.T@Xc/(len(X)-1)
print(C) # [[1. 2.], [2. 4.]]
assert np.allclose(C,np.cov(X,rowvar=False))
```

The diagonal holds sample variances of the two features. Off-diagonal values describe how features vary together. C is real symmetric and positive semidefinite, so its eigenvalues are nonnegative mathematically.

The lecture uses **sample covariance**, dividing by n−1. NumPy `std` defaults to population normalization, n; use `ddof=1` if you need sample std. `np.cov(X,rowvar=False)` treats columns as variables; the default rowvar=True would treat rows as variables.

At least two samples are needed for this covariance formula. Nonfinite data and missing values must be handled before this basic PCA implementation.

**Memory tip:** rows are samples, columns are features; covariance is feature-by-feature.

## 7. PCA: choose directions with maximum variance

Principal component analysis finds perpendicular directions ordered by the variance of their projected scores:

1. PC1 maximizes the variance of `Xc@u` among unit directions u.
2. PC2 maximizes the remaining variance while perpendicular to PC1.
3. Continue for further directions.

The directions are eigenvectors of C. Their eigenvalues are the sample variances of the corresponding scores. Sort eigenvalues **largest first**; reorder the matching eigenvector columns at the same time.

The tiny covariance [[1,2],[2,4]] has eigenvalues 5 and 0. Its first direction is [1,2]/sqrt(5), up to sign. All variation lies on that line, so one score per sample suffices for exact reconstruction.

### A beginner-friendly implementation

```python
def pca(X):
    X = np.asarray(X,dtype=float)
    if X.ndim!=2 or X.shape[0]<2:
        raise ValueError('Need a 2-D matrix with at least two samples')
    if X.shape[1]==0 or not np.isfinite(X).all():
        raise ValueError('Need features and finite numerical values')
    Xc = X-X.mean(axis=0)
    C = Xc.T@Xc/(len(X)-1)
    variances,W = np.linalg.eigh(C) # ascending eigenvalues
    order = np.argsort(variances)[::-1]
    variances = variances[order]
    W = W[:,order]
    Z = Xc@W
    return Z,W,variances

X = np.array([[1.,2.],[2.,4.],[3.,6.]])
Z,W,variances = pca(X)
print(np.round(variances,6)) # [5. 0.]
assert np.allclose(np.cov(Z,rowvar=False),np.diag(variances))
```

W stores principal directions as columns. Z stores **scores**, one row per sample. The first PC is `W[:,0]`; the first score column is `Z[:,0]`. Those are different arrays with different meanings and usually different lengths.

The lecture uses `variances[::-1]` and `W[:,::-1]` because `eigh` already sorts ascending. The explicit argsort above expresses the pairing more generally.

## 8. Retaining PCs and reconstructing data

For k retained directions, use `Wk=W[:,:k]` and `Zk=Xc@Wk`.

| Quantity | Shape | Meaning |
|---|---|---|
| Xc | `(n,d)` | Centered original samples |
| Wk | `(d,k)` | k feature-space directions |
| Zk | `(n,k)` | Reduced scores |
| Zk@Wk.T | `(n,d)` | Approximate centered data |
| Zk@Wk.T + mean | `(n,d)` | Approximate original data |

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
mean = X.mean(axis=0)
Z,W,variances = pca(X)
k = 1
Zk = Z[:,:k]
X_hat = Zk@W[:,:k].T+mean
assert np.allclose(X_hat,X) # exact here because centered data is rank 1
```

With all feature-space PCs retained, reconstruction is exact up to numerical precision. Keeping fewer generally loses some variation. PCA's leading-k projection minimizes squared reconstruction error among k-dimensional linear subspaces for centered data.

The sum of discarded eigenvalues equals discarded **sample variance**. For this covariance convention, total squared reconstruction error equals `(n−1)*sum(discarded eigenvalues)`, not just their sum.

PCA without dimensionality reduction is a change of coordinates. It becomes reduction when you retain only some of the score columns.

![Centering, PCA scores and reconstruction on a small example](Week_9_Figures/02_toy_pca.png)

## 9. Explained variance and choosing k

The explained-variance ratio for PC i is `lambda_i/sum(lambda)`. Cumulative ratios tell you how much variance the first k PCs retain.

```python
variances = np.array([6.,3.,1.])
ratio = variances/variances.sum()
cumulative = np.cumsum(ratio)
print(ratio)      # [.6 .3 .1]
print(cumulative) # [.6 .9 1.]
k = np.flatnonzero(cumulative >= .9-1e-12)[0]+1
print(k) # 2 components retain at least 90%
```

A scree plot shows eigenvalues or ratios against component number. An elbow can suggest a cutoff, but it is not a universal decision rule. Choose k based on retention requirements, downstream evaluation or a stated task constraint. The small tolerance in the example avoids counting a displayed 0.9 as slightly below the threshold because of floating-point addition; validate that a requested target is in (0,1] and achievable before indexing.

For completely constant data, total variance is zero and ratios are undefined. Tiny negative covariance eigenvalues from rounding should be treated using an appropriate tolerance; they do not imply genuine negative variance.

Variance retention is **not** classification accuracy. A low-variance direction can still contain useful signal for a prediction task. PCA does not guarantee that the visually strongest PCs preserve everything important.

## 10. The lecture's two-feature Wine example

The Wine dataset has 178 samples, 13 chemical features and three classes. This is the built-in `load_wine` dataset, not the red/white wine-quality CSVs from Week 5.

```python
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
df = wine.data
X = df[['total_phenols','od280/od315_of_diluted_wines']].to_numpy()
print(X.shape) # (178,2)
Z,W,variances = pca(X)
print(np.round(variances,3)) # [.764 .132]
print(np.round(variances/variances.sum(),3)) # [.853 .147]
```

PC1 retains approximately 85.3% of these two features' variance. The notebook shows a direction roughly [0.641,0.767], but its negative is an equally valid eigenvector. Compare projections or eigenpair equations rather than demanding one sign.

![Wine projected onto x, y and PC1](Week_9_Figures/03_wine_projections.png)

Projection onto x keeps only centered feature 0. Projection onto y keeps only centered feature 1. Projection onto PC1 uses a weighted combination of both and retains the most projected variance among unit directions.

PC1's axis is chosen from the data, not from class labels or a preselected plot angle. The HTML's angle control lets you see how projection variance and reconstruction error change as the line rotates.

## 11. Why raw full-Wine PCA is dominated by units

The lecture's full feature matrix has shape (178,13). Some features have numerical scales of hundreds, while many others are near 1–10.

```python
Xraw = df.to_numpy()
Zraw,Wraw,var_raw = pca(Xraw)
print(round(var_raw[0]/var_raw.sum(),3)) # .998
print(df['proline'].std()) # about 314.9: much larger than many feature stds
```

About 99.8% retained variance in PC1 sounds impressive, but much of this is the large numerical variance of proline. PCA maximizes variance in the units supplied to it; changing grams to milligrams can change its chosen directions.

Centering subtracts means but does not remove scale differences. To give different-unit features comparable influence, standardize each column first, when that choice fits the task.

This is not a rule that all PCA must be standardized. If all features share meaningful comparable units and their variance magnitudes are important, covariance PCA on raw centered data can be appropriate. State why you scale or do not scale.

## 12. Standardize, then apply PCA

The notebook uses pandas mean/std, whose std default is sample normalization:

```python
Xs = (df-df.mean())/df.std() # pandas sample std, ddof=1
Z,W,variances = pca(Xs.to_numpy())
ratios = variances/variances.sum()
print(np.round(ratios[:3],3)) # [.362 .192 .111]
print(round(ratios[:2].sum(),3)) # .554: first two retain about 55.4%
```

The corresponding NumPy version is:

```python
mu = Xraw.mean(axis=0)
sd = Xraw.std(axis=0,ddof=1)
Xscaled = (Xraw-mu)/sd
assert np.allclose(Xscaled,Xs.to_numpy())
```

With sample-standardized features, the covariance diagonal is 1 and its trace is d=13, up to rounding. Using NumPy's default ddof=0 rescales all columns by the same extra factor for this complete dataset; it changes score/eigenvalue magnitudes but not the PCA directions or variance ratios here. Missing-data conventions can complicate that comparison.

![Raw versus standardized Wine explained variance](Week_9_Figures/04_wine_variance.png)

Constant features need a zero-std policy. For predictive modeling, fit means, stds and PCA directions on training data, then reuse them on validation/test data. Do not recompute a different PCA coordinate system on the test set.

Supporting API note: scikit-learn `PCA` centers input but does not automatically standardize each original feature; scaling must be handled separately [D2].

## 13. PCA scores, loadings and class-colored plots

Each PC score is a weighted sum of centered or standardized features. The lecture calls the weights in a column of W **loadings**:

```text
sample's PC1 score = feature0 * W[0,0] + ... + feature12 * W[12,0]
```

In the standardized example, “feature” in that formula means a standardized, centered value—not the original unscaled measurement.

```python
pc1_scores = Xscaled@W[:,0]
assert np.allclose(pc1_scores,Z[:,0])
print(W[:,0].shape) # (13,): weights of original features
print(Z[:,0].shape) # (178,): score for each sample
```

![Standardized Wine scores colored by cultivar](Week_9_Figures/05_wine_scores.png)

PCA does not use cultivar labels to choose W; labels are used only to color this plot. Separation is an observed pattern in the example, not a supervised-learning guarantee.

![PC1 and PC2 feature weights](Week_9_Figures/06_wine_loadings.png)

A larger absolute weight means a stronger contribution to that PC for equally scaled feature values. Same-sign features contribute in the same score direction, while opposite signs contribute oppositely. A sign pattern on one PC is not a proof of perfect overall correlation or causation.

The overall sign of a PC is arbitrary. Flipping a W column flips the corresponding Z column and its loading bars, but leaves reconstruction and variance unchanged. If eigenvalues tie, even the choice of basis within that eigenspace is not unique.

“Loadings” can mean eigenvector weights or variance-scaled quantities in different texts. For this lecture, it means the columns of W. Always check the convention before comparing numerical tables.

## 14. What PCA does and does not guarantee

The covariance of the full PC score matrix is diagonal, with the ordered eigenvalues on its diagonal. Off-diagonal zeros mean PCs are **uncorrelated**, not necessarily statistically independent.

```python
cov_scores = np.cov(Z,rowvar=False)
assert np.allclose(cov_scores,np.diag(variances),atol=1e-10)
```

Ordinary PCA does not force every PC to have variance 1. Optional **whitening** divides scores by appropriate scale factors to make their covariance identity for nonzero-variance retained directions; that is a different operation.

PCA is linear, sensitive to feature scales and potentially to outliers. It preserves maximum variance under orthogonal projection, not all nonlinear structure, all label information or individual feature meanings. A PC mixes several features, so interpretation can be harder than reading a single original column.

The coordinate change can include a reflection, depending on eigenvector signs; calling it a “rotation” is common geometric shorthand. Orthogonal changes preserve Euclidean distances when all directions are kept.

## 15. Why SVD is needed: the shear example

The lecture shear matrix is S=[[1,2],[0,1]]:

```python
S = np.array([[1.,2.],[0.,1.]])
print(S@np.array([1.,0.])) # [1. 0.]
print(S@np.array([0.,1.])) # [2. 1.]
```

Only the first basis direction stays on its own line. S has repeated eigenvalue 1 but no two independent eigenvectors. It cannot be described using a full perpendicular eigenvector basis with one shared set of directions before/after.

SVD instead uses **input directions v_i** and potentially different **output directions u_i**:

`M@v_i = sigma_i*u_i`.

Sigma is a nonnegative stretch. Unlike an eigenpair, the direction on the right need not equal the direction on the left. This distinction lets SVD work for rectangular and nonsymmetric matrices too.

![SVD transformation steps for the shear](Week_9_Figures/07_svd_steps.png)

## 16. SVD factors and shapes

For a real matrix M of shape (m,n), full SVD writes `M = U @ Sigma @ V.T`:

| Factor | Full shape | Meaning |
|---|---|---|
| U | `(m,m)` | Left singular vectors as columns, output-space directions |
| Sigma | `(m,n)` | Rectangular diagonal matrix of singular values |
| V | `(n,n)` | Right singular vectors as columns, input-space directions |
| Vt=V.T | `(n,n)` | Right singular vectors stored as rows |
| s | `(q,)`, q=min(m,n) | NumPy's 1-D array of singular values |

NumPy returns **U, s, Vt**, not U, Sigma, V. It stores singular values in nonincreasing order [D1].

```python
S = np.array([[1.,2.],[0.,1.]])
U,s,Vt = np.linalg.svd(S)
print(np.round(s,3)) # [2.414 .414]
assert np.allclose(S,U@np.diag(s)@Vt)
for i in range(len(s)):
    assert np.allclose(S@Vt[i,:],s[i]*U[:,i])
```

For a real matrix, `Vt[i,:]` supplies v_i's entries, while `U[:,i]` supplies u_i. NumPy 1-D vectors do not need an extra transpose for the matrix-vector check above. Overall signs of matched singular vectors can vary.

Conceptually, V.T changes input coordinates, Sigma stretches, and U changes output coordinates. Orthogonal matrices may rotate **or reflect**, so “rotate → stretch → rotate” is an intuition rather than a restriction to rotations only.

For full rectangular SVD, the precise Gram identity is `M.T@M = V@(Sigma.T@Sigma)@V.T`. Writing Sigma² without explaining its shape is unsafe when Sigma is rectangular. Right singular vectors are eigenvectors of M.T@M, with eigenvalues sigma²; left singular vectors correspond to M@M.T.

## 17. Reduced SVD avoids unused columns

With q=min(m,n), `full_matrices=False` returns U of shape (m,q), s of shape (q,), and Vt of shape (q,n) [D1]. It still reconstructs the entire original matrix; **reduced** does not mean you already discarded small singular values.

```python
M = np.array([[1.,2.],[3.,4.],[5.,6.]]) # (3,2)
Uf,s,Vtf = np.linalg.svd(M,full_matrices=True)
Ur,sr,Vtr = np.linalg.svd(M,full_matrices=False)
print(Uf.shape,s.shape,Vtf.shape) # (3,3) (2,) (2,2)
print(Ur.shape,sr.shape,Vtr.shape) # (3,2) (2,) (2,2)
assert np.allclose(M,(Ur*sr)@Vtr)
```

`Ur*sr` scales U's columns using broadcasting. It is equivalent to Ur@diag(sr) here, while avoiding the explicit diagonal allocation.

For full SVD of that tall matrix, `Uf@diag(s)@Vtf` has incompatible dimensions. Either use the first q columns of Uf or build a full (m,n) Sigma:

```python
Sigma = np.zeros(M.shape)
q = len(s)
Sigma[:q,:q] = np.diag(s)
assert np.allclose(M,Uf@Sigma@Vtf)
assert np.allclose(M,(Uf[:,:q]*s)@Vtf[:q,:])
```

The notebook's square shear example can use diag(s) with full factors because all sizes are 2. Its image code explicitly slices U and Vt before reconstruction. Use shape reasoning rather than copying a square-case expression onto every matrix.

## 18. Rank and low-rank approximation

The exact rank of M is the number of nonzero singular values. Numerically, use a tolerance rather than testing each floating-point value against exact zero. `np.linalg.matrix_rank` follows numerical rank rules.

SVD writes M as a sum of rank-1 pieces:

`M = sum_i sigma_i * outer(u_i,v_i)`.

Keeping the first k pieces gives a rank-at-most-k approximation:

```python
M = np.array([[3.,0.],[0.,1.]])
U,s,Vt = np.linalg.svd(M,full_matrices=False)
k = 1
Mk = (U[:,:k]*s[:k])@Vt[:k,:]
print(Mk) # [[3. 0.], [0. 0.]]
piece = s[0]*np.outer(U[:,0],Vt[0,:])
assert np.allclose(Mk,piece)
```

The big singular value 3 is kept; the smaller stretch 1 is dropped. Retaining k=q reconstructs M to numerical precision. An approximation can have rank smaller than k if some retained singular values are zero.

Truncated SVD gives an optimal rank-at-most-k approximation under Frobenius squared error and spectral norm. For Frobenius error:

`||M−Mk||_F² = sum(s[k:]**2)`.

```python
error_sq = np.linalg.norm(M-Mk,'fro')**2
print(error_sq) # 1.0
assert np.isclose(error_sq,np.sum(s[k:]**2))
```

Singular values, squared singular values and PCA variances are three related but different quantities. A singular value can never be negative even if M has negative eigenvalues.

## 19. PCA directly from SVD

Let centered data be `Xc=U@diag(s)@Vt`. Then sample covariance is `Xc.T@Xc/(n−1)`, so:

```text
PCA directions W = V = Vt.T
PCA scores Z = Xc@V = U*s
PCA variances = s**2/(n−1)
```

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
Xc = X-X.mean(axis=0)
U,s,Vt = np.linalg.svd(Xc,full_matrices=False)
scores = Xc@Vt.T
assert np.allclose(scores,U*s)
print(np.round(s**2/(len(X)-1),6)) # [5. 0.]
```

Center first for ordinary PCA. Raw SVD of an uncentered matrix is a valid decomposition, but does not automatically give the centered PCA directions you intended.

If d>n, reduced SVD provides at most min(n,d) directions, and centered data's rank is at most min(n−1,d). A covariance eigendecomposition can list additional zero-variance feature-space directions. This explains why different implementations can return different numbers of uninformative components.

Using SVD directly also avoids explicitly forming Xc.T@Xc, which can worsen numerical conditioning by squaring singular-value scale differences. The lecture uses the covariance method for explanation; SVD is a useful computational connection.

## 20. An image is a matrix: the lecture example

The sample image is RGB with shape (427,640,3). The notebook averages its color channels to produce a grayscale matrix of shape (427,640):

```python
from sklearn.datasets import load_sample_image

rgb = load_sample_image('china.jpg')
img = rgb.mean(axis=2)
print(rgb.shape,img.shape) # (427,640,3) (427,640)
Uimg,simg,Vtimg = np.linalg.svd(img,full_matrices=False)
k = 50
approx = (Uimg[:,:k]*simg[:k])@Vtimg[:k,:]
print(approx.shape) # (427,640)
```

Averaging channels is the notebook's simple grayscale rule, not a perceptually weighted luminance conversion. This image SVD is **not centered PCA**: we are approximating the pixel matrix directly, including its average brightness.

![Original grayscale image and rank approximations](Week_9_Figures/08_image_approximations.png)

Low k keeps broad patterns but loses details. Higher k generally improves squared reconstruction quality. The first rank-1 piece need not have a semantic interpretation such as “one object in the scene.”

Approximate pixel values can extend outside the original display range. For consistent plots, use the same vmin/vmax for all images. Clip/cast if exporting to an 8-bit image; evaluate mathematical reconstruction error before any display clipping if using the SVD error formula.

The notebook's last shape-print cell reverses the names: **U contains left singular vectors; Vt contains right singular vectors as rows**. The shapes themselves, (427,50) and (50,640), are correct for k=50.

## 21. Storage counts and compression limits

An m×n grayscale matrix stores m*n scalar values. Storing U_k, s_k and Vt_k requires:

`m*k + k + k*n = k*(m+n+1)` scalar values.

For the lecture image and k=50:

```python
m,n = 427,640
k = 50
original = m*n
factors = k*(m+n+1)
print(original,factors) # 273280 53400
print(round(factors/original*100,2)) # 19.54% of the original scalar count
print(round(original/factors,2))    # 5.12:1 scalar-count ratio
```

SVD storage only saves scalar count if `k*(m+n+1) < m*n`. For this image, k≤255 satisfies the strict inequality. Saving all q=427 components is not scalar-count compression, even though it reconstructs the image exactly.

**Scalar count is not file size.** Float64 factors use eight bytes per scalar; the original image might use one-byte pixels or JPEG compression. Metadata and encoding also matter. The notebook's count comparison does not establish a 5.12:1 reduction in a real JPEG file.

![Image singular-value decay and approximation error](Week_9_Figures/09_image_spectrum_error.png)

Rank choice is a tradeoff among quality, factor storage and computational cost. Computing a full factorization and retaining a few factors saves stored representation, but does not retroactively make the original factorization cheap.

## 22. Read the plots and helper functions correctly

The notebook's `show_map` forms a (2,100) circle and computes M@circle. Columns are individual vectors in that geometric helper. In the dataset matrix X, rows are samples instead. Check orientation before transferring formulas between those contexts.

`scatter2d(X)` uses **only the first two columns**. Passing a full 13-column score matrix does not display all 13 PCs. Class-colored markers use external labels for visual interpretation, not for PCA fitting.

`show_projection` centers X internally, normalizes u, computes scores=Xc@u and points=outer(scores,u). Its line passes through the centered origin. A reconstruction in original measurement coordinates would need the mean added back.

`show_image` uses grayscale color mapping. Without common vmin/vmax, separate displays can use different contrast ranges and make quality comparisons misleading. Axis labels, equal aspect ratio, legends and stated units help make scientific plots interpretable.

Print precision and `suppress=True` only change display. A printed `0.000` can be a tiny nonzero floating-point value; changing print options does not round the stored array.

## 23. Coding practice: attempt before opening answers

### A. Project and reconstruct a point

Project x=[3.,1.] onto direction [1.,1.]. Return a scalar score and a 2-D projected point; verify that the residual is perpendicular.

<details>
<summary>Solution</summary>

```python
x = np.array([3.,1.])
u = np.array([1.,1.])/np.sqrt(2)
score = x@u
point = score*u
print(round(score,3),point) # 2.828 [2. 2.]
assert np.isclose((x-point)@u,0)
```

</details>

### B. Tiny PCA and one-component reconstruction

For X=[[1.,2.],[2.,4.],[3.,6.]], compute directions/variances and reconstruct from PC1. Preserve the original mean.

<details>
<summary>Solution</summary>

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
Z,W,variances = pca(X)
Xhat = Z[:,:1]@W[:,:1].T+X.mean(axis=0)
assert np.allclose(variances,[5,0],atol=1e-10)
assert np.allclose(Xhat,X)
```

Omitting the mean reconstructs centered data, not the original samples.

</details>

### C. Select components for a variance target

For eigenvalues [4.,3.,2.,1.], choose the smallest k retaining at least 85% variance.

<details>
<summary>Solution</summary>

```python
eigenvalues = np.array([4.,3.,2.,1.])
cumulative = np.cumsum(eigenvalues/eigenvalues.sum())
k = np.searchsorted(cumulative,.85)+1
print(k) # 3: cumulative ratios [.4,.7,.9,1.]
```

</details>

### D. Reconstruct a rectangular matrix using reduced SVD

For M=[[1.,2.,3.],[4.,5.,6.]], print U,s,Vt shapes and verify reconstruction. Then keep only one component.

<details>
<summary>Solution</summary>

```python
M = np.array([[1.,2.,3.],[4.,5.,6.]])
U,s,Vt = np.linalg.svd(M,full_matrices=False)
print(U.shape,s.shape,Vt.shape) # (2,2) (2,) (2,3)
assert np.allclose(M,(U*s)@Vt)
M1 = (U[:,:1]*s[:1])@Vt[:1,:]
assert M1.shape==M.shape
assert np.isclose(np.linalg.norm(M-M1,'fro')**2,np.sum(s[1:]**2))
```

</details>

### E. Compare PCA via covariance and SVD

Use the tiny line dataset. Verify that both methods give the same variances without assuming identical eigenvector signs.

<details>
<summary>Solution</summary>

```python
X = np.array([[1.,2.],[2.,4.],[3.,6.]])
Z,W,variances = pca(X)
U,s,Vt = np.linalg.svd(X-X.mean(axis=0),full_matrices=False)
assert np.allclose(variances,s**2/(len(X)-1))
# Compare the PC1 projection matrices, which ignore a direction's sign.
assert np.allclose(np.outer(W[:,0],W[:,0]),np.outer(Vt[0,:],Vt[0,:]))
```

</details>

### F. Factor-storage calculation

For a 100×80 matrix and k=10, compute scalar counts and check whether factors save space under equal bytes per scalar.

<details>
<summary>Solution</summary>

```python
m,n,k = 100,80,10
original = m*n
stored = k*(m+n+1)
print(original,stored) # 8000 1810
assert stored<original
print(round(stored/original*100,3)) # 22.625%
```

This excludes file formats, metadata and different dtype widths.

</details>

## 24. MCQs and output questions

Choose one option. Unless specified, data is real, rows are samples, and PCA uses sample covariance.

| # | Question | Options |
|---|---|---|
| 1 | X has shape (100,5); feature mean shape? | A (100,); B (5,); C (100,5); D scalar |
| 2 | Centered PCA covariance shape? | A (100,100); B (5,5); C (100,5); D (5,) |
| 3 | Sample covariance uses which divisor? | A n; B n−1; C d; D d−1 |
| 4 | PCA direction with greatest variance? | A PC1; B last PC; C always feature 0; D the mean |
| 5 | `eigh` output eigenvalues are normally ordered? | A descending; B ascending; C random; D by absolute loading |
| 6 | Reordering eigenvalues requires? | A no other change; B matching eigenvector-column reorder; C transposing X; D changing labels |
| 7 | W shape for 5 features and 2 retained PCs? | A (100,2); B (5,2); C (2,5); D (100,5) |
| 8 | Z_k shape for 100 samples and 2 PCs? | A (5,2); B (2,100); C (100,2); D (100,5) |
| 9 | Original-data reconstruction from scores? | A Zk@Wk; B Zk@Wk.T+mean; C Wk@Zk; D Zk−mean |
| 10 | PCs have diagonal covariance, so they are? | A always independent; B uncorrelated; C always unit variance; D identical |
| 11 | PCA fitting uses class labels? | A always; B no, ordinary PCA is unsupervised; C only if d>n; D labels are the mean |
| 12 | Explained ratio for [6,3,1], PC1? | A .1; B .3; C .6; D 6 |
| 13 | Standardization primarily addresses? | A arbitrary eigenvector signs; B differences in feature scales; C all nonlinear relationships; D missing labels |
| 14 | Raw full-Wine PC1 dominates mainly because? | A labels were supplied; B proline's large numerical variance; C PCA sorts strings; D only two samples exist |
| 15 | Does centering alone standardize feature std? | A yes; B no; C only for 13 features; D only for float arrays |
| 16 | Unit-direction point score is? | A x+u; B x@u; C outer(x,u); D norm(x−u) |
| 17 | Projected point from score t and unit u? | A t*u; B t+u; C u/t; D outer(u,u) always |
| 18 | Flipping one PC direction and its scores changes variance? | A doubles it; B makes it negative; C no; D makes it zero |
| 19 | NumPy SVD returns? | A U,Sigma,V; B U,s,Vt; C V,U,s; D C,W,Z |
| 20 | Singular values are? | A possibly negative; B nonnegative and descending; C eigenvalues of M directly always; D all 1 |
| 21 | Right singular vector i is found in? | A U[:,i]; B Vt[i,:]; C s[i]; D U[i,:] |
| 22 | Left singular vector i is found in? | A U[:,i]; B Vt[:,i]; C Vt[i,:]; D s[:,i] |
| 23 | Reduced SVD for (7,3) M gives U,Vt shapes? | A (7,7),(3,3); B (7,3),(3,3); C (3,7),(7,3); D (7,3),(7,3) |
| 24 | Reduced SVD already means rank-k approximation? | A yes; B no, it can reconstruct M fully; C only square matrices; D only images |
| 25 | Correct reduced reconstruction? | A U*s*Vt; B (U*s)@Vt; C U@Vt.T; D s@U@Vt |
| 26 | M@v_i equals? | A sigma_i*u_i; B lambda_i*v_i always; C u_i/sigma_i always; D zero always |
| 27 | PCA variances from SVD of Xc are? | A s; B s**2/(n−1); C s/(d−1); D U.mean(axis=0) |
| 28 | Rank relates to singular values how? | A count nonzero values mathematically; B count negative values; C sum values; D product values |
| 29 | Rank-k Frobenius squared error equals? | A sum discarded s; B sum discarded s**2; C product retained s; D sum retained eigenvectors |
| 30 | Factor storage for m×n at rank k? | A mn; B k(m+n+1); C k²mn; D m+n+k |
| 31 | Image shape (427,640), k=50: U_k shape? | A (50,640); B (427,50); C (427,427); D (50,) |
| 32 | Image factor scalar count at k=50? | A 273280; B 53400; C 21350; D 32000 |
| 33 | Increasing k normally does what to SVD squared reconstruction error? | A increases it; B cannot increase it; C always makes it zero; D no effect |
| 34 | Orthogonal factors can represent? | A rotations only; B rotations or reflections; C translations only; D only positive diagonal matrices |
| 35 | Applying raw SVD to an uncentered pixel matrix is automatically centered PCA? | A yes; B no; C only RGB; D only if square |

<details>
<summary>Answers and explanations</summary>

1. **B** — one mean per feature column.
2. **B** — covariance compares five features.
3. **B** — the lecture uses sample covariance.
4. **A** — principal directions are sorted by descending variance.
5. **B** — reverse/order paired columns for PCA.
6. **B** — preserve eigenvalue/eigenvector association.
7. **B** — directions live in five-dimensional feature space.
8. **C** — two scores for every sample.
9. **B** — return to feature coordinates and restore the mean.
10. **B** — independence is a stronger statement.
11. **B** — labels only color the example plots.
12. **C** — 6/(6+3+1).
13. **B** — comparable numerical scales before PCA.
14. **B** — raw covariance is sensitive to units.
15. **B** — subtracting the mean does not change standard deviation.
16. **B** — dot product measures signed position along u.
17. **A** — turn the scalar coordinate back into a point on the line.
18. **C** — scores change sign but squared deviations do not.
19. **B** — s is a vector; Vt is transposed right-direction storage.
20. **B** — unlike general eigenvalues, singular values are nonnegative.
21. **B** — right directions are rows of Vt.
22. **A** — left directions are columns of U.
23. **B** — q=min(7,3)=3.
24. **B** — reduced removes unused dimensions, truncation drops terms.
25. **B** — column scaling followed by matrix multiplication.
26. **A** — input and output singular directions can differ.
27. **B** — covariance eigenvalues are normalized squared singular values.
28. **A** — use a tolerance in floating-point code.
29. **B** — discarded rank-1 pieces contribute squared singular values.
30. **B** — mk+k+kn scalars.
31. **B** — m rows and k retained columns.
32. **B** — 427*50+50+50*640.
33. **B** — more retained pieces cannot worsen this optimal reconstruction error.
34. **B** — orthogonal transformations may reverse orientation.
35. **B** — ordinary PCA requires feature centering first.

</details>

## 25. Common mistakes and a last revision checklist

- Center columns, not rows, and preserve the mean for reconstruction/new samples.
- Covariance uses d×d feature comparisons, not n×n sample comparisons.
- Sort eigenvalues and matching eigenvector columns together.
- Directions W and sample scores Z are different objects.
- A unit direction is required for the simple projection formula.
- Explained variance is not classifier accuracy; PCs need not be independent or unit variance.
- Standardization is a task choice, not something centering automatically does.
- The Wine dataset here is different from Week 5's wine-quality files.
- Labels color the PCA plot but are not used to fit ordinary PCA.
- Relative loading signs matter; the whole PC's sign can reverse harmlessly.
- SVD returns Vt, and singular values are nonnegative, unlike general eigenvalues.
- U is left, Vt is right: the notebook's final labels are reversed.
- Reduced SVD and truncated SVD are different ideas.
- Full rectangular reconstruction requires a rectangular Sigma or sliced factors.
- PCA variances are s²/(n−1), not s or s² alone.
- Centered data has rank at most min(n−1,d).
- Image SVD keeps mean brightness; it is not automatically centered PCA.
- Scalar-count compression is not necessarily byte/JPEG compression.
- Common display scales matter for comparing reconstructed images.
- Treat tiny numerical values with appropriate tolerance; printed zeros are not proof of exact zero.

**Memory sheet:** center → covariance → ordered eigenvectors → scores; projection score is a dot product, reconstruction is score times direction; SVD is U,s,Vt; right vectors are rows of Vt; PCA variance is squared singular value divided by n−1.

Revision plan: first solve the one-point projection and line-data PCA by hand. Next write the PCA function and identify every shape. Then reconstruct a rectangular matrix from SVD, check the image storage calculation and answer the MCQs. Explain why raw Wine's 99.8% figure is not automatically evidence of a useful one-dimensional summary.

## 26. Sources and verification notes

Primary course source: `Lectures/Week 9/Visualization-PCA-SVD_PostLecture.ipynb`, including its saved numerical/plot outputs. The figures in this guide use the notebook's matrices, built-in Wine data and built-in sample image. The tiny hand-worked projection/PCA data and interactive demonstrations are supporting examples.

Corrections/clarifications supplied here: the notebook's left/right image-SVD labels are reversed; rectangular Gram identities need Sigma.T@Sigma; “rotation” may include reflection; uncorrelated does not mean independent; factor scalar count does not determine actual compressed file size. Full/reduced SVD reconstruction shapes were checked against official documentation.

Official references used for API checks:

```text
[D1] numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html
[D2] scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
[D3] scikit-learn.org/stable/modules/decomposition.html
[D4] scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
```

Prefix these reference addresses with `https://` when opening them. Core lecture explanations are expanded from the supplied notebook; additional details about reconstruction error, test-data reuse and numerical conditioning support exam understanding beyond its brief headings.
