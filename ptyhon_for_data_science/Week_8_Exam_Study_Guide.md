# Week 8: Linear algebra with NumPy

Beginner-friendly MTech final-exam notes with small examples, coding practice, MCQs, memory tips and offline HTML diagrams.

## 1. What to study first

The lecture `LinearAlgebra-Numpy.pptx` has 23 slides. It connects datasets to matrices, then explains elementwise operations, broadcasting, reductions, normalization, diagonal scaling, row operations, Gaussian elimination, rank, matrix products, trace, determinant, inverse, norms and eigenvalues.

You do not need to have attended the classes to use this guide. Start with shapes and the marks dataset, then work through the numerical examples. Write the shape of every intermediate array before calculating its values.

| Priority | Topics | What you should be able to do |
|---|---|---|
| Highest | `*` versus `@`, shapes, axes, broadcasting | Predict outputs and fix shape errors |
| Highest | Row operations, elimination, rank and solving | Explain whether a system has no, one or infinitely many solutions |
| High | Determinant, inverse and matrix identities | Apply formulas with the correct order and exponent |
| High | Norms, eigenvalues and eigenvector columns | Calculate small examples and verify numerical results |
| Supporting | Diagonal matrices, centering matrix, Gram matrix | Connect matrix notation to practical NumPy code |

`Tutorial/Week 8` contains graph-search Assignment 2 materials, rather than a linear-algebra assignment. They are already covered in the Week 6/7 notes. This guide follows the Week 8 lecture instead of treating that tutorial's graph work as a new linear-algebra topic.

The Python examples need NumPy and can run in a fresh notebook from top to bottom. The HTML includes clickable contents, expandable answers, print support and diagrams that work offline.

## 2. A dataset is a matrix

A row is one sample; a column is one feature. For the lecture dataset, the samples are students and the features are subject marks.

| Student | Maths | Physics | Chemistry | English |
|---|---:|---:|---:|---:|
| Asha | 78 | 85 | 62 | 90 |
| Ravi | 92 | 88 | 79 | 65 |
| Meena | 55 | 60 | 70 | 82 |
| Kiran | 88 | 95 | 91 | 73 |
| Arjun | 70 | 65 | 58 | 88 |

```python
import numpy as np

marks = np.array([
    [78,85,62,90],
    [92,88,79,65],
    [55,60,70,82],
    [88,95,91,73],
    [70,65,58,88],
])
print(marks.shape) # (5, 4): 5 students, 4 subjects
print(marks[1])    # [92 88 79 65]: Ravi
print(marks[:,0])  # [78 92 55 88 70]: Maths
```

Linear algebra provides compact ways to compute totals, scores, normalizations and transformations. Later topics such as regression and PCA build on these operations, but their full algorithms are not part of this lecture.

## 3. Translate mathematical notation into shapes

If `A ∈ ℝ^(m×n)`, A has m rows and n columns containing real values. If `x ∈ ℝ^n`, x is a vector with n entries.

| Mathematics | NumPy | Meaning |
|---|---|---|
| A has m rows, n columns | `A.shape == (m,n)` | Two-dimensional matrix |
| x has n entries | `x.shape == (n,)` | One-dimensional array |
| a₂₃ | `A[1,2]` | Second row, third column; math usually starts at 1 |
| Aᵀ | `A.T` | Transpose |
| Iₙ | `np.eye(n)` | Identity matrix |
| 1ₙ | `np.ones(n)` | Vector of ones |

```python
x = np.array([1,2,3])
print(x.shape)          # (3,)
print(x[:,None].shape)  # (3,1): column-shaped matrix
print(x[None,:].shape)  # (1,3): row-shaped matrix
print(x.T.shape)        # (3,): a 1-D transpose adds no axis
```

`None`, also written `np.newaxis`, adds an axis of length 1. `:` retains all entries along an existing axis. A 1-D array is not automatically a 2-D row or column matrix. This distinction matters for broadcasting and products.

For a 2-D A of shape `(m,n)`, A.T has shape `(n,m)` and exchanges rows with columns. `A[:,j]` has shape `(m,)`, while `A[:,j:j+1]` preserves shape `(m,1)`.

**Memory tip:** say “row, column” when indexing and “rows by columns” when reading shapes.

## 4. Special matrices

```python
O = np.zeros((3,3))
I = np.eye(3)
D = np.diag([1,2,3])
print(D) # [[1 0 0], [0 2 0], [0 0 3]]

A = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(np.diag(A)) # [1 5 9]: extracting an existing diagonal
print(np.triu(A)) # [[1 2 3], [0 5 6], [0 0 9]]
print(np.tril(A)) # [[1 0 0], [4 5 0], [7 8 9]]
```

An identity matrix has ones on the diagonal and zeros elsewhere. For compatible products, `A @ I_n = A` and `I_m @ A = A`. An m×n rectangular A needs differently sized left and right identity matrices.

A diagonal matrix has zeros off the diagonal. Upper triangular means everything below the diagonal is zero; lower triangular means everything above it is zero. These structures simplify products and determinants.

A square matrix is **symmetric** if `A.T == A`. Use `np.array_equal` for exact entries, or `np.allclose` when floating-point rounding is possible:

```python
S = np.array([[2.,1.],[1.,2.]])
print(np.allclose(S,S.T)) # True
```

`np.diag` has two roles: a 1-D input builds a diagonal matrix; a 2-D input extracts its diagonal. `triu` and `tril` return the selected triangular part; they do not sort or eliminate entries through row operations.

## 5. Elementwise operations and masks

An elementwise operation combines matching positions without summing across rows or columns.

```python
A = np.array([[1,2],[3,4]])
B = np.array([[5,6],[7,8]])
print(A+B) # [[6 8], [10 12]]
print(A*B) # [[5 12], [21 32]]
print(2*A) # [[2 4], [6 8]]
print(A**2) # [[1 4], [9 16]]: square each entry

x = np.array([1,4,9])
print(np.sqrt(x))      # [1. 2. 3.]
print(np.maximum(x,5)) # [5 5 9]
```

NumPy's universal functions, often called ufuncs, apply numerical operations across arrays. `np.exp(A)` computes e raised to each entry; it is **not** the matrix exponential. Similarly, `A**2` is not the matrix square `A @ A`.

Comparisons produce boolean arrays:

```python
passed = marks >= 60
print(passed.shape)        # (5,4)
print(passed.sum())        # 18 passed entries
print(marks[marks < 60])   # [55 58]
print(passed.sum(axis=1))  # [4 4 3 4 3]: passed subjects per student
```

True counts as 1 and False as 0. `marks >= 60` counts **subject results**, not students who pass every subject. For that, use `passed.all(axis=1)`; for at least one passing subject, use `passed.any(axis=1)`.

Python lists behave differently: `[1,2,3]*2` repeats the list and `+` concatenates lists. Numerical array `*` and `+` operate on values.

## 6. Matrix multiplication: a row meets a column

```python
A = np.array([[1,2],[3,4]])
B = np.array([[5,6],[7,8]])
print(A*B) # [[5 12], [21 32]]
print(A@B) # [[19 22], [43 50]]
print(B@A) # [[23 34], [31 46]]
```

To compute the top-right entry of A@B, multiply row 0 of A by column 1 of B, then add:

`1*6 + 2*8 = 22`.

For `A.shape=(m,n)` and `B.shape=(n,p)`, the product has shape `(m,p)`. **The inside dimensions must match; the outside dimensions remain.** Every output entry sums n products.

The rectangular lecture example is:

```python
A = np.array([[1,2,3],[4,5,6]]) # (2,3)
B = np.array([[1,0],[0,1],[2,2]]) # (3,2)
print(A@B) # [[7 8], [16 17]]: shape (2,2)
print((B@A).shape) # (3,3): the reverse product has a different shape
# A@A fails: inside dimensions 3 and 2 differ.
```

`np.matmul(A,B)` is another spelling of `A @ B`. For two 2-D arrays, `np.dot(A,B)` gives the same matrix product, but `dot` and `matmul` have different higher-dimensional rules. Do not generalize this simple equivalence blindly.

For compatible numerical elementwise products, A*B and B*A agree. Matrix products need not commute; either the values differ or one direction may not even be defined.

The identity for elementwise multiplication is an all-ones array of compatible shape. The identity for matrix multiplication is I. `A * np.eye(n)` masks off-diagonal entries of a square A instead of preserving A.

## 7. Broadcasting: inspect shapes from the right

Broadcasting permits elementwise operations on different compatible shapes. Compare corresponding dimensions from the right: they must be equal, or one must be 1. Missing leading dimensions are treated as 1 for this comparison.

```python
M = np.arange(12).reshape(3,4)
r = np.array([10,20,30,40])
print(M+r)
# [[10 21 32 43]
#  [14 25 36 47]
#  [18 29 40 51]]
```

`r.shape=(4,)` matches the four columns, so the same four offsets are applied to every row.

| Shapes | Valid? | Output |
|---|---|---|
| `(5,4)` and `(4,)` | Yes | `(5,4)`: one offset per column |
| `(5,4)` and `(5,1)` | Yes | `(5,4)`: one offset per row |
| `(5,4)` and `(5,)` | No | Rightmost dimensions 4 and 5 conflict |
| `(3,1)` and `(1,4)` | Yes | `(3,4)` |

```python
row_offset = np.array([10,20,30])
print(M + row_offset[:,None])
# [[10 11 12 13]
#  [24 25 26 27]
#  [38 39 40 41]]
```

This explains why `[:,None]` is useful: it gives offsets their own rows. Broadcasting and matrix multiplication are separate shape rules; addition can broadcast where `@` cannot, and vice versa.

**Memory tip:** elementwise compatibility checks right to left; matrix multiplication checks the two inside dimensions.

## 8. Reductions: the named axis disappears

```python
print(marks.sum(axis=0)) # [383 393 360 398]: subject totals
print(marks.sum(axis=1)) # [315 324 267 347 281]: student totals
print(marks.sum())       # 1534: grand total
print(marks.mean(axis=0))# [76.6 78.6 72. 79.6]
print(marks.mean(axis=1))# [78.75 81. 66.75 86.75 70.25]
```

For `(5,4)`, `axis=0` removes the five-row axis and leaves `(4,)`. `axis=1` removes the four-column axis and leaves `(5,)`. No axis means reduce the whole array to a scalar for these operations.

With `keepdims=True`, the reduced axis stays as length 1:

```python
print(marks.sum(axis=0,keepdims=True).shape) # (1,4)
print(marks.sum(axis=1,keepdims=True).shape) # (5,1)
```

This preserves alignment when broadcasting the result back into the original table.

### Sums can be written as matrix products

For A of shape `(m,n)`, A times a length-n vector of ones gives row sums. A length-m vector of ones multiplied from the left gives column sums.

```python
A = np.array([[1,2,3],[4,5,6]])
print(A @ np.ones(3))       # [6. 15.]: row sums
print(np.ones(2) @ A)       # [5. 7. 9.]: column sums
print(np.ones(2) @ A @ np.ones(3)) # 21.0: grand total
```

Row means divide the first result by n; column means divide the second by m. Practical code generally uses `.sum` and `.mean` directly instead of constructing ones vectors.

## 9. Normalize rows and standardize columns

### Row shares: divide each mark by that student's total

```python
totals = marks.sum(axis=1,keepdims=True) # (5,1)
share = marks / totals                 # (5,4)
print(np.round(share[0],3)) # [0.248 0.270 0.197 0.286]
print(share.sum(axis=1))    # [1. 1. 1. 1. 1.]
```

Asha's Maths share is 78/315. Each row's entries add to 1; this is different from scaling each subject into [0,1] or standardizing it.

`marks / marks.sum(axis=1)` fails here because `(5,4)` and `(5,)` do not broadcast. On a square table, a similarly wrong expression can run and divide along the wrong direction. Shape compatibility does not prove that you normalized the intended axis.

Handle zero row totals explicitly if your data can contain them:

```python
X = np.array([[0.,0.],[2.,6.]])
totals = X.sum(axis=1,keepdims=True)
shares = np.divide(X,totals,out=np.zeros_like(X),where=totals!=0)
print(shares) # [[0. 0.], [.25 .75]]
```

This chooses zero output for a zero-total row. Such a row does not sum to 1; the policy must be stated. For signed data, a zero total can occur even when entries are nonzero, so row-share normalization may not be meaningful.

### Column z-scores: subtract each subject's mean, divide by its std

```python
mu = marks.mean(axis=0) # (4,)
sd = marks.std(axis=0)  # (4,), NumPy population standard deviation
z = (marks-mu)/sd
print(np.allclose(z.mean(axis=0),0)) # True
print(np.allclose(z.std(axis=0),1))  # True
```

The column statistics broadcast naturally because they match the last dimension. Z-score standardization changes center and spread; it does not force a normal distribution or keep values in [0,1].

A constant column has sd=0. Replacing its divisor with 1 maps its centered values to zero; its resulting std is 0, not 1. NaNs require an explicit missing-data policy and, when appropriate, NaN-aware statistics.

**Memory tip:** row shares use a `(rows,1)` total; column z-scores use a `(columns,)` mean and std.

## 10. Diagonal matrices scale rows or columns

```python
A = np.array([[1,2,3],[4,5,6]])
D_rows = np.diag([10,100])
D_cols = np.diag([1,0,-1])
print(D_rows @ A) # [[10 20 30], [400 500 600]]
print(A @ D_cols) # [[1 0 -3], [4 0 -6]]
```

A diagonal matrix on the **left** scales rows: row i is multiplied by diagonal entry i. A diagonal matrix on the **right** scales columns: column j is multiplied by diagonal entry j.

Equivalent broadcasting avoids building the diagonal matrix:

```python
print(np.array([10,100])[:,None]*A) # same as D_rows@A
print(A*np.array([1,0,-1]))         # same as A@D_cols
```

For row normalization, D is the diagonal matrix of row totals and `D⁻¹ @ A` divides each row by its total, provided all totals are nonzero. Broadcasting is usually simpler and avoids a matrix inverse.

### Centering matrix H

For m rows, `H = I_m - (1/m) * 1_m 1_mᵀ`. Multiplying H@A subtracts each column's mean from every entry in that column.

```python
A = np.array([[1.,10.],[3.,30.],[5.,50.]])
m = A.shape[0]
H = np.eye(m) - np.ones((m,m))/m
centered = H@A
print(np.round(centered,6)) # [[-2. -20.], [0. 0.], [2. 20.]]
assert np.allclose(centered,A-A.mean(axis=0))
```

H is generally dense, not diagonal. A general matrix on the left combines rows; diagonal scaling is a special case. A general matrix on the right combines columns. In practical centering, use broadcasting rather than allocating an m×m H.

## 11. Elementary row operations and determinant changes

Three reversible row operations underpin elimination:

| Operation | NumPy example | Effect on determinant of square A |
|---|---|---|
| Swap two rows | `A[[0,2]] = A[[2,0]]` | Multiply by −1 |
| Multiply a row by c≠0 | `A[1] = c*A[1]` | Multiply by c |
| Add c times another row | `A[2] = A[2] + c*A[0]` | Unchanged |

```python
A = np.array([[1.,2.],[3.,4.]])
swapped = A.copy()
swapped[[0,1]] = swapped[[1,0]]
scaled = A.copy()
scaled[0] *= 3
added = A.copy()
added[1] += 2*added[0]
print(round(np.linalg.det(A)))       # -2
print(round(np.linalg.det(swapped))) # 2
print(round(np.linalg.det(scaled)))  # -6
print(round(np.linalg.det(added)))   # -2
```

**Why row operations preserve the solution:** swapping equations only changes their order. Multiplying both sides of an equation by a nonzero c gives an equivalent equation. Adding c times one equation to another also preserves any solution that satisfies both originals, and subtracting that multiple reverses the change. We are rewriting the same constraints into an easier form, not changing the answer. This is why the right side must receive the same operations as the coefficients.

Use a float array when row operations involve fractions. Otherwise assigning fractional results into an integer array can silently discard fractions, as discussed in Week 5. Preserve the original with `.copy()` if another task needs it.

The advanced-indexed right side in the row-swap expression is a copy, so both original rows are available before assignment. Be careful with sequential manual assignments: saving `temp=A[0]` as a view can corrupt a swap unless you use `A[0].copy()`.

### Elementary matrices

Apply the row operation to an identity matrix to obtain E; E@A performs that row operation on A.

```python
A = np.array([[1.,2.],[3.,4.]])
E = np.eye(2)
E[1,0] = 2
print(E@A) # [[1. 2.], [5. 8.]]: row 1 ← row 1 + 2*row 0
print(A@E) # [[5. 2.], [11. 4.]]: column 0 ← column 0 + 2*column 1
```

Right multiplication performs column operations, but the affected index is not the same as the left-row interpretation of this particular E. Work out the product rather than copying row labels into a column formula.

Swapping again, scaling by 1/c, or adding −c reverses the operation. Row scaling by zero is not invertible and is excluded from elementary operations.

## 12. Gaussian elimination: work through the lecture system

The equations are:

```text
 2x + y − z = 8
−3x − y + 2z = −11
−2x + y + 2z = −3
```

Here x, y and z are the unknown numbers we want to find. The numbers multiplying them, such as 2, 1 and −1 in the first equation, are coefficients. Store coefficients in A and right-side values in b. Writing `A @ [x,y,z] = b` is a compact way to write all three equations at once: each row generates one equation.

The augmented matrix `[A|b]` appends b as a final column. **Every row operation must also act on that final column.** To remove −3x from the second equation, add 1.5 times the first: `−3 + 1.5*2 = 0`. To remove −2x from the third, add the first: `−2 + 2 = 0`. We choose those multipliers specifically to cancel the first unknown.

```python
A = np.array([[2.,1.,-1.],[-3.,-1.,2.],[-2.,1.,2.]])
b = np.array([8.,-11.,-3.])
M = np.column_stack([A,b])
M[1] += 1.5*M[0]
M[2] += M[0]
print(M)
# [[2. 1. -1. 8.]
#  [0. .5 .5 1.]
#  [0. 2. 1. 5.]]
M[2] -= 4*M[1]
print(M)
# [[2. 1. -1. 8.]
#  [0. .5 .5 1.]
#  [0. 0. -1. 1.]]
```

The leading coefficients used to eliminate entries below them are **pivots**. After this forward elimination, the coefficient block is upper triangular.

Back substitution proceeds from the last equation:

1. `−z=1`, so z=−1.
2. `0.5y+0.5z=1`, so y=3.
3. `2x+y−z=8`, so x=2.

```python
solution = np.array([2.,3.,-1.])
print(A@solution) # [8. -11. -3.]
assert np.allclose(A@solution,b)
```

**Partial pivoting** selects the largest absolute entry in the active pivot column among remaining rows, then swaps it into the pivot position. It avoids dividing by a zero pivot when a usable row exists and helps numerical stability. The hand trace above uses the slide's original row order; a pivoted implementation can have different intermediate matrices but the same solution.

## 13. A small elimination implementation

This learning implementation handles a square, numerically nonsingular system with one right-side vector. It does not classify rectangular or singular systems; use the rank discussion next for those cases.

```python
def gaussian_solve(A,b,tol=1e-12):
    A = np.asarray(A,dtype=float)
    b = np.asarray(b,dtype=float)
    if A.ndim!=2 or A.shape[0]!=A.shape[1]:
        raise ValueError('A must be square')
    n = A.shape[0]
    if b.shape!=(n,):
        raise ValueError('b must be a length-n vector')
    M = np.column_stack([A,b]) # creates independent working data
    for k in range(n):
        pivot = k + np.argmax(np.abs(M[k:,k]))
        if abs(M[pivot,k]) <= tol:
            raise ValueError('No usable pivot at the chosen tolerance')
        M[[k,pivot]] = M[[pivot,k]]
        for i in range(k+1,n):
            factor = M[i,k]/M[k,k]
            M[i,k:] -= factor*M[k,k:]
    x = np.zeros(n)
    for i in range(n-1,-1,-1):
        x[i] = (M[i,-1] - M[i,i+1:n]@x[i+1:]) / M[i,i]
    return x

A = np.array([[2.,1.,-1.],[-3.,-1.,2.],[-2.,1.,2.]])
b = np.array([8.,-11.,-3.])
x = gaussian_solve(A,b)
print(np.round(x,6)) # [2. 3. -1.]
assert np.allclose(A@x,b)
```

The forward-elimination work is O(n³); back substitution is O(n²). This working augmented matrix uses O(n²) storage. The fixed tolerance here is an educational policy, not a universal test of exact singularity: scale and conditioning matter. For real numerical work, prefer tested library routines.

**Memory tip:** eliminate below pivots, then solve upward from the bottom.

## 14. Rank tells you how many independent constraints exist

Rank is the number of independent columns or independent rows; those counts agree. “Independent” means a row cannot be made by combining the other relevant rows. For example, `[2,4]` is twice `[1,2]`, so those two rows provide only one independent coefficient relationship. After elimination into echelon form, rank is the number of pivots/nonzero rows. Simply counting nonzero rows in the original matrix is not enough: one row may duplicate another.

For m equations in n unknowns:

| Condition | Meaning |
|---|---|
| rank(A) < rank([A|b]) | No solution; an inconsistent equation remains |
| rank(A) = rank([A|b]) = n | Exactly one solution |
| rank(A) = rank([A|b]) < n | Infinitely many solutions; free variables remain |

The number of free variables in a consistent system is `n−rank(A)`. Here n means the number of **unknowns**, not automatically the number of equations.

### Lecture example: no solution

`x+2y=3` and `2x+4y=7`. Subtracting twice the first equation from the second gives `0=1`, impossible.

```python
A = np.array([[1.,2.],[2.,4.]])
b = np.array([3.,7.])
print(np.linalg.matrix_rank(A)) # 1
print(np.linalg.matrix_rank(np.column_stack([A,b]))) # 2
```

### Lecture example: exactly one solution

`x+2y=3` and `2x+3y=5`. Elimination gives `−y=−1`, so y=1 and x=1. Both ranks are 2, equal to the two unknowns.

```python
A = np.array([[1.,2.],[2.,3.]])
b = np.array([3.,5.])
print(np.linalg.solve(A,b)) # [1. 1.]
```

### Lecture example: infinitely many solutions

`x+2y=3` and `2x+4y=6`. The second equation is redundant; elimination gives `0=0`. Choose y freely and set x=3−2y. Both ranks are 1, smaller than two unknowns.

```python
A = np.array([[1.,2.],[2.,4.]])
b = np.array([3.,6.])
print(np.linalg.matrix_rank(A)) # 1
print(np.linalg.matrix_rank(np.column_stack([A,b]))) # 1
```

A zero row of coefficients only proves inconsistency when its right side is nonzero. A singular A alone does not distinguish no solution from infinitely many; you must also inspect b or the augmented rank.

`np.linalg.matrix_rank` uses a numerical tolerance, rather than exact symbolic arithmetic. Near-dependent rows can therefore be treated as dependent. Do not compare an approximate tiny determinant to exact zero as your only numerical diagnostic.

## 15. Matrix-product properties and weighted scores

For compatible matrices:

| Property | Identity |
|---|---|
| Associative | `(A@B)@C = A@(B@C)` mathematically |
| Distributive | `A@(B+C) = A@B + A@C` |
| Usually not commutative | `A@B` need not equal `B@A` |
| Identity | `A@I = A`, `I@A = A` with compatible sizes |
| Transpose reverses order | `(A@B).T = B.T@A.T` |

Floating-point evaluation orders can differ slightly despite mathematical associativity. Use `np.allclose` to compare numerical identities.

The lecture's final-score weights are 30% Maths, 30% Physics, 20% Chemistry and 20% English:

```python
w = np.array([.3,.3,.2,.2])
score = marks@w # (5,4)@(4,) gives (5,)
print(np.round(score,1)) # [79.3 82.8 64.9 87.7 69.7]
assert np.allclose(score,(marks*w).sum(axis=1))
```

Each score is a dot product of one student's row with the weight vector. Asha's score is `78*.3+85*.3+62*.2+90*.2=79.3`. `(marks*w)` first makes a weighted table; summing across columns completes the score calculation.

### Gram matrix AᵀA

```python
A = np.array([[1.,2.],[3.,4.],[5.,6.]]) # (3,2)
gram = A.T@A
print(gram) # [[35. 44.], [44. 56.]]
print(gram.shape) # (2,2)
assert np.allclose(gram,gram.T)
```

For real A of shape `(m,n)`, A.T@A is `(n,n)`, square and symmetric. Its entries are dot products between columns. Its diagonal contains squared column lengths.

Supporting insight: it is positive semidefinite because `v.T@(A.T@A)@v = ||A@v||² >= 0`. That does **not** make it automatically invertible: dependent columns can produce a singular Gram matrix. A@A.T instead compares rows and has shape `(m,m)`.

## 16. Dot product, outer product and orthogonality

```python
u = np.array([1.,2.,3.])
v = np.array([4.,5.,6.])
print(u@v) # 32.0: one number
print(np.outer(u,v))
# [[4. 5. 6.]
#  [8. 10. 12.]
#  [12. 15. 18.]]
assert np.array_equal(np.outer(u,v),u[:,None]*v[None,:])
```

The **dot product** sums matching products and needs equal vector lengths. The **outer product** keeps every pairwise product and can use vectors of different lengths: lengths m and n give an m×n matrix.

For two 1-D arrays, `u @ v` is the dot product. `u.T @ v` is still a dot product because the 1-D transpose changes no shape; it does not create an outer product.

Two real vectors are orthogonal if their dot product is zero. For example, `[1,1]` and `[1,−1]` are perpendicular because `1*1+1*(−1)=0`. A zero vector has dot product zero with every vector, but it has no defined direction or cosine angle.

## 17. Trace and determinant

### Trace: sum the main diagonal

```python
A = np.array([[1.,2.],[3.,4.]])
print(np.trace(A)) # 5.0
```

The usual linear-algebra trace is defined for square matrices. NumPy also permits summing diagonals of rectangular arrays; do not infer that every square-matrix identity then applies unchanged.

For compatible A and B making both AB and BA square, `trace(AB)=trace(BA)`, even when AB≠BA and the two square products have different sizes.

### Determinant: an area/volume scale with orientation

For a 2×2 matrix `[[a,b],[c,d]]`, determinant is `ad−bc`:

```python
A = np.array([[1.,2.],[3.,4.]])
print(round(np.linalg.det(A))) # -2
S = np.array([[1.,2.],[2.,4.]])
print(np.linalg.det(S)) # 0.0 for this singular example
```

Absolute determinant is the area scaling factor in 2-D, or volume scaling factor in 3-D. A negative determinant reverses orientation; it does not mean a negative area. Determinant zero means the square transformation collapses at least one independent direction and has no inverse.

| Property for compatible square matrices | Formula |
|---|---|
| Product | `det(A@B)=det(A)*det(B)` |
| Transpose | `det(A.T)=det(A)` |
| Scale entire n×n matrix | `det(c*A)=c**n*det(A)` |
| Triangular matrix | Product of diagonal entries |
| Swap two rows | Changes determinant sign |
| Scale one row by c | Multiplies determinant by c |

**Common trap:** scaling the whole n×n matrix scales all n rows, so the factor is cⁿ, not c. `det(A+B)` is not generally `det(A)+det(B)`.

```python
A = np.array([[1.,2.],[3.,4.]])
print(round(np.linalg.det(3*A))) # -18 = 3**2 * (-2)
T = np.array([[2.,7.,8.],[0.,3.,9.],[0.,0.,-1.]])
print(round(np.linalg.det(T))) # -6 = 2*3*(-1)
```

Determinants require square inputs in NumPy. Invertibility is an exact mathematical property; floating-point determinant magnitude by itself is not a reliable universal conditioning test.

## 18. Inverse and solving Ax=b

For square A, its inverse reverses its transformation: `A@A_inverse=I` and `A_inverse@A=I`. Not every matrix has one.

For `A=[[a,b],[c,d]]` with `ad−bc≠0`, the inverse is:

`(1/(ad−bc)) * [[d,−b],[−c,a]]`.

```python
A = np.array([[4.,7.],[2.,6.]])
inverse = np.linalg.inv(A)
print(np.round(inverse,3)) # [[.6 -.7], [-.2 .4]]
assert np.allclose(A@inverse,np.eye(2))
```

For an n×n A, these conditions are equivalent mathematically:

- A is invertible.
- det(A)≠0.
- rank(A)=n.
- Its columns are linearly independent.
- Ax=b has exactly one solution for **every** b.

The words “for every b” matter. A singular system can still have solutions for some b, but not a unique solution in the square case.

### Prefer solve rather than explicitly forming the inverse

```python
A = np.array([[4.,7.],[2.,6.]])
b = np.array([18.,14.])
x = np.linalg.solve(A,b)
print(np.round(x,6)) # [1. 2.]
assert np.allclose(A@x,b)
```

`np.linalg.solve` is designed to solve a square full-rank system directly. Compared with computing `inv(A)@b`, it generally avoids unnecessary work and is the preferred numerical approach. Neither method rescues badly conditioned data automatically.

A singular A raises `np.linalg.LinAlgError` in an ordinary solve. Rectangular or least-squares problems require a different routine such as `np.linalg.lstsq`; that is a useful extension, not a claim that the lecture covered its full theory. A least-squares result is not necessarily an exact solution.

### Order reversal is crucial

For invertible square matrices: `(A@B)⁻¹ = B⁻¹@A⁻¹`, and `(A.T)⁻¹=(A⁻¹).T`. The reverse order cancels the transformations in the correct sequence. Matrix division is not elementwise division: `1/A` takes reciprocal entries and generally is not A⁻¹.

**Memory tip:** transpose and inverse both reverse the order of a product.

## 19. Norms and cosine similarity

A norm measures size. For x=[3,−4]:

| Norm | Formula | Result |
|---|---|---:|
| L2 / Euclidean | sqrt(sum(xᵢ²)) | 5 |
| L1 | sum(abs(xᵢ)) | 7 |
| L∞ | max(abs(xᵢ)) | 4 |

```python
x = np.array([3.,-4.])
print(np.linalg.norm(x))          # 5.0
print(np.linalg.norm(x,ord=1))    # 7.0
print(np.linalg.norm(x,ord=np.inf)) # 4.0
A = np.array([[1.,2.],[3.,4.]])
print(np.linalg.norm(A,'fro')) # sqrt(30), about 5.477
```

The Frobenius norm of a matrix is the square root of the sum of squares of **all** its entries. For a plain 2-D matrix, `np.linalg.norm(A)` defaults to that Frobenius calculation; `ord=2` explicitly asks for a different matrix norm, the spectral norm. Do not assume every “2” setting means flatten-and-sum-squares.

Cosine similarity for nonzero real vectors is `u@v / (norm(u)*norm(v))`. It measures angle rather than length:

```python
u = np.array([1.,0.])
v = np.array([0.,2.])
cosine = (u@v)/(np.linalg.norm(u)*np.linalg.norm(v))
print(cosine) # 0.0: perpendicular
```

Same direction gives 1, opposite direction gives −1, and perpendicular gives 0. Multiplying either vector by a positive scale does not change the cosine. A zero vector makes the denominator zero and needs an explicit policy; its cosine similarity is undefined.

## 20. Eigenvalues and eigenvectors

An eigenvector v is a **nonzero** vector satisfying `A@v = lambda*v`. The matrix maps that direction to a scalar multiple of itself. A positive eigenvalue stretches/shrinks without reversing direction; a negative one reverses it; zero collapses the vector to zero.

The lecture uses `K=[[2,1],[1,2]]`:

```python
K = np.array([[2.,1.],[1.,2.]])
v1 = np.array([1.,1.])
v2 = np.array([1.,-1.])
print(K@v1) # [3. 3.] = 3*v1
print(K@v2) # [1. -1.] = 1*v2
```

Why are these directions special? Applying K to `[1,0]` gives `[2,1]`, which changes its direction. Applying K to `[1,1]` gives `[3,3]`, which stays on the same line and is exactly three times the original vector. An eigenvector identifies a direction with this simple scaling behavior.

Thus (lambda=3, v=[1,1]) and (lambda=1, v=[1,−1]) are eigenpairs. Scaling an eigenvector by any nonzero factor gives another eigenvector for the same eigenvalue.

The characteristic equation is `det(K−lambda*I)=0`:

`(2−lambda)²−1 = lambda²−4lambda+3 = (lambda−1)(lambda−3)`.

Its roots are 1 and 3. Their sum is trace(K)=4; their product is det(K)=3. For square matrices, eigenvalue sums/products count algebraic multiplicity.

### NumPy returns eigenvectors as columns

```python
values, vectors = np.linalg.eig(K)
print(np.sort(values).real) # [1. 3.]: eigenvalues are real for this symmetric K
for i,value in enumerate(values):
    v = vectors[:,i] # COLUMN i belongs to eigenvalue i
    assert np.allclose(K@v,value*v)
assert np.allclose(K@vectors,vectors*values)
```

Do not use `vectors[i]` to retrieve the matching eigenvector: that selects a row. Eigenvalue order and eigenvector signs need not match your hand solution. NumPy usually returns normalized eigenvectors, so [1,1] may appear as approximately [0.707,0.707] or its negative. Depending on the routine/environment, real eigenvalues may be represented as complex values with zero imaginary parts; `.real` above is appropriate because this K is real symmetric. Do not discard genuine imaginary parts for arbitrary matrices.

For real symmetric matrices, `np.linalg.eigh` is the specialized routine and returns real eigenvalues in ascending order with orthonormal eigenvector columns. It is a useful supporting API distinction; the slide demonstrates `eig`.

Not every real square matrix has real eigenvalues, and not every square matrix has a full set of independent eigenvectors. Zero is allowed as an eigenvalue; the zero vector is excluded as an eigenvector.

**Memory tip:** eigenvectors are directions; eigenvalues are their scale factors; NumPy stores the directions in columns.

## 21. Coding practice: try before opening the answers

### A. Compute the lecture's weighted scores two ways

Use the marks matrix and weights [.3,.3,.2,.2]. Verify that matrix multiplication equals elementwise multiplication followed by a reduction. Predict both output shapes.

<details>
<summary>Solution</summary>

```python
w = np.array([.3,.3,.2,.2])
s1 = marks@w
s2 = (marks*w).sum(axis=1)
assert s1.shape==s2.shape==(5,)
assert np.allclose(s1,s2)
print(np.round(s1,1)) # [79.3 82.8 64.9 87.7 69.7]
```

The intermediate weighted table has shape (5,4); reducing axis 1 removes the subject axis.

</details>

### B. Normalize rows and verify their sums

Normalize `[[2.,6.],[3.,1.]]` so each row sums to 1. Explain why keeping the total's axis matters even for a square table.

<details>
<summary>Solution</summary>

```python
X = np.array([[2.,6.],[3.,1.]])
correct = X/X.sum(axis=1,keepdims=True)
wrong = X/X.sum(axis=1)
print(correct) # [[.25 .75], [.75 .25]]
print(wrong)   # [[.25 1.5], [.375 .25]]
assert np.allclose(correct.sum(axis=1),1)
```

The wrong expression runs because a length-2 vector matches two columns. It divides column 0 by row 0's total and column 1 by row 1's total, rather than dividing each row by its own total.

</details>

### C. Classify a system using rank

Write a function returning 'none', 'unique' or 'infinite' for a real linear system with one right-side vector. Test all three lecture cases.

<details>
<summary>Solution</summary>

```python
def classify_system(A,b):
    A = np.asarray(A,dtype=float)
    b = np.asarray(b,dtype=float)
    if A.ndim!=2 or b.shape!=(A.shape[0],):
        raise ValueError('Expected a matrix and one right-side vector')
    rank_A = np.linalg.matrix_rank(A)
    rank_aug = np.linalg.matrix_rank(np.column_stack([A,b]))
    if rank_A<rank_aug:
        return 'none'
    if rank_A==A.shape[1]:
        return 'unique'
    return 'infinite'

print(classify_system([[1,2],[2,4]],[3,7])) # none
print(classify_system([[1,2],[2,3]],[3,5])) # unique
print(classify_system([[1,2],[2,4]],[3,6])) # infinite
```

The number of unknowns is the number of columns. Numerical rank tolerances need care for near-singular data; the small exact-looking examples here are well separated.

</details>

### D. Apply row operations without changing the original

For `[[1.,2.],[3.,4.]]`, swap rows then add twice the new first row to the second. Check the final determinant.

<details>
<summary>Solution</summary>

```python
A = np.array([[1.,2.],[3.,4.]])
M = A.copy()
M[[0,1]] = M[[1,0]]
M[1] += 2*M[0]
print(M) # [[3. 4.], [7. 10.]]
assert np.isclose(np.linalg.det(M),-np.linalg.det(A))
assert np.array_equal(A,[[1.,2.],[3.,4.]])
```

The swap changes determinant sign; row addition leaves it unchanged. The original remains available.

</details>

### E. Solve and validate, including a zero initial pivot

Solve `[[0.,1.],[2.,3.]] @ x = [1.,5.]` with the learning elimination function and `np.linalg.solve`.

<details>
<summary>Solution</summary>

```python
A = np.array([[0.,1.],[2.,3.]])
b = np.array([1.,5.])
x = gaussian_solve(A,b)
print(x) # [1. 1.]
assert np.allclose(x,np.linalg.solve(A,b))
assert np.allclose(A@x,b)
```

A zero top-left entry does not prove singularity. Partial pivoting swaps the second row into the first pivot position.

</details>

### F. Verify eigenpairs without depending on their order

Compute eigenpairs of K=[[2.,1.],[1.,2.]], validate every pair, and check trace and determinant identities.

<details>
<summary>Solution</summary>

```python
K = np.array([[2.,1.],[1.,2.]])
values, vectors = np.linalg.eig(K)
assert np.allclose(K@vectors,vectors*values)
assert np.isclose(values.sum(),np.trace(K))
assert np.isclose(values.prod(),np.linalg.det(K))
assert np.allclose(np.sort(values),[1,3])
```

Column i must stay associated with eigenvalue i. If you reorder eigenvalues, reorder the corresponding eigenvector columns too.

</details>

## 22. MCQs and output questions

Choose one option per question. For shape questions, distinguish a 1-D array from a row/column matrix.

| # | Question | Options |
|---|---|---|
| 1 | Mathematical a₂₃ corresponds to? | A `A[2,3]`; B `A[1,2]`; C `A[2,1]`; D `A[3,2]` |
| 2 | A has shape (5,4); `A.sum(axis=0)` has? | A (5,); B (4,); C (5,4); D scalar |
| 3 | `A.sum(axis=1,keepdims=True)` has? | A (5,1); B (1,4); C (5,); D (4,) |
| 4 | A (5,4) plus a (5,) array? | A always works; B broadcasting error; C gives (5,5); D gives (4,5) |
| 5 | Correct per-row division for (5,4)? | A `A/A.sum(axis=1)`; B `A/A.sum(axis=1,keepdims=True)`; C `A/A.sum(axis=0)`; D `A/A.T` |
| 6 | `A*B` for NumPy arrays normally means? | A matrix product; B elementwise product; C dot only; D inverse |
| 7 | `(2,3)@(3,4)` has shape? | A (3,3); B (2,4); C (2,3); D error |
| 8 | `A**2` means? | A matrix square always; B square each entry; C inverse; D transpose |
| 9 | Identity for elementwise multiplication? | A zero matrix; B all-ones array; C identity matrix; D A.T |
| 10 | Diagonal D on the left, D@A, scales? | A columns; B rows; C determinant only; D no values |
| 11 | Diagonal D on the right, A@D, scales? | A columns; B rows; C diagonals only; D no values |
| 12 | Swapping two rows changes determinant by? | A no change; B factor −1; C factor 2; D factor n |
| 13 | Add twice another row: determinant? | A unchanged; B doubled; C squared; D becomes zero |
| 14 | det(3A) for 2×2 A is? | A 3det(A); B 6det(A); C 9det(A); D det(A)/3 |
| 15 | `[[1,2],[3,4]]` determinant? | A 10; B −2; C 2; D −5 |
| 16 | Zero determinant in a square matrix means? | A invertible; B singular; C necessarily all-zero matrix; D unique solution for every b |
| 17 | rank(A)=1, rank([A|b])=2 gives? | A one solution; B infinitely many; C no solution; D need only det |
| 18 | Both ranks=1 with two unknowns gives? | A no solution; B unique; C infinitely many; D always zero x |
| 19 | Both ranks=2 with two unknowns gives? | A unique; B infinite; C none; D cannot tell |
| 20 | Preferred square full-rank solve? | A `1/A`; B `np.linalg.solve(A,b)`; C `A*b`; D `A/b` |
| 21 | Inverse of AB is? | A A⁻¹B⁻¹; B B⁻¹A⁻¹; C AᵀBᵀ; D A+B |
| 22 | Transpose of AB is? | A AᵀBᵀ; B BᵀAᵀ; C AB; D BA |
| 23 | For A shape (5,4), A.T@A has? | A (5,5); B (4,4); C (5,4); D scalar |
| 24 | Dot of two length-3 vectors gives? | A (3,3); B one scalar; C (3,); D (1,3) |
| 25 | Outer product of length-2 and length-3 vectors gives? | A (2,3); B scalar; C error; D (3,2) |
| 26 | L2 norm of [3,−4]? | A 7; B 4; C 5; D −1 |
| 27 | L1 norm of [3,−4]? | A −1; B 5; C 7; D 4 |
| 28 | Cosine similarity of two nonzero perpendicular vectors? | A 1; B −1; C 0; D undefined |
| 29 | Eigenvector corresponding to `values[i]` from eig is? | A `vectors[i]`; B `vectors[:,i]`; C `vectors[i,i]`; D `values[:,i]` |
| 30 | K=[[2,1],[1,2]] has eigenvalues? | A 2,2; B 1,3; C −1,1; D 0,4 |
| 31 | Which cannot be an eigenvector? | A a negative-scaled direction; B a nonunit vector; C zero vector; D a vector for eigenvalue zero |
| 32 | Sum of eigenvalues of a square matrix equals? | A determinant; B trace; C rank; D Frobenius norm |
| 33 | Product of eigenvalues equals? | A determinant; B trace; C rank; D row sum |
| 34 | If the first elimination pivot is zero, what can help? | A declare no solution immediately; B swap in a usable remaining row; C replace b with zero; D multiply row by zero |
| 35 | Marks dataset entries below 60 are? | A [55,58]; B [55,60,58]; C [58]; D none |

<details>
<summary>Answers with short explanations</summary>

1. **B** — subtract one from both mathematical indices.
2. **B** — reduce rows, keep four columns.
3. **A** — the column axis becomes length 1.
4. **B** — rightmost sizes 4 and 5 conflict.
5. **B** — one total per row needs a column-shaped array.
6. **B** — `@` performs matrix multiplication.
7. **B** — inside dimensions match, outside dimensions remain.
8. **B** — use A@A for a compatible matrix square.
9. **B** — every entry multiplies by 1.
10. **B** — diagonal left multiplication scales rows.
11. **A** — diagonal right multiplication scales columns.
12. **B** — swapping reverses orientation.
13. **A** — adding another row's multiple preserves determinant.
14. **C** — cⁿ with n=2 gives 9.
15. **B** — 1*4−2*3=−2.
16. **B** — an independent direction is lost.
17. **C** — augmented rank detects inconsistency.
18. **C** — one free variable remains.
19. **A** — consistent with a pivot for each unknown.
20. **B** — solve the system directly.
21. **B** — undo the product's operations in reverse order.
22. **B** — transpose reverses multiplication order.
23. **B** — (4,5)@(5,4) gives (4,4).
24. **B** — sum three matching products.
25. **A** — keep all 2×3 pairwise products.
26. **C** — sqrt(9+16)=5.
27. **C** — |3|+|−4|=7.
28. **C** — dot product is zero, norms are nonzero.
29. **B** — eigenvectors are columns.
30. **B** — characteristic roots are 1 and 3.
31. **C** — the eigenvector definition requires nonzero v.
32. **B** — count eigenvalues with multiplicity.
33. **A** — determinant equals their product.
34. **B** — zero in one position does not prove singularity.
35. **A** — 60 meets the passing threshold.

</details>

## 23. Common exam traps and memory sheet

- Write shapes first: `(n,)`, `(n,1)` and `(1,n)` are different.
- `*`, `@`, `**2` and `np.exp` are four distinct operations.
- The axis you reduce disappears unless you keep its length-one dimension.
- A square table can hide a wrongly oriented broadcast; check the numerical row/column meaning too.
- Zero totals and zero standard deviations require explicit policies.
- Row operations with fractions need float storage; changing dtype afterward cannot restore lost fractions.
- Apply elimination to the whole augmented row, including b.
- Largest pivot means largest **absolute** value in the active column.
- A zero initial pivot may be fixed by swapping; it does not automatically mean no solution.
- Rank is counted after accounting for dependence, not by counting original nonzero rows.
- Singular A can mean no solution or infinitely many depending on b.
- Scaling one row multiplies determinant by c; scaling a whole n×n matrix multiplies it by cⁿ.
- Negative determinant means flipped orientation, not negative area.
- Inverse and transpose identities reverse product order.
- A Gram matrix is symmetric but may still be singular.
- Dot product is a scalar; outer product is a table of combinations.
- Cosine for a zero vector is undefined.
- Eigenvector signs/scales and eig output order can vary; verify the defining equation.
- An eigenvalue may be zero; an eigenvector may not be zero.
- Compare approximate numerical results with `allclose`/`isclose`, using a tolerance suitable for the scale and task.

**Memory phrases:** inside sizes match for `@`; left diagonal scales rows, right diagonal scales columns; row shares keep a column of totals; rank versus unknown count determines free variables; transpose/inverse reverse order; eigenvectors live in NumPy columns.

For revision, first compute the marks totals and weighted scores by hand for one student. Next redo Gaussian elimination and the three rank cases. Then solve the six coding tasks and MCQs without opening answers. Finish by explaining why one tempting wrong expression, such as square-table row normalization without keepdims, can run but still be wrong.

## 24. Sources and scope

Primary lecture source: `Lectures/Week 8/LinearAlgebra-Numpy.pptx`.

Slide mapping: dataset/notation 2–4; special matrices 5; elementwise operations/masks 6–8; broadcasting 9; reductions/normalization 10–12; diagonal scaling/row operations 13–14; elimination/rank 15–17; matrix-product properties 18–19; trace/determinant 20; inverse/solve 21; norms/eigenvalues 22.

The tutorial notebook `Tutorial/Week 8/graph_search_inclass_dijkstra_questions.ipynb` and `DA5301W_Assignment_2.pdf` were checked for scope and cover earlier graph-search work. No separate linear-algebra assignment is present in this lecture folder.

The manual elimination function, zero-denominator guards, square-table broadcasting trap, numerical conditioning notes, Gram-matrix positivity, `eigh` distinction and least-squares mention are supporting explanations beyond the slides. The guide preserves the lecture's marks, matrix products, elimination system, rank examples, inverse and eigenpairs.
