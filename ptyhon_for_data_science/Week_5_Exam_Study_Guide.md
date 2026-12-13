# Week 5: NumPy, pandas and data preprocessing

Beginner-friendly notes for the MTech final exam: concepts, small worked examples, coding patterns and MCQ practice.

## 1. What to study, and in what order

The Week 5 notebooks cover NumPy arrays, vectorization, broadcasting, statistics, matrix operations, loading wine data, missing values, and a pandas outline. Assignment 1 adds a complete preprocessing workflow using Penguins and Titanic.

Start with sections 2–6. They explain the array ideas that make the assignment code understandable. Then study missing values, scaling and encoding. Finish with pandas and the practice questions. Do not just read the code: hide the output, predict it, and run it.

**Priority guide:**

| Priority | Topics | Why they matter |
|---|---|---|
| Highest | Shape, indexing, axis, broadcasting, missing values, scaling, encoding | Repeated across lectures and assignments; useful for output questions and coding |
| High | Views/copies, dtype, statistics, pandas alignment and selection | Small mistakes change the result or cause errors |
| Also covered | Dot/cross products, trace, determinant, covariance, correlation, skew | Explicitly listed in the lecture outlines |

This is a coverage guide, not a prediction of the exam. The NumPy-only restriction belongs to Assignment 1; follow the exam question's own restrictions.

## 2. Before NumPy: what does the data look like?

A dataset is usually a table. A **row** is one observation, such as one penguin. A **column** is one feature, such as body mass. A **target** is the answer we want to predict, such as whether a passenger survived.

```text
             length  mass
penguin 0       40   3000
penguin 1       50   5000
penguin 2       45   4000
```

This table has shape `(3, 2)`: three rows and two columns. The row number starts at zero in NumPy.

NumPy's main object is an `ndarray`: an array with a shape and a single dtype. pandas adds row/column labels and allows different columns to have different dtypes.

```python
import numpy as np
import pandas as pd

numbers = [1, 2, 3]
a = np.array(numbers)
print(numbers * 2)  # [1, 2, 3, 1, 2, 3]
print(a * 2)        # [2 4 6]
```

The list repeats; the array multiplies each number. This difference is a common output-question trap.

## 3. Creating arrays and understanding their shape

```python
import numpy as np

a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.shape)  # (2, 3)
print(a.ndim)   # 2: number of axes
print(a.size)   # 6: total number of elements
print(a.dtype)  # an integer dtype; exact width can depend on environment
```

**Memory tip:** shape is the arrangement, size is the count, ndim is the number of entries in the shape tuple.

| Code | Meaning / result |
|---|---|
| `np.zeros((2, 3))` | Two rows, three columns, filled with `0.0` |
| `np.ones((2, 3))` | Same shape, filled with `1.0` |
| `np.full((2, 3), 7)` | Same shape, filled with 7 |
| `np.empty((2, 3))` | Allocates an array without initializing its values; do not predict the contents |
| `np.eye(3)` | 3×3 identity matrix: diagonal 1, elsewhere 0 |
| `np.ones_like(a)` | Ones with the shape and, by default, dtype of `a` |
| `np.arange(1, 7, 2)` | `[1, 3, 5]`; stop excluded |
| `np.linspace(0, 1, 5)` | `[0, .25, .5, .75, 1]`; endpoint included by default |

Use `linspace` when the number of evenly spaced points matters. Use `arange` when the step matters; floating-point steps can make endpoints surprising.

### Dtype: the array must choose a common representation

```python
print(np.array([1, 2.5]))         # [1.  2.5]
print(np.array([1, 2.5, "cat"]))  # all elements represented as strings
print(np.array([1+2j, 3+0j]))     # complex array
print(np.array([True, False]))    # boolean array

b = np.array([1, 2, 3])
b[0] = 9.8
print(b)                        # [9 2 3]: assignment casts to integer
```

An integer array cannot directly store a floating NaN. Convert to float before inserting missing numerical values. Fixed-width NumPy string arrays can also truncate longer strings assigned later; use a sufficiently wide string dtype or `object` when editing text.

<details>
<summary>Follow-up Q&amp;A: When is dtype decided, and why does [1, 2.5, "cat"] become strings?</summary>

**Question:** Is the data type decided when creating a NumPy array? How does NumPy select it when the input contains different types?

**Answer:** Yes. When you create an ordinary array, NumPy either infers a common dtype from the input or uses the `dtype` you explicitly request. All entries use that array dtype. For these simple mixed inputs, it chooses a representation that can accommodate the supplied values.

```python
import numpy as np

a = np.array([1, 2, 3])
print(a.dtype.kind)  # i: signed integer

b = np.array([1, 2.5])
print(b)             # [1.  2.5]
print(b.dtype.kind)  # f: floating point

c = np.array([1, 2.5, "cat"])
print(c)             # ['1' '2.5' 'cat']
print(c.dtype.kind)  # U: Unicode string
```

For `[1, 2.5]`, an integer dtype would lose the fractional part, so NumPy chooses floating point and converts `1` to `1.0`. For `[1, 2.5, "cat"]`, a numerical dtype cannot represent `"cat"`, but strings can represent all three values. The numbers become text, so the array no longer supports ordinary numerical arithmetic.

| Input | Inferred representation |
|---|---|
| `[True, False]` | Boolean |
| `[True, 2]` | Integer; `True` becomes 1 |
| `[1, 2.5]` | Floating point |
| `[1, 2+3j]` | Complex |
| `[1, 2.5, "cat"]` | Unicode strings |

This is a memory guide for common simple inputs, rather than a universal rule for every NumPy dtype. Exact integer widths and inferred string widths can vary; focus on the kind of data rather than memorizing the exact `<U...` suffix.

**You can choose the dtype yourself:**

```python
print(np.array([1, 2, 3], dtype=float)) # [1. 2. 3.]

try:
    np.array([1, 2.5, "cat"], dtype=float)
except ValueError:
    print("Cannot convert cat to a float")
```

An explicit dtype requests conversion; it cannot make an incompatible value valid.

**Exam trap: later assignment does not automatically change dtype.**

```python
a = np.array([1, 2, 3]) # integer dtype established at creation
a[0] = 2.9
print(a)               # [2 2 3]: fractional part is discarded

a = a.astype(float)    # create a converted array and keep it
a[0] = 2.9
print(a)               # [2.9 2.  3. ]
```

`astype(float)` does not restore a fraction already lost. Here we explicitly assign 2.9 again after converting.

**If you deliberately want mixed Python types:**

```python
mixed = np.array([1, 2.5, "cat"], dtype=object)
print(mixed.dtype)                    # object
print([type(value).__name__ for value in mixed]) # ['int', 'float', 'str']
```

The array still has one dtype, `object`, but its entries reference Python objects of different types. That flexibility does not make mixed text-and-number arithmetic valid.

**Memory tip:** choose the common representation at creation; cast into that representation on assignment. To change it, convert explicitly.

</details>

### Random arrays

```python
rng = np.random.default_rng(42)
u = rng.random((2, 3))          # uniform values in [0, 1)
z = rng.standard_normal((2, 3)) # normal values: mean 0, std 1 in the distribution
integers = rng.integers(1, 6, size=4)  # 1 through 5; upper bound excluded
```

A seed makes a sequence reproducible. Calling the generator again advances it. A small normal sample need not have a sample mean of exactly zero. The lecture also uses `np.random.randint`; its upper bound is excluded too.

### Reshape and transpose

```python
x = np.arange(6)
A = x.reshape(2, 3)
print(A)     # [[0 1 2]
             #  [3 4 5]]
print(A.T)   # [[0 3]
             #  [1 4]
             #  [2 5]]
print(x.reshape(3, -1).shape)  # (3, 2)
print(x.T.shape)               # (6,): 1-D transpose does not add an axis
print(x[:, None].shape)        # (6, 1): a column-shaped array
```

Reshape preserves the number of elements: 6 cannot become `(2, 4)`. One `-1` asks NumPy to infer a dimension. Transpose exchanges axes, rather than just rearranging the same flattened sequence. For a 2-D array, `A.swapaxes(0, 1)` has the same result as `A.T`. For higher dimensions, `.T` reverses all axes.

<details>
<summary>Follow-up Q&amp;A: How does print(x[:, None].shape) work?</summary>

**Question:** What does `x[:, None]` mean, and why does its shape have an extra dimension?

**Answer:** For a one-dimensional array, `:` keeps every element along its existing axis. `None` adds a new axis of length 1 at that position. It changes the arrangement of the data; it does not insert a missing value or add an extra number.

```python
import numpy as np

x = np.array([10, 20, 30])
print(x.shape)          # (3,): one axis containing three elements
print(x[:, None])
# [[10]
#  [20]
#  [30]]
print(x[:, None].shape) # (3, 1): three rows, one column
```

Read `x[:, None]` as “keep the existing axis, then add a new axis.” The new array is two-dimensional, with one value in each row. `.shape` reports that arrangement, and `print` displays the tuple.

The comma separates axis instructions; it does not mean there are already two axes in x. A `None` entry creates an axis instead of selecting an existing one.

**The position of `None` matters:**

```python
print(x[None, :])       # [[10 20 30]]
print(x[None, :].shape) # (1, 3): one row, three columns
print(x[:, None].shape)# (3, 1): three rows, one column
print(x.size, x[:, None].size) # 3 3: same number of elements
```

| Expression for a 1-D x of length n | Shape | Meaning |
|---|---|---|
| `x` | `(n,)` | One-dimensional array; no separate row/column axes |
| `x[:, None]` | `(n, 1)` | Column-shaped two-dimensional array |
| `x[None, :]` | `(1, n)` | Row-shaped two-dimensional array |

`None` here is an alias for `np.newaxis`. For this 1-D input, these produce the same values and shape:

```python
print(x[:, np.newaxis].shape) # (3, 1)
print(x.reshape(-1, 1).shape) # (3, 1)
print(x.T.shape)             # (3,): transposing a 1-D array adds no axis
```

**Why it helps with broadcasting:** suppose you want to add one offset to each row of a table.

```python
table = np.array([[1, 2], [3, 4], [5, 6]]) # shape (3, 2)
offset = np.array([10, 20, 30])            # shape (3,)

result = table + offset[:, None]          # (3, 2) + (3, 1)
print(result)
# [[11 12]
#  [23 24]
#  [35 36]]
```

The added axis makes each offset occupy its own row, then broadcasting applies it across that row's two columns. Without it, `(3, 2) + (3,)` fails because the rightmost dimensions 2 and 3 do not match.

For the original lecture example `x = np.arange(6)`, `print(x[:, None].shape)` prints **`(6, 1)`**.

**Exam traps:** `(3,)`, `(3, 1)` and `(1, 3)` are different shapes. A 1-D array is not automatically a row or column matrix. Adding an axis leaves the element count unchanged. Basic indexing with `None` creates a view that shares data with x; use `.copy()` if you need independent storage.

**Memory tip:** `None` means “new axis here.” After `:` gives a column; before `:` gives a row, for a 1-D input.

</details>

## 4. Indexing, slicing, masks and copies

Use this table for the next examples:

```python
A = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
print(A[1, 2])    # 60: row 1, column 2
print(A[0])       # [10 20 30]: first row
print(A[:, 1])    # [20 50 80]: all rows, column 1
print(A[:2, 1:])  # [[20 30], [50 60]]
print(A[-1])      # [70 80 90]: last row
print(A[:, 1:2].shape)  # (3, 1)
print(A[:, 1].shape)    # (3,)
```

`start:stop:step` includes start and excludes stop. `:` means all entries along that axis. **Memory tip:** say `A[row, column]` aloud before writing the index.

### Basic slices share data; advanced selections produce copies

```python
a = np.array([1, 2, 3, 4])
s = a[:2]
s[0] = 99
print(a)  # [99 2 3 4]

a = np.array([1, 2, 3, 4])
chosen = a[[0, 2]]
chosen[0] = 99
print(a)  # [1 2 3 4]

independent = a[:2].copy()
```

A basic slice is a **view**, like a second window onto the same data. Integer-array indexing and boolean indexing return copies when retrieving values. Direct indexed assignment, such as `a[[0, 2]] = 99`, still writes into `a`. A Python list slice creates a new list; the lecture contrasts that with NumPy slices.

Do not assume every reshape creates a copy: it can share data when possible.

### Fancy indexing: paired positions versus a rectangular selection

```python
A = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
print(A[[0, 2]])                 # rows 0 and 2
print(A[[0, 2], [1, 2]])         # [20 90]: paired coordinates (0,1), (2,2)
print(A[np.ix_([0, 2], [1, 2])]) # [[20 30], [80 90]]: all selected combinations
```

<details>
<summary>Follow-up Q&amp;A: Why do paired indices and np.ix_ select different values?</summary>

**Question:** How do `A[[0, 2], [1, 2]]` and `A[np.ix_([0, 2], [1, 2])]` work?

Start by labeling every row and column. Remember that numbering starts at zero:

```text
                 column 0   column 1   column 2
row 0               10         20         30
row 1               40         50         60
row 2               70         80         90
```

```python
import numpy as np
A = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
```

**1. Two same-shaped index lists select matching pairs.**

In `A[[0, 2], [1, 2]]`, the first list supplies row indices and the second supplies column indices. NumPy pairs the entries at the same position:

| Position in the lists | Row from `[0, 2]` | Column from `[1, 2]` | Selected element |
|---|---|---|---|
| First | 0 | 1 | `A[0, 1]` = 20 |
| Second | 2 | 2 | `A[2, 2]` = 90 |

```python
print(A[[0, 2], [1, 2]])       # [20 90]
print(A[[0, 2], [1, 2]].shape) # (2,)
```

Think of this as a list of two coordinates: `(0,1)` and `(2,2)`. It does not also select `(0,2)` or `(2,1)`. For these two equal-length 1-D lists, the pairing is like `zip([0,2], [1,2])`.

**2. `np.ix_` selects every row–column combination.**

`np.ix_([0, 2], [1, 2])` prepares indices so that each selected row is combined with every selected column:

| Selected row | Column 1 | Column 2 |
|---|---|---|
| Row 0 | `A[0,1]` = 20 | `A[0,2]` = 30 |
| Row 2 | `A[2,1]` = 80 | `A[2,2]` = 90 |

```python
print(A[np.ix_([0, 2], [1, 2])])
# [[20 30]
#  [80 90]]
print(A[np.ix_([0, 2], [1, 2])].shape) # (2, 2)
```

The result is a rectangular table: two selected rows by two selected columns. The selected rows and columns appear in the order you requested.

**How `np.ix_` creates those combinations:**

```python
rows, cols = np.ix_([0, 2], [1, 2])
print(rows)       # [[0], [2]]: shape (2, 1)
print(cols)       # [[1, 2]]: shape (1, 2)
print(rows.shape, cols.shape) # (2, 1) (1, 2)
print(A[rows, cols])          # [[20 30], [80 90]]
```

These index arrays broadcast together to shape `(2,2)`. The row indices act like `[[0,0],[2,2]]` and the column indices act like `[[1,2],[1,2]]`, giving all four coordinates. `np.ix_` returns a tuple of index arrays; `A[that_tuple]` uses them as the row and column selectors.

This connects to the earlier `None` question. For this 2-D example, you can build the same index shapes manually:

```python
rows = np.array([0, 2])[:, None] # (2, 1)
cols = np.array([1, 2])[None, :] # (1, 2)
print(A[rows, cols])            # [[20 30], [80 90]]
```

**Memory tip:** plain equal-length lists mean “pair them”; `np.ix_` means “cross them.” Two coordinate pairs produce two values; two rows crossed with two columns produce four values in a 2×2 table.

**Exam detail:** advanced index arrays are generally combined using broadcasting. The simple pair rule applies here because both plain index arrays have shape `(2,)`. `np.ix_` deliberately gives them different shapes to generate a grid. Both selections retrieve copies, so changing a separately stored result will not change A.

</details>

<details>
<summary>Follow-up Q&amp;A: Why do column indices [[1, 2]] and [1, 2] give the same grid?</summary>

**Question:** Why do both `A[[[0],[2]], [[1,2]]]` and `A[[[0],[2]], [1,2]]` select the same values?

**Answer:** Both expressions use row indices of shape `(2,1)`. The column indices have shape `(1,2)` in the first expression and `(2,)` in the second. Both are compatible with `(2,1)` under broadcasting and produce the same `(2,2)` index grid.

```python
import numpy as np
A = np.array([[10,20,30], [40,50,60], [70,80,90]])
print(np.array([[0],[2]]).shape) # (2, 1)
print(np.array([[1,2]]).shape)   # (1, 2)
print(np.array([1,2]).shape)     # (2,)
```

For broadcasting, compare shapes from the right. If one shape has fewer dimensions, treat its missing leading dimensions as length 1 **for the compatibility calculation**:

```text
First expression:      Second expression:
rows:       (2, 1)     rows:       (2, 1)
columns:    (1, 2)     columns:       (2,)  → compare as (1, 2)
result:     (2, 2)     result:     (2, 2)
```

In both cases, the row and column index grids act like:

```text
rows:       columns:    paired coordinates:
[[0, 0],    [[1, 2],    [[(0,1), (0,2)],
 [2, 2]]     [1, 2]]    [(2,1), (2,2)]]
```

```python
first = A[[[0],[2]], [[1,2]]]
second = A[[[0],[2]], [1,2]]
print(first)  # [[20 30], [80 90]]
print(second) # [[20 30], [80 90]]
assert np.array_equal(first, second)
assert np.array_equal(second, A[np.ix_([0,2], [1,2])])
```

**What changed from the original paired example?** The crucial change is the row indices becoming column-shaped:

| Row selector | Column selector | Broadcast shape | Selected values |
|---|---|---|---|
| `[0,2]`: `(2,)` | `[1,2]`: `(2,)` | `(2,)` | `[20,90]`: two coordinate pairs |
| `[[0],[2]]`: `(2,1)` | `[1,2]`: `(2,)` | `(2,2)` | `[[20,30],[80,90]]`: four coordinate pairs |
| `[[0],[2]]`: `(2,1)` | `[[1,2]]`: `(1,2)` | `(2,2)` | Same four coordinate pairs |

The general rule is that **advanced index arrays broadcast, then their corresponding entries specify coordinates**. “Plain lists pair; ix_ crosses” is a shortcut for the earlier examples. This shape-based rule explains all three expressions.

The 1-D column selector does not permanently become a 2-D array; broadcasting only treats the absent leading axis as length 1. `np.ix_` explicitly builds the singleton-axis shapes, which is convenient when choosing combinations across multiple axes.

**Memory tip:** inspect the shapes of the selectors. `(n,)` with `(n,)` pairs; `(n,1)` with `(m,)` makes an n×m grid.

</details>

### Boolean masks: ask a question about every value

```python
x = np.array([5, 12, 18, 25])
mask = (x >= 10) & (x < 20)
print(mask)       # [False True True False]
print(x[mask])    # [12 18]
print(mask.sum()) # 2: True counts as 1
print(np.where(mask, x, 0))  # [0 12 18 0]
```

Use `&`, `|` and `~` for elementwise AND, OR and NOT. Put parentheses around each comparison. Python `and`/`or` try to evaluate the truth of the whole array and fail for ordinary multi-element arrays.

`np.where(mask)` returns index arrays; `np.where(mask, yes, no)` selects values. Those are two different uses of the same function.

## 5. Vectorization and broadcasting, explained with shapes

**Vectorization** expresses a whole-array operation instead of a Python loop over individual values:

```python
x = np.array([1., 2., 3.])
print(x * x + 1)  # [2. 5. 10.]
print(np.sqrt(x)) # square root of each element
print(np.exp(x))  # e raised to each element
```

NumPy's elementwise functions are often called **ufuncs**. The work still happens, but the loops run inside NumPy. Avoid assuming `np.vectorize` is a speed optimization; it is mainly a convenient wrapper around Python calls.

**Broadcasting** lets compatible shapes participate in arithmetic. To check compatibility, compare dimensions from the **right**. Each pair must be equal, or one must be 1. Treat an absent leading dimension as 1.

### Example 1: subtract one mean per feature

```python
X = np.array([[10., 100.], [20., 200.], [30., 300.]])  # (3, 2)
mu = X.mean(axis=0)                                  # (2,), [20, 200]
print(X - mu)
# [[ -10. -100.]
#  [   0.    0.]
#  [  10.  100.]]
```

The same two means are applied to each row. This is why columnwise scaling needs no loop.

### Example 2: add one offset per row

```python
X = np.array([[1, 2, 3], [4, 5, 6]])  # (2, 3)
offset = np.array([10, 20])
# X + offset fails: rightmost dimensions 3 and 2 do not match.
print(X + offset[:, None])            # (2,3) + (2,1)
# [[11 12 13]
#  [24 25 26]]
```

### Example 3: two vectors can accidentally create a table

```python
a = np.array([1, 2, 3])       # (3,)
b = np.array([[10], [20]])   # (2,1)
print(a + b)                # shape (2,3)
# [[11 12 13]
#  [21 22 23]]
```

| Shapes | Compatible? | Result shape |
|---|---|---|
| `(4, 3)` and `(3,)` | Yes | `(4, 3)` |
| `(4, 3)` and `(4, 1)` | Yes | `(4, 3)` |
| `(4, 3)` and `(4,)` | No | Error |
| `(2, 1, 3)` and `(4, 3)` | Yes | `(2, 4, 3)` |

**Memory tip:** broadcasting checks right to left. Equal or one: proceed. Otherwise: stop.

## 6. Axis and statistics: the most useful exam skill

```python
X = np.array([[1, 10], [3, 30], [5, 50]])
print(X.mean(axis=0)) # [3. 30.]: one result per column
print(X.mean(axis=1)) # [5.5 16.5 27.5]: one result per row
print(X.mean())       # 16.5: one result for the whole array
```

An axis is the dimension that gets reduced. `axis=0` collapses the row dimension, leaving columns. `axis=1` collapses the column dimension, leaving rows.

**Memory tip:** for a `(rows, columns)` table, column statistics use `axis=0`. Explain it as “remove rows, keep columns,” rather than memorizing vague phrases like “rowwise operation.”

```python
print(X.mean(axis=1, keepdims=True).shape)  # (3, 1)
centered_rows = X - X.mean(axis=1, keepdims=True)
```

`keepdims=True` retains a length-one axis so the result broadcasts back correctly.

### Mean, median, mode and spread

For `[1, 2, 2, 9]`, the mean is 3.5, the median is 2, and the mode is 2. The mean uses every magnitude, the median uses the middle position after sorting, and the mode uses frequency. The unusually large 9 pulls up the mean.

```python
x = np.array([1., 2., 2., 9.])
print(np.mean(x), np.median(x)) # 3.5 2.0
print(x.min(), x.max())        # 1.0 9.0
print(x.var())                 # 10.25
print(x.std())                 # about 3.2016

values, counts = np.unique(x, return_counts=True)
mode = values[np.argmax(counts)]
print(mode)                    # 2.0
```

There is no standard `np.mode` function. `np.unique` sorts these numeric values; `argmax` returns the first maximum. Thus this pattern selects the smallest tied mode, as required by the Titanic assignment. `argmax` gives a position, not the actual maximum value.

Population variance is `sum((x - mean)**2) / n`. Sample variance uses `n - 1`. NumPy defaults to `ddof=0`; pandas Series standard deviation defaults to `ddof=1`.

```python
x = np.array([1., 2., 3.])
print(x.std())        # about 0.8165
print(x.std(ddof=1))  # 1.0
```

### Cumulative sum and product

```python
x = np.array([2, 3, 4])
print(np.cumsum(x)) # [2 5 9]
print(np.cumprod(x))# [2 6 24]
print(np.cumprod([0, 2, 3])) # [0 0 0]
```

A cumulative result keeps the running total at every position; an ordinary sum gives only the final total. On a 2-D array, specify an axis if you want separate row/column runs; `np.cumsum(X)` and `np.cumprod(X)` flatten by default. The notebook uses the newer `np.cumulative_prod`; `np.cumprod` is the widely supported spelling.

## 7. Multiplication and basic linear algebra

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A * B)  # [[5 12], [21 32]]: element by element
print(A @ B)  # [[19 22], [43 50]]: matrix multiplication
```

The top-left entry of `A @ B` is `1*5 + 2*7 = 19`: a row of A meets a column of B. For 2-D matrices, `np.dot(A, B)` gives the same result.

**Shape rule:** `(m, n) @ (n, p)` gives `(m, p)`. The inside dimensions must match; the outside dimensions describe the answer. This differs from broadcasting for `*`.

```python
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])
print(np.dot(u, v))    # 32 = 1*4 + 2*5 + 3*6
print(np.cross(u, v))  # [-3 6 -3]: a 3-D vector perpendicular to both
print(np.trace(A))     # 5: sum of main diagonal
print(np.linalg.det(A))# about -2: 1*4 - 2*3
print((A.T @ A).shape) # (2, 2)
```

For a rectangular `X` of shape `(n_samples, n_features)`, `X.T @ X` has shape `(n_features, n_features)`. The lecture demonstrates this pattern. A determinant requires a square matrix; zero determinant indicates a singular matrix. Floating-point answers may be close to, rather than exactly, an integer. Use `np.isclose`/`np.allclose` for numerical checks.

The 3-D cross product is a vector; the dot product of two 1-D vectors is a scalar. Do not extend the simple 2-D `dot` rule blindly to higher-dimensional arrays.

## 8. Loading data: choose the right reader

### Wine dataset from the lecture

The folder contains `wine+quality.zip`. Its CSV files use semicolons and contain a header. This example reads directly from the ZIP, so extraction is unnecessary. Run it with the working directory set to `Lectures/Week 5`.

```python
import numpy as np
from zipfile import ZipFile

with ZipFile("wine+quality.zip") as archive:
    with archive.open("winequality-red.csv") as file:
        wine = np.loadtxt(file, delimiter=";", skiprows=1)

print(wine.shape)            # (1599, 12)
print(wine[0])               # first wine, all 12 values
print(wine[:, -1])           # quality column
print(wine.mean(axis=0))     # one mean per column
print(wine.std(axis=0))      # population std per column
print(wine.min(axis=0))
print(wine.max(axis=0))
```

The notebook's `np.loadtxt('winequality-red.csv', ...)` assumes the CSV has already been extracted and is reachable from the current working directory.

### Penguins: numerical columns with missing values

```python
# Assumes penguins.csv has been downloaded into the working directory.
P = np.genfromtxt(
    "penguins.csv", delimiter=",", skip_header=1,
    usecols=(2, 3, 4, 5), dtype=float,
    missing_values="NA", filling_values=np.nan
)
species = np.genfromtxt(
    "penguins.csv", delimiter=",", skip_header=1, usecols=0, dtype=str
)
print(P.shape, species.shape) # (344, 4) (344,)
```

`loadtxt` suits simple complete numeric data. `genfromtxt` provides missing-value handling. Notice the different names: **`skiprows`** versus **`skip_header`**. Use `1` to make the number of skipped header lines explicit.

In `P`, column 0 is bill length, 1 is bill depth, 2 is flipper length, and 3 is body mass. These positions differ from the original CSV because only four columns were loaded.

## 9. Missing values: detection, statistics and imputation

NaN means a missing or undefined numerical value. It is not zero, and it is not the literal string `"NA"` or `"nan"`.

```python
P = np.array([[1., 10.], [np.nan, 20.], [3., np.nan]])
missing = np.isnan(P)
print(missing.sum())             # 2 missing cells
print(missing.sum(axis=0))       # [1 1] missing cells per column
print(missing.any(axis=1))       # [False True True]
print(missing.any(axis=1).sum()) # 2 rows with at least one missing cell
print(missing.all(axis=1))       # [False False False]
print(P.mean(axis=0))            # [nan nan]
print(np.nanmean(P, axis=0))     # [2. 15.]
print(np.nan == np.nan)          # False
```

Use `np.isnan`, not `x == np.nan`. `any` means at least one; `all` means every one. Missing cells and incomplete rows are different counts: the tutorial's Penguins output has **8 missing cells in 2 rows**, with 2 missing entries in each of the four numerical columns.

The NaN-aware family includes `nanmean`, `nanmedian`, `nanstd`, `nanmin` and `nanmax`. They ignore missing entries. An all-missing column still has no usable mean or median and needs a separate policy.

### Fill each missing cell with its own column statistic

```python
P = np.array([[1., 10.], [np.nan, 20.], [3., np.nan]])
means = np.nanmean(P, axis=0) # [2., 15.]
medians = np.nanmedian(P, axis=0)

P_mean = P.copy()
rows, cols = np.where(np.isnan(P))
P_mean[rows, cols] = means[cols]
print(P_mean) # [[1. 10.], [2. 20.], [3. 15.]]

P_median = np.where(np.isnan(P), medians, P)
assert not np.isnan(P_mean).any()
assert np.isnan(P).sum() == 2  # original remains unchanged
```

`rows` and `cols` identify paired missing coordinates. `means[cols]` chooses the appropriate mean for each cell. The shorter `where` solution works because the column vector broadcasts across rows.

**Mean versus median:** the mean is sensitive to extreme values. The median is often a better fill for skewed features. Filling with the mean preserves the observed-data mean but usually reduces variance because the new entries have zero deviation from that mean. Imputation creates no new information and can weaken relationships between features.

### Drop incomplete rows when that is the chosen policy

```python
keep = ~np.isnan(P).any(axis=1)
P_complete = P[keep]
# If species labels accompany P, filter them with exactly the same keep mask.
```

For Penguins, the two incomplete rows have all four measurements missing. Dropping those rows can be more defensible than inventing a full measurement profile. Follow the assignment's requested imputations first, then explain that tradeoff. Missing categorical sex values could be retained as an explicit `Unknown`, imputed under a stated rule, or excluded when needed; dropping observations is not automatically the only correct choice.

### Mode when NaNs are present

For the take-home's “excluding missing” mode, remove NaNs first:

```python
col = np.array([2., np.nan, 2., 1.])
valid = col[~np.isnan(col)]
values, counts = np.unique(valid, return_counts=True)
mode = values[np.argmax(counts)] if valid.size else np.nan
print(mode) # 2.0
```

Ordinary mean/median/std/min/max propagate NaN for an affected column. Mode needs an explicit missing-value policy: there is no NumPy mode whose NaN behavior you can assume. For a “without excluding missing” task, state whether you treat missingness as a counted category or report the statistic as undefined. Preserve the assignment's smallest-value tie rule for numeric modes.

## 10. Scaling: work through the numbers

Why scale? A difference of 1000 grams can overwhelm a difference of 5 millimetres in a distance calculation. The units and numerical range affect the result. Scaling makes numerical features more comparable.

### Min–max scaling

Formula: `scaled = (x - minimum) / (maximum - minimum)`.

For `[10, 20, 30]`, subtract 10 and divide by 20: `[0, 0.5, 1]`.

```python
X = np.array([[10., 100.], [20., 200.], [30., 300.]])
lo = X.min(axis=0)
span = X.max(axis=0) - lo
safe_span = np.where(span == 0, 1, span)
X_minmax = (X - lo) / safe_span
print(X_minmax) # [[0. 0.], [.5 .5], [1. 1.]]
```

A constant column has zero range. The guard maps it to zero instead of dividing by zero. The fitted data's nonconstant columns reach 0 and 1; future values outside the fitted range can produce values below 0 or above 1.

### Z-score standardization

Formula: `z = (x - mean) / standard_deviation`.

For `[10, 20, 30]`, mean = 20 and population std ≈ 8.165. The result is approximately `[-1.225, 0, 1.225]`.

```python
mu = X.mean(axis=0)
sigma = X.std(axis=0)
safe_sigma = np.where(sigma == 0, 1, sigma)
X_z = (X - mu) / safe_sigma
assert np.allclose(X_z.mean(axis=0), 0)
assert np.allclose(X_z.std(axis=0), 1)
```

The assertions apply here because every column is nonconstant. A constant column mapped to zero has std 0, not 1. Z-scores are not restricted to `[0, 1]`. Standardization does not turn an arbitrary distribution into a normal distribution.

### What the outlier example teaches

```python
values = np.array([1., 2., 3., 4., 100.])
minmax = (values - values.min()) / np.ptp(values)
z = (values - values.mean()) / values.std()
print(np.round(minmax, 3)) # [0. 0.01 0.02 0.03 1.]
print(np.round(z, 3))      # [-0.538 -0.513 -0.487 -0.461 1.999]
```

The outlier compresses the four ordinary values into a small interval under both methods. Min–max directly depends on extremes; z-score also depends on an outlier-sensitive mean and std. If asked to choose between these two, explain the tradeoff; neither is robust. Median/IQR-based scaling is a useful extension when strong outliers are present, but it is not the assignment's requested calculation.

**Memory tip:** min–max sets endpoints; z-score sets centre and spread. A z-score is not a “z-test.”

For predictive modeling, split the data first. Compute imputation/scaling statistics on training data and reuse them on test data. Using test data to fit those statistics leaks information. This is an exam-relevant extension beyond the basic assignment.

## 11. Encoding categories without inventing an order

Numbers can identify categories without being measurements. Ticket class is ordinal: First, Second, Third have a meaningful order. Island names and penguin species are nominal: their names have no natural magnitude.

### Label encoding with `unique`

```python
species = np.array(["Gentoo", "Adelie", "Gentoo", "Chinstrap"])
categories, codes = np.unique(species, return_inverse=True)
print(categories) # ['Adelie' 'Chinstrap' 'Gentoo']
print(codes)      # [2 0 2 1]
assert np.array_equal(categories[codes], species)
```

`return_inverse` gives each original entry's position in the category list. The codes preserve identity, but treating them as ordinary numerical measurements could imply false order or distance.

The Titanic task calls alphabetically sorted coding “ordinal encoding.” Follow that instruction for the task; alphabetical category codes do not establish a meaningful real-world order.

### One-hot encoding: one column per category

```python
onehot = np.zeros((species.size, categories.size), dtype=int)
onehot[np.arange(species.size), codes] = 1
print(onehot)
# [[0 0 1]
#  [1 0 0]
#  [0 0 1]
#  [0 1 0]]
assert np.all(onehot.sum(axis=1) == 1)
print(onehot.sum(axis=0)) # [1 1 2]: category counts
```

Each row chooses its category column. An alternative is `np.eye(categories.size, dtype=int)[codes]`.

```python
numeric = np.array([[1., 10.], [2., 20.], [3., 30.], [4., 40.]])
features = np.hstack([numeric, onehot])
print(features.shape) # (4, 5): 2 numerical + 3 one-hot columns
```

`hstack` joins 2-D tables horizontally and requires equal row counts. `vstack` joins vertically and requires equal column counts. For several categorical features, one-hot encode each separately and join the blocks. The total number of one-hot columns is the **sum** of the category counts, not their product.

In the Penguins tutorial, 4 numerical + 3 species columns produce `(344, 7)`. Its species counts are `[152, 68, 124]`. Each single-feature one-hot row sums to 1. If three categorical features are each fully one-hot encoded, the combined row normally sums to 3.

Keep the category mapping for new data; independently recomputing codes on test data can change their meaning. Decide how to handle unseen categories. A missing token such as `"NA"` should be handled deliberately before it becomes an accidental category.

## 12. Titanic assignment: a practical map

The take-home uses an 891-row, 15-column CSV. The aim is to describe, clean, encode, impute and scale it using NumPy only.

### Load strings first and separate the header

```python
# Assumes titanic.csv is available in the working directory.
NUMPY_TITANIC = np.genfromtxt(
    "titanic.csv", delimiter=",", skip_header=1,
    dtype=str, missing_values="", filling_values=""
)
with open("titanic.csv", encoding="utf-8") as file:
    COLUMN_NAMES = np.array(file.readline().strip().split(","))

missing = NUMPY_TITANIC == ""
counts = missing.sum(axis=0)
percentages = 100 * counts / NUMPY_TITANIC.shape[0]
```

This pattern suits the supplied simple CSV. For arbitrary CSV files containing quoted commas, use a proper CSV parser rather than splitting text manually.

The denominator for a column's missing percentage is the row count. “More than 50% missing” means `percentages > 50`, not `>= 50`.

Redundant pairs include `pclass`/`class`, `embarked`/`embark_town`, and `survived`/`alive`. Keep one representation from each pair. Keep `survived` as the target and exclude its equivalent `alive` from predictors. A derived feature is not necessarily an exact duplicate: `alone` summarizes family counts but does not preserve the exact counts.

Whenever you remove columns, update the data and names together:

```python
# Example: remove the duplicate alive column.
keep = COLUMN_NAMES != "alive"
NUMPY_TITANIC = NUMPY_TITANIC[:, keep]
COLUMN_NAMES = COLUMN_NAMES[keep]
```

Do not reuse old column positions after deletion. Look them up from the current header.

### Convert selected numerical strings safely

```python
numerical_names = ["age", "sibsp", "parch", "fare"]
positions = [np.flatnonzero(COLUMN_NAMES == name)[0] for name in numerical_names]
text = NUMPY_TITANIC[:, positions]
NUMERICAL_FEATURES = np.where(text == "", "nan", text).astype(float)
```

`pclass` can reasonably be treated as an ordinal categorical feature. Numeric storage alone does not make a column a continuous measurement. State your feature-type choices and use them consistently.

### Categorical missing values: mode among observed entries

```python
col = np.array(["S", "", "C", "S"], dtype=object)
valid = col[col != ""]
values, counts = np.unique(valid, return_counts=True)
fill = values[np.argmax(counts)]
col[col == ""] = fill
print(col) # ['S' 'S' 'C' 'S']
```

Do not count the missing token when choosing a fill category. An entirely missing column has no observed mode and needs an explicit fallback.

If `survived` is coded 0/1, its mean is the fraction who survived: `[1, 0, 1, 0]` has mean 0.5, meaning 50% survival.

**Assignment details easy to miss:**

- Preserve `NUMERICAL_FEATURES`: both imputations start from it independently.
- Both scaling methods start from `MEDIAN_IMPUTED`, as requested.
- The feature tables joined in Exercise 3 may still contain numerical NaNs; joining is not imputation.
- Keep numerical feature order consistent when printing statistics.
- Round display values to four decimals; retain full precision for calculations.
- Remove columns based on the original missingness assessment, before imputation hides missing values.

## 13. pandas: labels are part of the computation

### Series, DataFrame, Index and array

```python
import pandas as pd
import numpy as np

s = pd.Series([10, 20, 30], index=["a", "b", "c"])
df = pd.DataFrame({"name": ["Ana", "Ben", "Cara"],
                   "mark": [60., np.nan, 90.]}, index=["a", "b", "c"])
print(df.shape)  # (3, 2)
print(df["mark"].shape)    # (3,): Series
print(df[["mark"]].shape) # (3, 1): DataFrame
```

A Series is one labeled column. A DataFrame is a labeled table. Its `Index` stores axis labels; `pd.array` creates an array representation, including nullable types, without providing row labels by itself.

```python
nullable = pd.array([1, None, 3], dtype="Int64")
# Nullable integer data can represent missingness with pd.NA.
```

### `loc` versus `iloc`

```python
print(df.loc["a", "mark"])   # 60.0: label
print(df.iloc[0, 1])          # 60.0: position
print(df.loc["a":"b"].shape) # (2, 2): endpoint included on this ordered index
print(df.iloc[0:1].shape)     # (1, 2): stop excluded
print(df.loc[df["mark"] >= 70, ["name", "mark"]]) # Cara's row
```

**Memory tip:** `loc` = labels; `iloc` = integer locations. Even if labels are integers, `loc[10]` means label 10, not the eleventh row. `at` and `iat` provide label-based and position-based access to a single value.

### Arithmetic aligns labels

```python
s1 = pd.Series([10, 20], index=["a", "b"])
s2 = pd.Series([1, 2], index=["b", "c"])
result = s1 + s2
# a -> NaN, b -> 21, c -> NaN
filled = s1.add(s2, fill_value=0)
# a -> 10, b -> 21, c -> 2
```

pandas matches `b` with `b`, not the first element with the first element. If a question wants positional NumPy arithmetic, explicitly convert with `to_numpy()` and verify order first.

When a Series is added to a DataFrame, it normally aligns to **column labels**:

```python
D = pd.DataFrame({"x": [1, 2], "y": [10, 20]}, index=["a", "b"])
print(D + pd.Series({"x": 100, "y": 1000}))
# x: [101, 102], y: [1010, 1020]
print(D.add(pd.Series({"a": 5, "b": 6}), axis="index"))
# x: [6, 8], y: [15, 26]: one offset per row label
```

### Index operations, insertion, deletion and reordering

```python
i = pd.Index(["a", "b"])
j = pd.Index(["b", "c"])
print(i.union(j).tolist())        # ['a', 'b', 'c']
print(i.intersection(j).tolist()) # ['b']
print(i.difference(j).tolist())   # ['a']
print(i.insert(1, "x").tolist()) # ['a', 'x', 'b']
print(i.delete(0).tolist())       # ['b']

reordered = s.reindex(["c", "a", "x"])
# c -> 30, a -> 10, x -> NaN
```

Index methods return new Index objects; they do not change `i` in place. `reindex` selects/reorders by a requested label list and introduces missing values for new labels. `sort_index` sorts labels; `sort_values` sorts data values.

```python
df.insert(1, "passed", df["mark"] >= 50) # insert a column at position 1
smaller = df.drop(columns=["passed"])    # returns a new DataFrame
```

### Functions on data and missing values

```python
print(np.sqrt(pd.Series([1., 4., 9.])).tolist()) # [1., 2., 3.]
print(df["mark"].mean())   # 75.0: skips missing by default
print(df["mark"].median()) # 75.0
print(df["mark"].std())    # about 21.2132: ddof=1
print(df["mark"].std(ddof=0)) # 15.0
print(df["mark"].mean(skipna=False)) # NaN

numeric = df.select_dtypes(include="number")
column_ranges = numeric.apply(lambda col: col.max() - col.min(), axis=0)
row_sums = numeric.apply(lambda row: row.sum(), axis=1)
filled = df.fillna({"mark": df["mark"].median()})
complete = df.dropna(subset=["mark"])
print(df.isna().sum())
```

For `DataFrame.apply`, `axis=0` passes each column to the function; `axis=1` passes each row. Prefer direct vector operations when available. Selecting numerical columns prevents accidental arithmetic on text. `Series.map` can transform individual values or map category names through a dictionary.

Use a single selection for assignment:

```python
df.loc[df["mark"].isna(), "mark"] = 75
```

Avoid chained assignment such as `df[df["mark"].isna()]["mark"] = 75`: it does not reliably update the original, and pandas Copy-on-Write semantics make chained assignment ineffective. Do not transfer NumPy slice mutation rules directly to pandas.

Loading a CSV with pandas: `pd.read_csv("winequality-red.csv", sep=";")`. For missing tokens, specify `na_values` when needed.

### Covariance, correlation, skew and cumulative statistics

Covariance describes how two features vary together; its magnitude depends on their units. Correlation standardizes that relationship to a scale from −1 to 1 for nonconstant features. Positive means they tend to rise together; negative means one tends to fall when the other rises.

```python
D = pd.DataFrame({"x": [1., 2., 3.], "y": [2., 4., 6.]})
print(D.cov())  # [[1, 2], [2, 4]] in x,y order; sample covariance
print(D.corr()) # all entries 1: exact positive linear relationship
print(D.cumsum()) # x: [1,3,6], y: [2,6,12]
print(D.cumprod())# x: [1,2,6], y: [2,8,48]
print(D.skew())   # 0 for each symmetric three-point column
```

For NumPy tables with observations in rows, use `np.cov(X, rowvar=False)` and `np.corrcoef(X, rowvar=False)` to compare columns. The default `rowvar=True` instead treats rows as variables.

Positive skew means a longer right tail, often caused by a few large observations; negative skew means a longer left tail. Correlation does not establish causation, and zero Pearson correlation does not rule out a nonlinear relationship. A constant feature's correlation is undefined.

## 14. Lecture exercise: count values within standard deviations

“1, 2 and 3 standard deviations away” can mean within a distance or beyond it. State your interpretation. Here, **within k standard deviations** means `abs(value - mean) <= k*std`.

```python
X = np.array([[1., 10.], [2., 20.], [3., 30.]])
mu = X.mean(axis=0)
sd = X.std(axis=0)
for k in (1, 2, 3):
    within = np.abs(X - mu) <= k * sd
    print(k, within.sum(axis=0))
# 1 [1 1]
# 2 [3 3]
# 3 [3 3]
```

For beyond k standard deviations, use `>` instead. For the band between one and two, combine `distance > sd` with `distance <= 2*sd`. For incomplete data, compute `nanmean`/`nanstd` and keep track of valid counts when computing percentages.

Repeat the wine ZIP example with `winequality-white.csv` and compare the per-feature statistics. Do not assume equal row counts. Also do not assume the normal-distribution 68–95–99.7 rule applies to every real feature: it is a rule for approximately normal distributions, not a guarantee from standardization.

## 15. Corrections and scope notes for the supplied materials

- The post-lecture notebook puts the text “Numpy Vectorization and Broadcasting” in a **code** cell. That cell is explanatory prose, not runnable Python; it would raise a syntax error if executed as code.
- Notebook outputs can reflect earlier execution state. In the slicing example, the original array already shows 89 in a saved output. Use fresh arrays when practicing, and reason from the execution order.
- The tutorial prints `species_label` and `species_data` beneath the island headings. To show island results, print `island_labels` and `island_data` instead.
- The tutorial's body-mass comment says “column 4,” but body mass is index **3** in the four-column array `P`.
- Both scaling methods are affected by outliers. Calling z-score robust, or calling it a z-test, would be misleading.
- The tutorial's `normalize` function uses `(x - mean)/(max - min)`. That is mean-centred range scaling, not either of the assignment's two formulas. Its broad exception catches the text column and returns `None`, which is then assigned to that column. Select numerical columns explicitly instead.
- The tutorial also contains later regression and SVM snippets. They are not part of the Week 5 lecture outline; the main guide focuses on the Week 5 topics and Assignment 1.

## 16. Coding practice: attempt before opening the answers

### Problem A: centre every row

Given `X = np.array([[1., 3.], [2., 6.], [4., 8.]])`, subtract each row's own mean without a Python loop. Preserve shape `(3, 2)`.

<details>
<summary>Solution and reasoning</summary>

```python
X = np.array([[1., 3.], [2., 6.], [4., 8.]])
result = X - X.mean(axis=1, keepdims=True)
print(result) # [[-1. 1.], [-2. 2.], [-2. 2.]]
```

The row means have shape `(3, 1)`, which broadcasts across two columns.

</details>

### Problem B: impute, scale, verify

For `X = np.array([[1., 10.], [np.nan, 20.], [5., np.nan]])`, fill NaNs with column medians, then min–max scale. Preserve X and handle constant columns.

<details>
<summary>Solution</summary>

```python
X = np.array([[1., 10.], [np.nan, 20.], [5., np.nan]])
medians = np.nanmedian(X, axis=0)
imputed = np.where(np.isnan(X), medians, X)
span = np.ptp(imputed, axis=0)
scaled = (imputed - imputed.min(axis=0)) / np.where(span == 0, 1, span)
assert not np.isnan(scaled).any()
assert np.isnan(X).sum() == 2
print(scaled) # [[0. 0.], [.5 1.], [1. .5]]
```

</details>

### Problem C: count incomplete rows and retain labels

Given `X = np.array([[1., 2.], [np.nan, 3.], [4., 5.]])` and `labels = np.array(["A", "B", "C"])`, drop incomplete rows from both arrays.

<details>
<summary>Solution</summary>

```python
X = np.array([[1., 2.], [np.nan, 3.], [4., 5.]])
labels = np.array(["A", "B", "C"])
incomplete = np.isnan(X).any(axis=1)
print(incomplete.sum()) # 1
clean_X = X[~incomplete]
clean_labels = labels[~incomplete]
print(clean_labels) # ['A' 'C']
```

One shared mask preserves the association between measurements and labels.

</details>

### Problem D: one-hot encoding with a shape check

Encode `pets = np.array(["dog", "cat", "dog", "bird"])`. Return sorted categories, codes, one-hot rows and category counts.

<details>
<summary>Solution</summary>

```python
pets = np.array(["dog", "cat", "dog", "bird"])
categories, codes = np.unique(pets, return_inverse=True)
onehot = np.eye(categories.size, dtype=int)[codes]
print(categories)          # ['bird' 'cat' 'dog']
print(codes)               # [2 1 2 0]
print(onehot.sum(axis=0))  # [1 1 2]
assert onehot.shape == (4, 3)
assert np.all(onehot.sum(axis=1) == 1)
```

</details>

### Problem E: pandas selection and safe update

Make a DataFrame with marks `[40., np.nan, 80.]` and labels `a,b,c`. Fill the missing mark with the observed median and select marks at least 60.

<details>
<summary>Solution</summary>

```python
df = pd.DataFrame({"mark": [40., np.nan, 80.]}, index=["a", "b", "c"])
df.loc[df["mark"].isna(), "mark"] = df["mark"].median()
selected = df.loc[df["mark"] >= 60, ["mark"]]
print(selected.index.tolist()) # ['b', 'c']
```

</details>

## 17. MCQs and output questions

Choose one answer for each. Predict shapes before calculating values.

| # | Question | Options |
|---|---|---|
| 1 | `np.arange(2, 8, 2)` gives? | A `[2,4,6,8]`; B `[2,4,6]`; C `[0,2,4,6]`; D error |
| 2 | Shape of column means for a `(5,3)` array using `axis=0`? | A `(5,)`; B `(3,)`; C `(5,3)`; D scalar |
| 3 | `(5,3)` plus `(5,)` gives? | A `(5,3)`; B `(5,5)`; C broadcasting error; D `(3,5)` |
| 4 | Shape of `(4,1)` plus `(3,)`? | A `(4,3)`; B `(4,)`; C `(3,)`; D error |
| 5 | If `a=np.array([1,2,3]); b=a[:2]; b[0]=9`, a becomes? | A `[1,2,3]`; B `[9,2,3]`; C `[9,2]`; D error |
| 6 | If b is instead `a[[0,1]]`, changing b changes a? | A always; B no; C only for floats; D only for negative indices |
| 7 | Correct NumPy NaN check? | A `x == np.nan`; B `x is np.nan`; C `np.isnan(x)`; D `x == "NaN"` |
| 8 | `np.mean([1., np.nan, 3.])` gives? | A 2; B 4; C NaN; D 0 |
| 9 | `np.nanmean([1., np.nan, 3.])` gives? | A NaN; B 2; C 4/3; D error |
| 10 | NumPy default standard deviation divisor? | A n; B n−1; C n+1; D 1 |
| 11 | Z-score standardization guarantees which for nonconstant fitted data? | A values in `[0,1]`; B normal distribution; C mean 0 and population std 1; D no outliers |
| 12 | `A.shape=(3,2)`, `B.shape=(2,4)`: shape of `A @ B`? | A `(2,2)`; B `(3,4)`; C `(3,2)`; D error |
| 13 | In general, `A * B` for NumPy arrays means? | A matrix multiplication; B dot product; C elementwise multiplication; D cross product |
| 14 | Four numerical columns + species with three categories gives how many columns? | A 4; B 7; C 12; D 3 |
| 15 | pandas `s1+s2` aligns by? | A insertion position only; B label; C magnitude; D dtype |
| 16 | `df.iloc[0:2]` selects how many rows, if at least two exist? | A 1; B 2; C 3; D depends on labels |
| 17 | Best reason to avoid ordinary label codes for nominal predictors? | A cannot store strings; B codes may imply false order/distance; C always slower; D categories disappear |
| 18 | Does `np.empty((2,2))` guarantee zeros? | A yes; B no; C only floats; D only integers |
| 19 | If there are 8 missing cells in 2 rows, `isnan(X).any(axis=1).sum()` gives? | A 8; B 2; C number of columns; D 0 |
| 20 | For `[1,1,2,2]`, the assignment's smallest tied mode is? | A 1; B 2; C 1.5; D NaN |

<details>
<summary>Answers with short explanations</summary>

1. **B** — stop is excluded.
2. **B** — reduce rows and retain three columns.
3. **C** — rightmost dimensions 3 and 5 clash.
4. **A** — `(4,1)` and `(1,3)` combine to `(4,3)`.
5. **B** — basic slicing shares the data.
6. **B** — the retrieved fancy-indexed array is a copy.
7. **C** — NaN does not equal itself.
8. **C** — ordinary mean propagates NaN.
9. **B** — sum 4 divided by two observed values.
10. **A** — NumPy defaults to `ddof=0`.
11. **C** — centre and spread change; the distribution need not become normal.
12. **B** — inside dimensions match, outside dimensions remain.
13. **C** — use `@` for matrix multiplication.
14. **B** — add the feature counts, 4 + 3.
15. **B** — matching labels are paired.
16. **B** — positions 0 and 1.
17. **B** — category identifiers are not measurements.
18. **B** — its contents are uninitialized.
19. **B** — `any` reduces cells to one flag per row.
20. **A** — both tie, so choose the smaller value.

</details>

## 18. Last revision: what to remember under exam pressure

| If you see… | Think… |
|---|---|
| `axis=0` on a table | Collapse rows; get one result per column |
| `axis=1` on a table | Collapse columns; get one result per row |
| A broadcasting problem | Write shapes, compare right to left |
| `*` versus `@` | Matching elements versus row-meets-column |
| A basic NumPy slice | Shared data; use `.copy()` for independence |
| An integer/boolean selection | Retrieved values are a copy |
| NaN | `isnan`, `nanmean`, explicit missing-value policy |
| Min–max | Subtract minimum, divide by range |
| Z-score | Subtract mean, divide by std |
| `np.unique(..., return_inverse=True)` | Categories plus a code for each original row |
| One-hot shape | Rows unchanged; columns added per category |
| pandas arithmetic | Labels align before arithmetic |
| `loc` / `iloc` | Labels / positions |

For a coding question, write the input and output shapes first. Identify whether there are NaNs. Choose the reduction axis. Preserve the original if another task needs it. Check one tiny row by hand, then check the result with `shape`, `isnan`, `allclose` or category counts. A short explanation of these choices can earn marks even when the code needs a small fix.

Suggested three-pass revision: first understand the worked examples; second solve the five coding problems without looking; third answer the MCQs and explain why each wrong option is wrong. Spend extra time on the answers you got right only by guessing.

## 19. Source and verification notes

Primary course materials read for this guide:

- `Lectures/Week 5/data_analysis_101.ipynb`
- `Lectures/Week 5/data_analysis_101_post_lecture.ipynb`
- `Lectures/Week 5/Data_Analysis_with_Pandas.ipynb`
- `Lectures/Week 5/wine+quality.zip`
- `Tutorial/Week 5/By Sir Assignment-1_InClass.ipynb`
- `Assignment/DA5301W-Assignment-1/DA5301W-Assignment-1-InClass.pdf`
- `Assignment/DA5301W-Assignment-1/DA5301W-Assignment-1-Takehome.pdf`

The pandas notebook is an outline, so this guide supplies beginner examples for its listed topics. Constant-column guards, leakage, unseen categories and correlation limitations are supporting exam-relevant extensions. Recorded Penguins counts above come from the supplied tutorial output; the actual Penguins and Titanic CSVs are not bundled with those materials.

Official reference pages checked for broadcasting, views/copies, std defaults, cumulative product and pandas indexing/Copy-on-Write are listed as plain reference paths below. Prefix with `https://` if opening them in a browser:

```text
numpy.org/doc/stable/user/basics.broadcasting.html
numpy.org/doc/2.3/user/basics.copies.html
numpy.org/doc/stable/reference/generated/numpy.std.html
numpy.org/doc/stable/reference/generated/numpy.cumprod.html
numpy.org/doc/2.1/reference/generated/numpy.cumulative_prod.html
pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html
pandas.pydata.org/pandas-docs/stable/user_guide/copy_on_write.html
```
