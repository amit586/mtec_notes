# Week 7: Algorithms and complexity

Beginner-friendly MTech final-exam notes: worked examples, complete small programs, coding practice, MCQs and memory tips.

## 1. What this week covers

The Week 7 lecture explains what an algorithm is, bubble sort, growth rates and asymptotic notation, best/worst/average cases, time and space, the RAM model, merge sort, graph representations, BFS, DFS and Dijkstra. The final optional topic contrasts heuristics with approximation algorithms using traveling salesperson and vertex cover.

These notes follow both supplied PDFs. The PDFs have **41 physical pages**, because bubble-sort animations occupy several pages, but their footer labels run through **25 slides**. References below use the footer slide number, with physical page numbers where useful.

Week 7 revisits Week 6 graph algorithms but adds detailed sorting traces and a more formal explanation of complexity. Start with sorting, then complexity and memory, then the graph examples. Optional topics are labeled separately.

| Priority | Topics | What to practice |
|---|---|---|
| Highest | Bubble sort, merge sort, bounds versus cases | Trace comparisons/swaps; explain time and space |
| High | RAM assumptions and hidden Python costs | Analyze code rather than counting its lines |
| High | The lecture graph, BFS, DFS and Dijkstra | Predict orders, levels, parents and weighted costs |
| Optional lecture material | TSP heuristic and vertex-cover approximation | Distinguish a useful rule from a proven guarantee |

The HTML version includes offline diagrams and a bubble-sort stepper. The Markdown examples remain readable on their own. Run Python blocks from top to bottom; some practice solutions reuse earlier functions.

## 2. What makes something an algorithm?

An algorithm is a finite sequence of precise steps that takes a specified input and produces a specified output. Its steps must be unambiguous, and it must terminate for the valid inputs it promises to handle.

“Sort this list into increasing order” specifies a problem, but not the steps. “Compare adjacent entries, swap if the left is larger, repeat passes until sorted” describes an algorithm once its stopping rule and loop limits are made precise.

The lecture's curry instruction, “add salt until it tastes good,” is not precise: “good” is subjective, and adding salt may never reach that condition. An exam answer should explain the missing precision and termination, rather than simply calling the sentence bad.

```python
def sum_values(values):
    total = 0
    for value in values:
        total += value
    return total

print(sum_values([2, 4, 6])) # 12
print(sum_values([]))       # 0
```

The input is a finite list of numbers. The output is its sum. Every iteration has a defined operation, and the finite loop stops. Different algorithms can solve the same problem; we compare correctness, resource use and suitability for the input.

**Memory tip:** input → precise steps → output, with a stopping rule.

## 3. Bubble sort: why the largest item moves right

Bubble sort compares neighbors. If the left value is larger, it swaps them. During a left-to-right pass, the largest encountered value keeps moving right until it reaches the end of the unsorted region.

Use the lecture input `[5,1,4,2,8]`:

```text
Compare 5 and 1: swap → [1,5,4,2,8]
Compare 5 and 4: swap → [1,4,5,2,8]
Compare 5 and 2: swap → [1,4,2,5,8]
Compare 5 and 8: keep → [1,4,2,5,8]
```

After this pass, the last position is final. In this example, 8 was already there; a pass still establishes that it is the largest. The next pass can skip it.

| Stage | List after the stage | Comparisons in this pass | Swaps in this pass |
|---|---|---:|---:|
| Start | `[5,1,4,2,8]` | — | — |
| Pass 1 | `[1,4,2,5,8]` | 4 | 3 |
| Pass 2 | `[1,2,4,5,8]` | 3 | 1 |
| Pass 3 | `[1,2,4,5,8]` | 2 | 0 |
| Total | Sorted | **9** | **4** |

The list becomes sorted during pass 2, but the algorithm does not yet know it can stop. Pass 3 makes no swaps and certifies that the remaining region is sorted. **Being sorted and detecting that it is sorted can happen at different times.**

### Implement the lecture version

```python
def bubble_sort(values):
    n = len(values)
    for p in range(n - 1):
        swapped = False
        for j in range(n - 1 - p):
            if values[j] > values[j + 1]:
                values[j], values[j + 1] = values[j + 1], values[j]
                swapped = True
        if not swapped:
            break
    return values

a = [5, 1, 4, 2, 8]
print(bubble_sort(a)) # [1,2,4,5,8]
print(a)             # also sorted: this function mutates the input list
```

`p` is a zero-based pass counter. The first inner loop runs `n−1` times; the next runs `n−2`. Its last comparison is between positions `n−2−p` and `n−1−p`. Using `range(n-p)` would go too far when accessing `j+1`.

Reset `swapped=False` at the start of **each pass**, and place the early-stop test after the inner loop. One comparison with no swap does not prove the whole list is sorted.

### Count comparisons and swaps explicitly

```python
def bubble_sort_count(values):
    comparisons = swaps = 0
    n = len(values)
    for p in range(n - 1):
        swapped = False
        for j in range(n - 1 - p):
            comparisons += 1
            if values[j] > values[j + 1]:
                values[j], values[j + 1] = values[j + 1], values[j]
                swaps += 1
                swapped = True
        if not swapped:
            break
    return values, comparisons, swaps

print(bubble_sort_count([5,1,4,2,8])) # ([1,2,4,5,8], 9, 4)
print(bubble_sort_count([1,2,3,4,5])) # ([1,2,3,4,5], 4, 0)
print(bubble_sort_count([5,4,3,2,1])) # ([1,2,3,4,5], 10, 10)
```

Comparisons and swaps are different counts. In the sorted case, comparisons still happen, but no swaps happen.

## 4. Bubble-sort complexity and frequently missed details

Worst-case comparisons for n elements are:

`(n−1) + (n−2) + ... + 1 = n(n−1)/2`.

For n=10, this is 45. For n=1000, it is 499,500. Increasing a large n by a factor of 10 makes quadratic work approximately 100 times larger; exact ratios differ for small n because of the `−n` term.

| Property | Lecture implementation |
|---|---|
| Best case for n≥2 | Already sorted; n−1 comparisons; Θ(n) time |
| Worst case | Reverse sorted; Θ(n²) time |
| Average case | Uniformly random permutations of distinct values; Θ(n²) expected time |
| Auxiliary space | Θ(1), because only a few variables and temporary references are used |
| In-place | Yes, changes the supplied list |
| Stable | Yes, because equal values are not swapped |

Without the `swapped` early-stop optimization, the usual fixed-pass implementation does Θ(n²) comparisons even on sorted input. Always analyze the code you were given.

**Stability** means preserving the original order of records with equal sorting keys. If Ana and Ben both score 80, a stable score sort retains whichever appeared first. The `>` comparison avoids swapping equals; changing it to `>=` can break stability and cause unnecessary swaps.

An **inversion** is a pair of positions i<j where `values[i] > values[j]`. Every out-of-order adjacent swap removes exactly one inversion. Consequently this bubble sort's swap count equals the original inversion count. This is a supporting exam insight; comparisons are not equal to inversions.

```python
def inversion_count(values):
    return sum(values[i] > values[j]
               for i in range(len(values))
               for j in range(i + 1, len(values)))

print(inversion_count([5,1,4,2,8])) # 4
```

**Memory tip:** bubble sort fixes the right end after every pass; the no-swap flag gives the linear best case.

## 5. Growth rates: how work changes with input size

Asymptotic analysis studies growth for large input sizes. It ignores machine speed and constant factors when comparing growth classes, but those factors still affect actual runtime on small inputs.

| Growth | Example in this course | Doubling a large n roughly does what? |
|---|---|---|
| Θ(1) | Access a list position in the model | No growth |
| Θ(log n) | Binary search in sorted random-access data | Adds a constant number of steps |
| Θ(n) | Scan every list element | About 2× work |
| Θ(n log n) | Standard merge sort | Slightly more than 2× work |
| Θ(n²) | Worst-case bubble sort | About 4× work |
| Θ(2ⁿ) | Count/examine all subsets with constant work per subset | Squares the number of subsets when n doubles |
| Factorial | Enumerate candidate tours | Extremely rapid growth |

Common increasing growth order is `1 < log n < n < n log n < n² < 2ⁿ < n!`, eventually as n grows. The base of a logarithm changes a constant factor, not its asymptotic class. In merge sort, log₂ n is natural because we repeatedly halve.

Keep the dominant term: `3n²+5n+2` is Θ(n²). Do not drop a term involving another independent input variable just because it looks smaller: a graph often needs both n nodes and m edges.

**Subsets detail:** there are 2ⁿ subsets. If you explicitly copy up to n elements into each output subset, output construction can cost Θ(n·2ⁿ), rather than Θ(2ⁿ). Counting candidates and materializing them are different tasks.

## 6. O, Ω, Θ, o and ω: bounds are not cases

For nonnegative running-time functions, these symbols compare eventual growth:

| Symbol | Meaning | Example |
|---|---|---|
| O(g(n)) | Upper bound up to a positive constant | n is O(n²) |
| Ω(g(n)) | Lower bound up to a positive constant | n² is Ω(n) |
| Θ(g(n)) | Both O and Ω: a tight growth bound | 3n²+5n+2 is Θ(n²) |
| o(g(n)) | Strictly slower growth | n is o(n²) |
| ω(g(n)) | Strictly faster growth | n² is ω(n) |

Formal Big-O definition: there exist constants c>0 and n₀ such that `f(n) <= c*g(n)` for every n≥n₀. Those constants must not vary with n.

The lecture demonstrates `3n²+5n+2 <= 4n²` for n≥6. Indeed, this requires `5n+2 <= n²`, which holds from 6 onward. Therefore c=4 and n₀=6 establish O(n²). Also `3n²+5n+2 >= 3n²`, establishing Ω(n²); together they give Θ(n²).

### Use ratios to recognize strict growth

- `n/n² = 1/n → 0`, so n is o(n²).
- `3n²/n² = 3`, so 3n² is Θ(n²), **not** o(n²).
- `n²/(n log n) = n/log n` grows without bound, so n² is not O(n log n).

Being O(n²) does not mean a function is tightly quadratic. A linear function is also O(n²), O(n³), and many other loose upper bounds. Give Θ when asked for tight growth.

**Memory tip:** O is a ceiling; Ω is a floor; Θ pins down both. Lowercase o and ω mean strict separation in growth, not just a constant-factor difference.

## 7. Best, worst and average cases

A **case** tells you which inputs of size n are considered. A **bound** tells you how the resulting work grows. These answer different questions.

“Bubble sort's best-case time is Θ(n)” and “its worst-case time is Θ(n²)” are both valid statements. **Big-O does not mean worst case by definition.** You can use an upper bound for any case.

Average-case claims require a probability distribution over inputs. “Uniformly random permutations of distinct elements” is a standard assumption for bubble sort. Not every real dataset follows it.

For linear search, a first-position match needs one comparison; a last-position match or absence needs n. If the matching position is uniformly distributed among n positions, expected comparisons are `(n+1)/2`, hence Θ(n).

```python
def linear_search(values, target):
    for i, value in enumerate(values):
        if value == target:
            return i
    return -1

print(linear_search([4,7,2], 4)) # 0: first match position
print(linear_search([4,7,2], 9)) # -1: absent
```

Do not confuse the returned index with the comparison count. Output 0 does not mean no work was done.

## 8. The RAM model and hidden Python costs

RAM here means **random-access machine**, an abstract model. Memory is indexed fixed-size cells; accessing any one cell costs O(1). Basic fixed-word arithmetic, comparisons and assignments are constant-time steps.

This does not mean Python code has literally one CPU instruction per line. The model simplifies implementation details so we can count growth consistently.

The lecture's numeric-comparison assumption uses fixed-size machine words. Python integers can grow arbitrarily large, and comparing or manipulating very large integers can depend on their bit length. Comparing strings of length k can take O(k). State the fixed-size assumption when it matters.

| Python operation | Typical cost / caveat |
|---|---|
| `values[i]` | O(1) list position access |
| `len(values)` | O(1) for a Python list |
| `x in values` | O(n) worst-case scan for a list, with constant-time comparisons |
| `values[a:b]` | Θ(k) to create a k-element list slice; extra Θ(k) storage |
| `values.pop(0)` | O(n), shifts the remaining entries |
| `values.append(x)` | Amortized O(1), not a guarantee that every append is constant |
| `x in a_set` | Average O(1) under usual hash assumptions; pathological cases differ |
| `deque.popleft()` | O(1), suitable for a BFS queue |

**Week 5 connection:** a basic NumPy slice is usually a view, whereas a Python list slice creates a new list. Do not apply the NumPy rule to `values[:mid]` in merge sort.

### Count the operations using a stated model

```python
def square_count(n):
    s = 0
    for i in range(n):
        for j in range(n):
            s = s + 1
    return s

print(square_count(3)) # 9
```

The lecture counts initialization as 1, outer-loop checks as n+1, inner-loop checks as n(n+1), n² updates, and the final print as 1. Under that convention:

`T(n) = 1 + (n+1) + n(n+1) + n² + 1 = 2n²+2n+3`.

Different conventions can produce different exact constants; they still give Θ(n²). For an exact-count question, use the stated model rather than arguing about Python bytecode.

### Recognize these loop patterns

```python
def triangular_count(n):
    total = 0
    for i in range(n):
        for j in range(i):
            total += 1
    return total

print(triangular_count(5)) # 10 = 0+1+2+3+4, Θ(n²)

def halving_steps(n):
    steps = 0
    while n > 1:
        n //= 2
        steps += 1
    return steps

print(halving_steps(16)) # 4, Θ(log n)
```

Two consecutive n-step loops give Θ(n), not Θ(n²). Nested loops depend on their limits; two n-step loops nested independently give Θ(n²). A loop that doubles or halves its control value often has logarithmic iterations.

## 9. Space complexity and a time–memory tradeoff

Auxiliary space is extra working memory beyond the input. Total storage includes the input too. A list with n entries already occupies Θ(n) input storage, but bubble sort uses Θ(1) auxiliary storage.

Creating a sorted copy changes that accounting: the copy costs Θ(n), even if the sorting procedure itself works in place. Returning a reference to the mutated input does not create another n-element list.

```python
original = [3,1,2]
sorted_copy = bubble_sort(original.copy())
print(original)    # [3,1,2]
print(sorted_copy) # [1,2,3]
```

### Duplicate checking: spend memory to save scans

```python
def has_duplicate_pairs(values):
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[i] == values[j]:
                return True
    return False

def has_duplicate_set(values):
    seen = set()
    for value in values:
        if value in seen:
            return True
        seen.add(value)
    return False

print(has_duplicate_pairs([1,2,1])) # True
print(has_duplicate_set([1,2,1]))   # True
```

The pair method has Θ(n²) worst-case time and Θ(1) auxiliary space. The set method has expected O(n) time and O(n) auxiliary space under ordinary hash assumptions, and requires hashable elements. Early duplicates can make either return sooner.

Recursion uses memory even when no explicit array is created: active function calls occupy a stack. Sequential calls do not all remain active forever. Distinguish **peak live memory** from the total amount allocated during the whole run.

## 10. Merge sort: divide, sort the halves, merge

Merge sort splits the list into halves until each part has at most one element. Such a part is already sorted. It then merges sorted halves into larger sorted results.

The lecture example is `[8,3,5,1,7,2,6,4]`:

```text
Divide:
[8,3,5,1,7,2,6,4]
[8,3,5,1]                   [7,2,6,4]
[8,3]       [5,1]           [7,2]       [6,4]
[8] [3]     [5] [1]         [7] [2]     [6] [4]

Merge:
[3,8]       [1,5]           [2,7]       [4,6]
[1,3,5,8]                   [2,4,6,7]
[1,2,3,4,5,6,7,8]
```

Dividing alone does not sort the data; the merge comparisons put entries into order. A base case must use length≤1 so an empty list terminates too.

### First understand merging two sorted lists

Given `[1,3,5,8]` and `[2,4,6,7]`, compare their first unused entries. Take 1, then 2, then 3, and so on. Once a list is exhausted, copy the other list's remaining suffix; it is already sorted.

```python
def merge(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

print(merge([1,3,5,8], [2,4,6,7])) # [1,2,3,4,5,6,7,8]
print(merge([], [2,4]))            # [2,4]
```

For lists of lengths a and b, merging takes Θ(a+b) including output construction. At most a+b−1 comparisons between the two current entries are needed when both inputs are nonempty; remaining suffix copies are still work.

Do not repeatedly remove the first item with `pop(0)`; that introduces shifting costs. Index pointers i and j move through the inputs efficiently.

### Complete merge sort

```python
def merge_sort(values):
    if len(values) <= 1:
        return values.copy()
    mid = len(values) // 2
    left = merge_sort(values[:mid])
    right = merge_sort(values[mid:])
    return merge(left, right)

a = [8,3,5,1,7,2,6,4]
print(merge_sort(a)) # [1,2,3,4,5,6,7,8]
print(a)            # unchanged
print(merge_sort([]))# []
```

This version returns a new list. It uses `<=` to choose the left item on equal keys, so equal items retain their original order. The stability claim assumes a consistent ordering of comparable values; arbitrary mixed strings and numbers cannot be compared this way.

## 11. Why merge sort is Θ(n log n)

Each split approximately halves the size, giving Θ(log n) levels. At each merge level, the combined sizes of all subproblems total n. Therefore each level has Θ(n) work, and the total is Θ(n log n).

The recurrence for even n is `T(n) = 2T(n/2) + Θ(n)`, with a constant-size base case. Splitting uneven odd lengths changes no asymptotic result.

For n=8, the merge levels combine groups of 2, 4 and 8. Across each level, eight elements participate in output construction. The recursion depth is logarithmic, not n.

| Property | Standard merge sort shown here |
|---|---|
| Best / average / worst time | Θ(n log n) for this implementation |
| Output storage | Θ(n) |
| Peak auxiliary storage | Θ(n), with slices and merge outputs accounted for |
| Recursion depth | Θ(log n) |
| Stable | Yes, using left-first handling of equal values |
| In-place | No, this version creates a new list |

**Memory detail:** slices allocate at many recursion calls. Total allocation traffic can be Θ(n log n), while peak simultaneously live memory remains Θ(n). Active subproblem sizes along a recursion chain shrink geometrically: n+n/2+n/4+... is O(n).

An optimized variant can skip merging when the sorted halves already meet in order. That can change best-case behavior; it is not present in the code above.

### Bubble sort versus merge sort

| Feature | Optimized bubble sort | Merge sort shown here |
|---|---|---|
| Main idea | Adjacent swaps | Divide and merge |
| Sorted-input time | Θ(n) | Θ(n log n) |
| Worst-case time | Θ(n²) | Θ(n log n) |
| Auxiliary memory | Θ(1) | Θ(n) |
| Stable | Yes | Yes |
| Mutates the input | Yes | No |

For large general inputs, merge sort's growth is better. The bubble sort here can detect already sorted data in linear time. “Always faster” is too strong without considering input and constants.

**Memory tip:** merge sort has log n levels, n work per level, and extra room for merged values.

## 12. The lecture graph and its representations

Use **this seven-node graph**, not Week 6's six-node example:

```python
graph = {
    0: [1,2],
    1: [0,3,4],
    2: [0,4],
    3: [1,5],
    4: [1,2,5],
    5: [3,4,6],
    6: [5],
}
print(len(graph)) # 7 nodes
print(sum(len(vs) for vs in graph.values()) // 2) # 8 undirected edges
```

Vertices are the objects; edges are relationships. The dictionary stores each undirected edge twice. Degree is the number of incident edges, and the degree sum is 2m for this loop-free undirected graph.

| Property | Adjacency matrix | Adjacency list |
|---|---|---|
| Space for n nodes, m edges | Θ(n²) | Θ(n+m) |
| Edge check | O(1) | O(degree(u)) for a list |
| Iterate neighbors | O(n), scan a row | O(degree(u)) |
| Usual fit | Dense graphs | Sparse graphs |

The graph representation affects traversal costs. O(n+m) assumes neighbor iteration through adjacency lists and efficient visited bookkeeping. A matrix requires scanning rows, giving O(n²) worst-case traversal.

Neighbor order affects traversal order and which equally short path is returned. For the lecture examples, visit neighbors in increasing numeric order. Pre-sort once when running repeated searches; sorting neighbors during every traversal adds work beyond the basic traversal bound.

## 13. BFS: levels give shortest unweighted distances

Breadth-first search uses a FIFO queue and visits layers from the source. Mark a node when enqueuing it to prevent repeated discoveries in cycles.

For source 0, the lecture graph has:

| Level | Nodes |
|---|---|
| 0 | 0 |
| 1 | 1, 2 |
| 2 | 3, 4 |
| 3 | 5 |
| 4 | 6 |

The expansion order is `[0,1,2,3,4,5,6]`. Node 4 can be reached through 1 or 2 in two hops; increasing-neighbor order discovers it through 1 first.

```python
from collections import deque

def bfs_all(graph, start):
    if start not in graph:
        return [], {}, {}
    queue = deque([start])
    distance = {start: 0}
    parent = {start: None}
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in sorted(graph[u]):
            if v not in distance:
                distance[v] = distance[u] + 1
                parent[v] = u
                queue.append(v)
    return order, distance, parent

order, levels, parent = bfs_all(graph, 0)
print(order) # [0,1,2,3,4,5,6]
print(levels[6]) # 4
```

Level counts edges, not nodes. A path containing five nodes has four hops. BFS minimizes hops on an unweighted graph; it does not generally minimize arbitrary edge weights.

Time is O(n+m) with adjacency lists, before sorting overhead. Queue, parent and distance dictionaries use O(n) auxiliary space. Only the reachable component is visited unless you start another search from each unvisited component.

## 14. DFS: go deep, then backtrack

Depth-first search explores a branch before alternatives. It uses recursion or an explicit stack. A visited set prevents the undirected graph's reverse edges from causing endless recursion.

```python
def dfs_all(graph, start):
    visited = set()
    parent = {}
    order = []
    def visit(u, predecessor):
        visited.add(u)
        parent[u] = predecessor
        order.append(u)
        for v in sorted(graph[u]):
            if v not in visited:
                visit(v, u)
    if start in graph:
        visit(start, None)
    return order, parent

order, parent = dfs_all(graph, 0)
print(order) # [0,1,3,5,4,2,6]
```

The branch runs `0→1→3→5→4→2`. Node 2 has no unvisited neighbor, so the search returns through 4 to 5, then visits 6. The next item in the expansion list need not be adjacent to the previous one: backtracking may have happened between them.

DFS finds reachability but does not guarantee a shortest path. Parent links describe the search tree, not the complete sequence of expanded nodes.

Time is O(n+m) for adjacency lists before sorting overhead. This recursive version can have O(n) stack depth on a long chain; Python's recursion limit can therefore matter. Its auxiliary memory is O(n). Week 6 gives an iterative version, useful when recursion depth is a concern.

**Memory tip:** BFS spreads by level; DFS follows a branch. Queue versus stack predicts which frontier item comes next.

## 15. Reconstruct paths and handle edge cases

```python
def reconstruct_path(parent, goal):
    if goal not in parent:
        return []
    path = []
    while goal is not None:
        path.append(goal)
        goal = parent[goal]
    return path[::-1]

_, distance, parent = bfs_all(graph, 0)
print(reconstruct_path(parent, 6)) # [0,1,3,5,6]
print(distance[6])                # 4
```

Walk backwards through parents and reverse once. Repeated insertion at the start of a list adds shifting costs. The goal's parent map entry must exist before reconstruction.

If source equals destination, its path has one node and zero hops. If a destination is unreachable, return an explicit failure such as `[]` and an infinite/absent distance. Do not describe `len([])-1 = -1` as a real path length.

Expansion counts and output paths measure different things. A search that stops when it pops a goal may expand more nodes than one that stops when it first discovers the goal. State the convention if comparing counts.

## 16. Dijkstra: the lecture's weighted example

Dijkstra finds minimum total cost when edge weights are nonnegative. It repeatedly finalizes the unsettled node with smallest tentative distance and relaxes its neighbors.

**Relaxation:** if `dist[u] + w(u,v) < dist[v]`, replace dist[v] with that smaller candidate and set parent[v]=u.

The printed slide uses these undirected edges:

```python
weighted = {
    'A': {'B':4, 'C':2},
    'B': {'A':4, 'C':1, 'D':5},
    'C': {'A':2, 'B':1, 'D':8, 'E':10},
    'D': {'B':5, 'C':8, 'E':2},
    'E': {'C':10, 'D':2},
}
```

Starting at A, the printed distance table is:

| Just finalized | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| A | 0 | 4 | 2 | ∞ | ∞ |
| C | 0 | 3 | 2 | 10 | 12 |
| B | 0 | 3 | 2 | 8 | 12 |
| D | 0 | 3 | 2 | 8 | 10 |
| E | 0 | 3 | 2 | 8 | 10 |

After A, choose C because 2<4. C improves B via `2+1=3`. B then improves D via `3+5=8`. D improves E via `8+2=10`. The minimum-cost route is **A→C→B→D→E**, cost 10, with four hops.

The direct two-hop route A→C→E costs 12. Fewer hops does not necessarily mean cheaper travel. The annotated slide contains additional handwritten calculations; the code and table here follow the printed weights consistently.

### Heap implementation with stale-entry handling

```python
import heapq
import math

def dijkstra_all(graph, start):
    if start not in graph:
        return {}, {}, []
    if any(w < 0 for neighbors in graph.values() for w in neighbors.values()):
        raise ValueError('Dijkstra requires nonnegative weights')
    distance = {start: 0}
    parent = {start: None}
    heap = [(0, start)]
    settled = set()
    order = []
    while heap:
        cost, u = heapq.heappop(heap)
        if u in settled or cost != distance.get(u, math.inf):
            continue
        settled.add(u)
        order.append(u)
        for v in sorted(graph[u]):
            candidate = cost + graph[u][v]
            if candidate < distance.get(v, math.inf):
                distance[v] = candidate
                parent[v] = u
                heapq.heappush(heap, (candidate, v))
    return distance, parent, order

distance, parent, order = dijkstra_all(weighted, 'A')
print(order)       # ['A','C','B','D','E']
print(distance['E']) # 10
print(reconstruct_path(parent, 'E')) # ['A','C','B','D','E']
```

An improved distance gets a new heap entry; old expensive entries stay until popped and then are skipped. A raw heap pop is not necessarily a new expansion. If stopping at a destination, stop when its current entry is accepted/finalized, not when an edge first discovers it.

An array with linear selection gives O(n²). A binary heap gives the commonly stated O((n+m) log n) bound for simple graphs. The lazy-duplicate heap above can hold O(m) entries, so its working-memory accounting differs from a true decrease-key implementation. Zero-cost edges are allowed; negative edges break the standard guarantee. The tuple tie rule assumes node labels are comparable, as the string labels here are.

## 17. Optional: heuristics and approximation guarantees

An **exact** algorithm gives an optimal solution under its assumptions. A **heuristic** is a practical rule with no general optimality guarantee. An **approximation algorithm** provides a stated quality bound relative to an optimum for a specified problem.

### Traveling salesperson: nearest-neighbor heuristic

The traveling salesperson problem asks for a minimum-cost tour visiting each city once and returning to the start. Fixing a starting city removes rotational duplicates; in a symmetric complete instance, reverse tours have the same cost, leaving `(n−1)!/2` distinct tours for n≥3.

For n=20, `19!/2 = 60,822,550,204,416,000`, about 6×10¹⁶ tours. Explicitly summing n edges for every tour adds work per candidate. The factorial number is a candidate count, not the entire implementation's runtime by itself.

Nearest neighbor repeatedly chooses the closest unvisited city. With a dense distance table and scanning remaining cities, it uses O(n²) time. It can make a locally attractive decision that causes an expensive final leg; it has no general approximation guarantee under arbitrary distances.

```python
def nearest_neighbor(costs, start=0):
    if not costs:
        return [], 0
    unvisited = set(range(len(costs)))
    unvisited.remove(start)
    tour = [start]
    total = 0
    while unvisited:
        u = tour[-1]
        v = min(unvisited, key=lambda node: (costs[u][node], node))
        total += costs[u][v]
        tour.append(v)
        unvisited.remove(v)
    total += costs[tour[-1]][start]
    tour.append(start)
    return tour, total

costs = [[0,1,2,2], [1,0,2,2], [2,2,0,100], [2,2,100,0]]
print(nearest_neighbor(costs)) # ([0,1,2,3,0], 105)
# Another valid tour 0→2→1→3→0 costs 2+2+2+2 = 8.
```

This deliberate counterexample does not satisfy the metric triangle inequality. It demonstrates why arbitrary-distance nearest neighbor cannot promise optimality.

### Vertex cover: a simple 2-approximation

A vertex cover is a set of nodes that touches every edge. It is **not** a set of edges. For every edge (u,v), at least one endpoint must belong to the cover.

The lecture method chooses any uncovered edge, adds **both endpoints**, and removes all edges incident to those endpoints. Repeat until no uncovered edges remain.

```python
def vertex_cover_approx(edges):
    remaining = {tuple(sorted(edge)) for edge in edges}
    cover = set()
    while remaining:
        u, v = min(remaining) # deterministic choice for this example
        cover.update((u, v))
        remaining = {edge for edge in remaining if u not in edge and v not in edge}
    return cover

edges = [(0,1), (1,2), (2,3)]
print(sorted(vertex_cover_approx(edges))) # [0,1,2,3]
# Optimal cover {1,2} has size 2; returned cover has size 4.
```

Why the bound holds: selected edges are vertex-disjoint because we remove all incident edges after each selection. If k edges are selected, any cover must contain at least k vertices, one per selected edge. Our method takes 2k vertices, so `returned_size <= 2*optimal_size`.

The guarantee applies to **unweighted** vertex-cover size. Weighted vertex cover needs different reasoning. It does not say every returned cover has exactly twice the optimal size. The simple repeated-filter implementation above can take O(m²) time; the approximation-quality proof does not magically establish a fast implementation bound.

**Memory tip:** a heuristic is a useful guess; an approximation comes with a proved limit on how bad its answer can be.

## 18. Solve the lecture's three practice questions

### Question 1: bubble-sort comparisons for [2,1,3,4,5]?

<details>
<summary>Answer with the stopping-rule explanation</summary>

Pass 1 makes four comparisons and one swap, yielding `[1,2,3,4,5]`. Pass 2 still runs to establish no swaps, making three more comparisons. Total = **7 comparisons and 1 swap** for the lecture implementation.

```python
print(bubble_sort_count([2,1,3,4,5])) # ([1,2,3,4,5], 7, 1)
```

The answer is not 4 merely because the data becomes sorted after pass 1. A different bubble-sort variant could have a different count; use the actual code.

</details>

### Question 2: true or false, n² = O(n log n)?

<details>
<summary>Answer</summary>

**False.** The ratio `n²/(n log n) = n/log n` grows without bound. No constant c makes n²≤c·n log n for all sufficiently large n. The reverse upper-bound statement, n log n = O(n²), is true.

</details>

### Question 3: BFS and DFS from vertex 2?

<details>
<summary>Answer with orders, levels and a trace</summary>

With increasing neighbor order on the seven-node lecture graph:

```python
b_order, levels, _ = bfs_all(graph, 2)
d_order, _ = dfs_all(graph, 2)
print(b_order) # [2,0,4,1,5,3,6]
print(d_order) # [2,0,1,3,5,4,6]
print(levels)  # {2:0, 0:1, 4:1, 1:2, 5:2, 3:3, 6:3}
```

BFS starts by enqueuing 0 then 4. Processing 0 discovers 1; processing 4 discovers 5. Processing 1 discovers 3; processing 5 discovers 6. DFS takes the branch 2→0→1→3→5→4, backtracks, then visits 6.

</details>

## 19. Extra coding practice

### A. Find the early-stop bug

Why is stopping after the first comparison that makes no swap incorrect? Use `[1,3,2]` to illustrate it.

<details>
<summary>Solution</summary>

The first pair 1 and 3 is already ordered, but the next pair 3 and 2 is not. A no-swap decision for one pair says nothing about the whole pass. Test the flag only after all comparisons in the pass.

```python
print(bubble_sort_count([1,3,2])) # ([1,2,3], 3, 1)
```

</details>

### B. Merge sorted lists with duplicates

Merge `[1,2,2]` and `[2,3]`, preserving duplicates. Explain the equal-key choice.

<details>
<summary>Solution</summary>

```python
print(merge([1,2,2], [2,3])) # [1,2,2,2,3]
```

The left-first `<=` choice preserves stability when records with equal keys originated in the left half earlier than the right half. Do not use a set to merge: it would remove duplicates.

</details>

### C. Compare two ways to preserve input

Sort `[4,1,3]` with bubble sort and merge sort while retaining the original list.

<details>
<summary>Solution</summary>

```python
a = [4,1,3]
b = bubble_sort(a.copy())
c = merge_sort(a)
print(a, b, c) # [4,1,3] [1,3,4] [1,3,4]
```

Bubble sort needs an explicit copy because it mutates; this merge sort already returns a new list. Both calls here consume extra list storage.

</details>

### D. Analyze a list-membership loop

What is the worst-case complexity of building unique values by checking membership in a growing list? How does a set change it?

<details>
<summary>Solution</summary>

```python
def unique_in_order(values):
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result

print(unique_in_order([3,1,3,2])) # [3,1,2]
```

For n distinct values, membership checks scan lengths 0,1,...,n−1, totaling Θ(n²). A separate seen set makes the processing expected O(n) while the result list preserves input order, at the cost of O(n) extra storage.

</details>

### E. Recover the shortest unweighted path from 2 to 6

Use the lecture graph. Give the path and number of hops.

<details>
<summary>Solution</summary>

```python
_, levels, parents = bfs_all(graph, 2)
print(reconstruct_path(parents, 6)) # [2,4,5,6]
print(levels[6])                   # 3
```

The expansion order includes nodes outside this path. Follow parent links rather than returning the expansion list.

</details>

### F. Check a proposed vertex cover

Write a function verifying that every edge touches a supplied node set. Does passing this check prove minimum size?

<details>
<summary>Solution</summary>

```python
def is_vertex_cover(edges, cover):
    return all(u in cover or v in cover for u,v in edges)

edges = [(0,1), (1,2), (2,3)]
print(is_vertex_cover(edges, {1,2}))   # True
print(is_vertex_cover(edges, {0,1,2,3})) # True
print(is_vertex_cover(edges, {0,2}))   # True
print(is_vertex_cover(edges, {1}))     # False
```

Validity does not establish minimum size. Multiple optimal covers can exist; both {1,2} and {0,2} have size 2 here.

</details>

## 20. MCQs and output questions

Choose one option per question. When counts depend on implementation, use the lecture bubble sort and the functions in this guide.

| # | Question | Options |
|---|---|---|
| 1 | Bubble-sort output after one pass on `[5,1,4,2,8]`? | A `[1,4,2,5,8]`; B `[1,2,4,5,8]`; C `[5,1,4,2,8]`; D `[1,5,4,2,8]` |
| 2 | Total comparisons on that input with early stopping? | A 4; B 7; C 9; D 10 |
| 3 | Total swaps on that input? | A 3; B 4; C 9; D 10 |
| 4 | Worst-case comparisons for n=10? | A 10; B 45; C 90; D 100 |
| 5 | Sorted n-element input, n≥2: lecture bubble-sort time? | A Θ(1); B Θ(log n); C Θ(n); D Θ(n²) |
| 6 | Removing the early-stop flag does what to sorted-input comparisons? | A makes them Θ(n²); B removes all comparisons; C makes them Θ(log n); D changes nothing |
| 7 | Why use `>` rather than `>=` in bubble sort? | A prevents all swaps; B avoids swapping equals and preserves stability; C makes worst time linear; D saves Θ(n) storage |
| 8 | Big-O means? | A worst case by definition; B asymptotic upper bound; C exact seconds; D lower bound |
| 9 | `3n²+5n+2` has tight growth? | A Θ(n); B Θ(n log n); C Θ(n²); D Θ(n³) |
| 10 | Which is true? | A 3n²=o(n²); B n=o(n²); C n²=O(n); D n²=Θ(n log n) |
| 11 | Best/average/worst refers to? | A types of asymptotic bound; B input situations/probability assumptions; C programming languages; D memory addresses |
| 12 | Under the RAM assumptions, fixed-word comparison costs? | A O(1); B O(n); C O(n²); D O(log n) |
| 13 | Copying a k-element Python list slice uses? | A O(1) time/space; B Θ(k) time and extra storage; C Θ(log k) time; D no copy |
| 14 | Nested `range(n)` and `range(i)` update count? | A n; B n² exactly; C n(n−1)/2; D log n |
| 15 | Repeated halving until n≤1 has? | A Θ(n); B Θ(n²); C Θ(log n); D Θ(2ⁿ) |
| 16 | Merge sort's recursion base case should handle? | A only length 1; B length≤1; C only length 2; D only empty input |
| 17 | Merging sorted lists of lengths a,b including output costs? | A Θ(a+b); B Θ(ab); C Θ(log(a+b)); D Θ(1) |
| 18 | Merge-sort recurrence is? | A T(n)=T(n−1)+1; B T(n)=2T(n/2)+Θ(n); C T(n)=T(n/2)+1; D T(n)=n²T(n−1) |
| 19 | Standard merge sort shown has worst time and peak auxiliary space? | A Θ(n²),Θ(1); B Θ(n log n),Θ(n); C Θ(log n),Θ(n); D Θ(n log n),Θ(n log n) |
| 20 | Choosing the left entry on equal merge keys supports? | A stability; B removing duplicates; C eliminating recursion; D constant storage |
| 21 | Adjacency-list storage for n nodes,m edges? | A Θ(n²); B Θ(n+m); C Θ(m²); D Θ(log n) |
| 22 | BFS uses what, and minimizes what on unweighted graphs? | A stack,cost; B queue,hops; C heap,node IDs; D recursion,degrees |
| 23 | DFS from 0 in the lecture graph? | A `[0,1,2,3,4,5,6]`; B `[0,1,3,5,4,2,6]`; C `[0,2,4,5,6,1,3]`; D `[0,6,5,4,3,2,1]` |
| 24 | Dijkstra finalizes the lecture nodes in which order? | A A,B,C,D,E; B A,C,B,D,E; C A,C,E,B,D; D E,D,C,B,A |
| 25 | Minimum A→E cost in the printed weighted graph? | A 8; B 10; C 12; D 14 |
| 26 | Standard Dijkstra requires? | A strictly positive integers; B nonnegative weights; C unweighted graphs only; D no cycles |
| 27 | A minimum vertex cover consists of? | A edges covering vertices; B vertices touching every edge; C all shortest paths; D edge weights |
| 28 | A 2-approximation guarantees? | A exactly twice optimum; B at most twice optimum objective for minimization; C optimum with probability 1/2; D half the optimum |
| 29 | Nearest-neighbor TSP under arbitrary distances? | A always optimal; B heuristic without general optimality guarantee; C same as BFS; D requires negative edges |
| 30 | Number of symmetric tours after fixing the start, n≥3? | A n²; B 2ⁿ; C (n−1)!/2; D n!² |

<details>
<summary>Answers with explanations</summary>

1. **A** — adjacent swaps move 5 past 1,4,2; 8 remains last.
2. **C** — passes make 4+3+2 comparisons.
3. **B** — three swaps in pass 1, one in pass 2.
4. **B** — 10×9/2=45.
5. **C** — one complete no-swap pass.
6. **A** — all shrinking passes still execute.
7. **B** — equal keys retain their relative order.
8. **B** — a ceiling on growth; cases are separate.
9. **C** — quadratic term dominates.
10. **B** — n/n² tends to zero.
11. **B** — they identify inputs or expected work over a distribution.
12. **A** — fixed-size words are the model's assumption.
13. **B** — list slicing copies references into new storage.
14. **C** — 0+1+...+(n−1).
15. **C** — logarithmically many halvings.
16. **B** — both singleton and empty inputs must stop.
17. **A** — each element must reach the output.
18. **B** — two half-size calls and linear merging work.
19. **B** — log n levels of n work; peak storage is linear.
20. **A** — earlier equal-key records stay first.
21. **B** — node lists plus edge entries.
22. **B** — FIFO frontier explores distance layers.
23. **B** — smallest unvisited neighbor first, with backtracking.
24. **B** — settle tentative costs 0,2,3,8,10.
25. **B** — A→C→B→D→E costs 2+1+5+2.
26. **B** — zero is allowed; negative edges break the standard guarantee.
27. **B** — every edge must have an endpoint in the set.
28. **B** — the factor is an upper quality bound, not an equality.
29. **B** — local choices can produce a costly tour.
30. **C** — eliminate rotations and reverse duplicates under symmetry.

</details>

## 21. Last revision: what students often miss

- The lecture's `[2,1,3,4,5]` needs **7 comparisons**, not 4, under its exact stopping rule.
- `swapped` resets once per pass; early stopping happens after the entire pass.
- Sorted output does not imply zero comparisons. Swaps and comparisons are different counts.
- In-place and stable are independent properties; learn each definition.
- Bubble-sort best time depends on the no-swap optimization.
- O is not synonymous with worst case; Θ is stronger than a loose O bound.
- Average-case claims require a distribution, not merely the word “random.”
- Python list slicing copies; a NumPy basic slice usually shares data.
- `pop(0)`, membership in a list, and long-string comparison hide costs inside short code.
- Recursive calls use stack storage; merge-sort peak memory differs from allocation traffic.
- Merge sort needs a length≤1 base case, two advancing pointers and remainder copying.
- BFS/DFS output order is not automatically a valid path; use parent links.
- Week 7's lecture graph has **7 nodes and 8 edges**, and differs from Week 6's graph.
- Node IDs are labels, not distances. Dijkstra prioritizes tentative costs.
- A stale heap entry should not be expanded again.
- Vertex cover selects vertices; its factor-2 guarantee does not prove exact optimality.
- A candidate-count formula does not include the cost of constructing or scoring each candidate.

**Memory sheet:** bubble = adjacent swaps and a shrinking suffix; merge = halve, sort, combine; O/Ω/Θ = ceiling/floor/both; BFS = queue and layers; DFS = stack and branches; Dijkstra = smallest nonnegative accumulated cost.

Suggested revision: first trace the two lecture sorting inputs by hand. Next write bubble sort and merge from memory, checking empty input and duplicates. Then answer the three lecture exercises and MCQs without opening answers. Finally explain one complexity bound aloud, naming its input-size variable and cost assumptions.

## 22. Sources and scope notes

Primary materials:

- `Lectures/Week 7/Algorithms_Complexity_Lecture-2.pdf`
- `Lectures/Week 7/Algorithms_Complexity_Lecture-2_annotated.pdf`

Important printed references: bubble-sort code/counts on slide 7 (physical page 23), RAM operation count on slide 16 (page 32), merge-sort tree on slide 18 (page 34), graph on slide 19 (page 35), weighted example on slide 22 (page 38), optional methods on slide 23 (page 39), and practice on slide 24 (page 40).

The annotated PDF's handwritten additions were consulted where relevant, including the shortest-path page. To keep one reproducible numerical example, these notes follow the printed Dijkstra edge weights and table. Inversions, Python integer/append caveats, allocation-traffic distinctions and executable optional examples are supporting explanations beyond the slide text.

No separate Week 7 assignment is present in the supplied Week 7 folder. Graph-search implementations also support Assignment 2, already discussed in the Week 6 guide. Heapsort and A* are covered there; they are not added here as new Week 7 lecture topics. The notes explain the supplied content and do not predict which topics will appear in the exam.
