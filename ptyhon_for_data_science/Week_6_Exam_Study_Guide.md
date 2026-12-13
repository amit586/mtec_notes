# Week 6: Graphs, search, sorting and complexity

Beginner-friendly MTech exam notes with worked examples, complete small implementations, coding practice, MCQs and memory tips.

## 1. How to use these notes

The Week 6 lecture notebooks introduce graph representations, graph types, BFS, heapsort, time/space complexity, algorithm categories and simulated annealing. The post-lecture notebook mainly demonstrates reading and drawing graphs; several algorithm topics appear only as headings. These notes fill in those explanations.

Assignment 2 supplies related **extensions**: DFS and Dijkstra in class, and A* with Jaccard-based social-network weights at home. Study them after the lecture foundations. Their presence here reflects the supplied assignments, rather than a claim that all were taught during Week 6.

| Study order | What to learn | What you should be able to do |
|---|---|---|
| First | Nodes, edges, direction, representations | Turn a small picture or file into a graph |
| Second | BFS, DFS, parents, visited nodes | Trace execution and reconstruct a path |
| Third | Heaps and heapsort | Explain the heap property and write a sort |
| Fourth | Complexity | State bounds with the right assumptions |
| Fifth | Dijkstra and A* extensions | Distinguish shortest hops from cheapest cost |
| Last | Simulated annealing and practice | Explain probabilistic choices and solve output questions |

Run examples from top to bottom in a fresh notebook. The file-loading examples assume the working directory is `Lectures/Week 6`. Hide the output comments first and predict the result.

## 2. A graph is a model of relationships

A **node**, also called a vertex, represents an object. An **edge** represents a relationship between two objects. A road graph has intersections as nodes and road segments as edges. A friendship graph has people as nodes and friendships as edges.

We write `G = (V, E)`, where V is the node set and E is the edge set. In complexity expressions below, `V` and `E` also mean their counts when context is clear.

```text
0 ---- 1 ---- 3 ---- 5
|            |
2 -----------4
```

We will use this undirected graph for BFS and DFS:

```python
graph = {
    0: [1, 2],
    1: [0, 3],
    2: [0, 4],
    3: [1, 4, 5],
    4: [2, 3],
    5: [3],
}
print(len(graph))  # 6 nodes
print(sum(len(neighbors) for neighbors in graph.values()) // 2) # 6 edges
```

The picture and dictionary describe the same edges. An undirected edge appears in two neighbor lists, so dividing the total list lengths by two gives the edge count for this loop-free graph.

The **degree** of a node is the number of incident edges. Node 3 has degree 3. For a loop-free undirected graph, the sum of all degrees is `2E`: every edge contributes at both ends. Directed graphs have separate in-degree and out-degree; each of their sums is E.

**Memory tip:** nodes are things; edges are connections; weights are connection costs.

## 3. Graph types and properties

| Term | Plain meaning | Small example / exam detail |
|---|---|---|
| Undirected | Connection works both ways | A friendship between A and B |
| Directed | Each edge has an orientation | A follows B; B need not follow A |
| Weighted | Edges carry costs | Road length 3.5 km |
| Unweighted | Edges are treated equally | Count the number of friendships in a referral chain |
| Path | A sequence of linked nodes, with no repeated vertices in a simple path | `[0,1,3,5]` has 3 edges |
| Cycle | A route returns to its start without repeating other vertices | `0 → 1 → 3 → 4 → 2 → 0` |
| Acyclic | No cycle | A tree; a directed acyclic graph (DAG) |
| Connected | Every pair is reachable in an undirected graph | One piece rather than separate islands |
| Component | A maximal connected group | A separate road network with no link to the rest |
| Clique | Every pair in the selected group is connected | A 3-node clique is a triangle |
| Sparse | Relatively few of the possible edges exist | A chain has only V−1 edges |
| Dense | A large fraction of possible edges exists | A graph close to complete |

A tree is connected and acyclic; a tree with V nodes has V−1 edges. A forest is an acyclic undirected graph that may have multiple components. A DAG need not be connected. Direction and cyclicity are separate properties: an undirected graph can have cycles too.

A simple undirected graph without self-loops has at most `V(V−1)/2` edges. A simple directed graph without self-loops has at most `V(V−1)` edges. A k-node clique contains `k(k−1)/2` undirected edges.

For directed graphs, distinguish **strong connectivity** (both directions are reachable following arrows) from **weak connectivity** (connected after ignoring direction). The road assignment uses an undirected graph and ordinary connected components.

**Often missed:** `0→1` and `1→0` form a directed two-edge cycle. In a simple undirected graph, walking across one edge and straight back is not considered a simple cycle.

## 4. Adjacency matrix versus adjacency list

Consider the undirected edges `(0,1)` and `(1,2)`:

```text
Matrix:              List:
     0 1 2           0: [1]
0    0 1 0           1: [0, 2]
1    1 0 1           2: [1]
2    0 1 0
```

`matrix[u][v] = 1` means an edge from u to v. A weighted matrix can store a cost instead. If zero-weight edges are valid, zero cannot also unambiguously mean “no edge”; use a separate mask or a suitable sentinel.

| Operation / storage | Adjacency matrix | Adjacency list |
|---|---|---|
| Space | Θ(V²) | Θ(V+E) |
| Check whether u connects to v | O(1) | O(degree(u)) for a list; average O(1) for a set |
| Iterate neighbors of u | O(V), scan the row | O(degree(u)) |
| BFS/DFS over the reachable graph | O(V²) worst case | O(V+E) with ordinary constant-time bookkeeping |
| Typical preference | Dense graphs; many edge checks | Sparse graphs; frequent neighbor traversal |

Lists for an undirected graph store each edge twice; this constant factor does not change the asymptotic bound. A label-to-position mapping is needed if matrix nodes are strings or noncontiguous IDs.

### Read the supplied small adjacency-list file

Each line represents a source node by line number. A blank line means that node has no outgoing neighbors; it must not disappear.

```python
from pathlib import Path

lines = Path("graph_small_adj_list.txt").read_text().splitlines()
adj = {u: [int(v) for v in line.split()] for u, line in enumerate(lines)}
print(adj)
# {0: [1, 3], 1: [2, 3], 2: [], 3: [2], 4: [1], 5: [2, 4]}
print(sum(map(len, adj.values()))) # 8 directed edges
```

Use `.split()` to handle repeated spaces and blank lines. `.split(' ')` can produce empty tokens. Here, the file describes outgoing neighbors; do not add reverse edges unless the graph is meant to be undirected.

### Read the supplied matrix and preserve every node

```python
import numpy as np
import networkx as nx

matrix = np.loadtxt("graph_small_adj_matrix.txt", dtype=int)
G = nx.DiGraph()
G.add_nodes_from(range(matrix.shape[0]))
rows, cols = np.nonzero(matrix)
G.add_edges_from(zip(rows.tolist(), cols.tolist()))
print(matrix.shape)       # (6, 6)
print(G.number_of_edges())# 16 directed edges
print(np.array_equal(matrix, matrix.T)) # True
```

The supplied matrix is symmetric. Its ones correspond to **8 undirected edges**, or **16 directed arcs** if loaded into a `DiGraph` as in the notebook. The supplied adjacency-list file is a different graph; do not assume two formats in the folder encode identical connections.

Adding all nodes first preserves isolated vertices. The notebook's matrix loader adds only edge endpoints, which would lose isolated nodes in a different dataset.

## 5. Hypergraphs: one relationship can involve several nodes

An ordinary edge connects two nodes. A **hyperedge** can connect a whole set, such as the people in one group chat: `{0,2,4,5}`.

```python
from itertools import combinations

hyperedge = [0, 2, 4, 5]
pairs = list(combinations(hyperedge, 2))
print(pairs) # [(0,2), (0,4), (0,5), (2,4), (2,5), (4,5)]
```

The lecture draws a hypergraph by connecting every pair within each hyperedge. This **clique expansion** creates an ordinary graph for visualization. A k-node hyperedge contributes up to `k(k−1)/2` pairs.

```python
from pathlib import Path
from itertools import combinations
import networkx as nx

hyperedges = [list(map(int, line.split()))
              for line in Path("graph_small_hyprgraph.txt").read_text().splitlines()]
expanded = nx.Graph()
for edge in hyperedges:
    expanded.add_nodes_from(edge)
    expanded.add_edges_from(combinations(edge, 2))
print(len(hyperedges))             # 8 hyperedges
print(expanded.number_of_nodes()) # 6
print(expanded.number_of_edges()) # 13 unique pairwise edges
```

Repeated pairs merge in a simple `Graph`. The expanded graph loses which original hyperedge generated a connection. For example, a single `{A,B,C}` hyperedge and three separate pairwise hyperedges can have the same clique expansion. Keep the original hyperedge sets when that information matters.

The notebook reads hypergraph labels as strings, whereas its other loaders use integers. `'2'` and `2` are different nodes in Python. Convert consistently before combining graph data.

## 6. NetworkX basics and graph visualization

```python
import networkx as nx

G = nx.Graph()       # undirected
D = nx.DiGraph()     # directed
G.add_nodes_from(["A", "B", "C", "isolated"])
G.add_weighted_edges_from([("A", "B", 3), ("B", "C", 2)])
print(G.number_of_nodes(), G.number_of_edges()) # 4 2
print(sorted(G.neighbors("B")))                # ['A', 'C']
print(G["A"]["B"]["weight"])                  # 3
print(G.degree("B"))                           # 2
```

Graph storage and drawing are permitted in the supplied assignments. Search functions must be implemented yourself; library search functions are for verification.

```python
components = list(nx.connected_components(G))
largest_nodes = max(components, key=len)
largest = G.subgraph(largest_nodes).copy()
print(largest.number_of_nodes()) # 3
```

This requires a nonempty undirected graph. Check that the source and destination are still present after selecting a component. `.copy()` gives an independent graph rather than relying on a subgraph view.

For drawing, compute a layout once and reuse it so the BFS and DFS pictures are comparable. Node coordinates in a drawing do not determine edge cost unless explicitly defined that way.

```python
import matplotlib.pyplot as plt

pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos=pos, with_labels=True)
nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, "weight"))
plt.show()
```

In the post-lecture helper, a layout is calculated but never passed to `nx.draw`. Pass `pos=pos` to use it. Use the boolean `True` for `with_labels`, rather than the string `"true"`. To highlight a path, its edges are `list(zip(path, path[1:]))`.

## 7. Search foundations: frontier, visited and parent

A search explores the graph starting at a source.

- The **frontier** contains nodes waiting for consideration.
- A **visited/discovered set** prevents repeated exploration around cycles.
- A **parent map** records how each node was reached.
- The **expansion order** records which nodes were processed, in sequence.

Expansion order is not the returned path. A search may explore many branches before finding its destination. The path is recovered by walking backwards through the parent map.

```python
def reconstruct_path(parent, goal):
    if goal not in parent:
        return []
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]

parent = {0: None, 1: 0, 3: 1, 5: 3}
print(reconstruct_path(parent, 5)) # [0, 1, 3, 5]
```

Append while moving backwards, then reverse once. Repeatedly inserting at the front of a Python list can make reconstruction quadratic in the path length.

For `[0,1,3,5]`, there are four nodes and **three hops**: `len(path)-1`. For an unreachable goal, do not call the empty path's `−1` a valid distance. If source equals goal, the path is `[source]` with zero hops.

Here we count a node once when it is accepted for processing, including the goal before the goal check. Stale heap entries and skipped duplicate stack entries do not count. A different stopping/counting convention can change expansion counts without changing the path; match the question's convention.

## 8. BFS: explore by layers with a queue

Breadth-first search explores distance 0, then distance 1, then distance 2, and so on. It uses a FIFO queue: **first in, first out**.

On the section 2 graph, searching from 0 to 5:

| Processed node | Queue afterwards | New discoveries |
|---|---|---|
| 0 | `[1,2]` | 1 and 2, both with parent 0 |
| 1 | `[2,3]` | 3, parent 1 |
| 2 | `[3,4]` | 4, parent 2 |
| 3 | `[4,5]` | 5, parent 3 |
| 4 | `[5]` | None |
| 5 | Stop | Goal reached |

Path = `[0,1,3,5]`. Expansion order = `[0,1,2,3,4,5]`. These lists have different purposes.

```python
from collections import deque

def bfs(graph, start, goal):
    if start not in graph or goal not in graph:
        return [], []
    queue = deque([start])
    parent = {start: None} # also acts as the discovered set
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        if u == goal:
            return reconstruct_path(parent, goal), order
        for v in sorted(graph[u]):
            if v not in parent:
                parent[v] = u # mark when enqueued, not when removed
                queue.append(v)
    return [], order

graph = {0:[1,2], 1:[0,3], 2:[0,4], 3:[1,4,5], 4:[2,3], 5:[3]}
path, order = bfs(graph, 0, 5)
print(path, order) # [0,1,3,5] [0,1,2,3,4,5]
```

Marking a node when it enters the queue prevents several parents from queuing it repeatedly. `deque.popleft()` is appropriate; repeatedly doing `list.pop(0)` shifts elements and can spoil the expected efficiency.

BFS guarantees a minimum-hop path for unweighted graphs, or minimum cost when all edge costs are the same positive value. It does **not** generally minimize arbitrary edge weights.

**Memory tip:** BFS = breadth = layers = queue = shortest hops.

With adjacency lists and neighbors already ordered, a complete BFS is O(V+E) time and O(V) auxiliary space. Sorting neighbors during each run adds sorting work; pre-sort once if deterministic order is needed for repeated searches.

## 9. DFS: follow a branch with a stack

Depth-first search goes as far as it can along a branch, then tries alternatives. It uses a LIFO stack: **last in, first out**. A recursive implementation uses the call stack; the take-home explicitly asks for an iterative stack.

```python
def dfs(graph, start, goal):
    if start not in graph or goal not in graph:
        return [], []
    stack = [(start, None)]
    parent = {}
    order = []
    while stack:
        u, predecessor = stack.pop()
        if u in parent:
            continue
        parent[u] = predecessor # accept this node when popped
        order.append(u)
        if u == goal:
            return reconstruct_path(parent, goal), order
        for v in sorted(graph[u], reverse=True):
            if v not in parent:
                stack.append((v, u))
    return [], order

graph = {0:[1,2], 1:[0,3], 2:[0,4], 3:[1,4,5], 4:[2,3], 5:[3]}
path, order = dfs(graph, 0, 5)
print(path)  # [0,1,3,5]
print(order) # [0,1,3,4,2,5]
```

To visit the smallest neighbor first, push neighbors in **descending** order. The smallest then sits on top. This implementation carries a candidate predecessor in each stack item and fixes the parent when the node is accepted. Duplicate candidates are skipped when popped.

**Often missed:** eagerly marking every neighbor when pushing all of them can produce a different DFS tree from recursive “smallest unvisited neighbor first” behavior. Parent assignment, stack order and marking time must work together.

DFS finds a path if one exists in the explored finite graph, but does not guarantee a minimum-hop or minimum-cost path. A lucky example can give the same result as BFS; that does not establish a guarantee.

**Memory tip:** DFS = depth = branch = stack; reverse the push order.

The standard traversal time is O(V+E) with adjacency lists, before neighbor-sorting overhead. Recursive DFS or an iterator-frame stack can use O(V) auxiliary space. The simple candidate-stack implementation above can hold O(E) pending entries in the worst case, so its auxiliary-space bound is O(V+E). Do not quote O(V) for every implementation without checking the stack contents.

## 10. Heaps and heapsort

A **min-heap** keeps a smallest item at the root. Its parent is no larger than its children. A max-heap reverses the comparison. A heap is only partially ordered: it is not a sorted list.

In a zero-indexed array heap, the children of position i are `2*i+1` and `2*i+2`; the parent of a non-root item is `(i-1)//2`.

```python
import heapq

h = [7, 2, 9, 1]
heapq.heapify(h)       # changes h in place; linear-time construction
print(h[0])           # 1
heapq.heappush(h, 3)
print(heapq.heappop(h))# 1: removes the smallest
print(heapq.heappop(h))# 2
```

Min lookup is O(1). Push/pop are O(log n). Building a heap with `heapify` is O(n), rather than the O(n log n) upper bound for repeated insertion. Do not assume the internal array order beyond the heap property.

### A short heapsort using an extra heap

```python
import heapq

def heap_sort_copy(values):
    heap = list(values)
    heapq.heapify(heap)
    return [heapq.heappop(heap) for _ in range(len(heap))]

print(heap_sort_copy([4, 1, 3, 2])) # [1,2,3,4]
```

This version uses O(n) additional storage. It is helpful for learning, but does not have the O(1) auxiliary space of textbook in-place heapsort.

### In-place heapsort: max-heap gives ascending output

Build a max-heap, swap its largest root into the last position, then restore the heap in the remaining prefix. Repeat. The sorted suffix grows from the right.

```python
def heap_sort_inplace(a):
    def sift_down(root, size):
        while 2 * root + 1 < size:
            child = 2 * root + 1
            if child + 1 < size and a[child + 1] > a[child]:
                child += 1
            if a[root] >= a[child]:
                break
            a[root], a[child] = a[child], a[root]
            root = child

    n = len(a)
    for root in range(n // 2 - 1, -1, -1):
        sift_down(root, n)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(0, end)
    return a

a = [4, 1, 3, 2]
print(heap_sort_inplace(a)) # [1,2,3,4]
```

This iterative implementation uses O(1) auxiliary space. Its worst-case time is Θ(n log n), and it is generally not stable: records with equal keys can change relative order. The usual exam summary gives O(n log n) across cases; tighter best-case behavior depends on the implementation and input assumptions, including duplicate keys.

**Memory tip:** a min-heap removes smallest first; in-place ascending heapsort uses a max-heap to put largest last.

The title mentions sorting/searching, but the lecture outline specifically names heapsort and BFS. Linear search, O(n), and binary search on sorted random-access data, O(log n), are useful supporting comparisons. Do not confuse binary search with BFS; binary search repeatedly halves a sorted search interval.

## 11. Complexity: bounds, cases and space

Complexity describes growth as the input gets larger. It does not give the exact seconds on your laptop.

| Notation | Meaning | Example |
|---|---|---|
| O(g(n)) | An eventual upper bound, up to a constant | `3n+2` is O(n), also O(n²) |
| Ω(g(n)) | An eventual lower bound, up to a constant | `3n+2` is Ω(n) |
| Θ(g(n)) | Matching upper and lower growth bounds | `3n+2` is Θ(n) |
| o(g(n)) | Strictly slower asymptotic growth | n is o(n²) |
| ω(g(n)) | Strictly faster asymptotic growth | n² is ω(n) |

Big-O is **not the definition of worst case**. You can give a Big-O bound for best, average or worst case. The case describes which inputs you consider; the notation describes the bound.

The lecture heading contains lowercase `omega`. Learn both uppercase Ω and lowercase ω; their meanings differ. Also learn Θ even though the outline writes `theta` informally.

### Read loops rather than counting lines

```python
def visits(n):
    count = 0
    for i in range(n):
        for j in range(i):
            count += 1
    return count

print(visits(4)) # 6 = 0+1+2+3
```

The count is `n(n−1)/2`, hence Θ(n²). It does not become linear merely because the inner loop sometimes runs a small number of times.

```python
def doubling_steps(n):
    steps, value = 0, 1
    while value < n:
        value *= 2
        steps += 1
    return steps

print(doubling_steps(16)) # 4
```

Repeated doubling or halving leads to logarithmic counts. Two consecutive n-step loops give Θ(n), not Θ(n²). Nested independent n-step loops give Θ(n²). An outer n-step loop with an inner doubling loop often gives Θ(n log n).

### Best, average and worst case

For linear search of a list, a first-position match is Θ(1), a last-position match or absence is Θ(n). Under a uniform successful-position assumption, the expected comparisons are `(n+1)/2`, also Θ(n). State the probability assumption before claiming an average case.

For early-stopping graph search, runtime depends on reachability, neighbor order and destination position. O(V+E) is a full-traversal bound, not a promise that every call visits the entire graph.

### Time–space tradeoffs

Auxiliary space is temporary working memory, separate from input storage. Total space includes both. For BFS, graph storage is O(V+E) as lists, plus O(V) for queue/parents. As a matrix, input storage is already O(V²).

A set for visited nodes uses memory to make membership checks fast on average. Using a list and repeatedly checking `v in visited` can add linear membership work. Precomputing sorted adjacency lists uses storage/time once to avoid sorting on every traversal.

**Memory tip:** first ask “what is the input size?” Graph algorithms often need both V and E, not a mysterious single n.

## 12. Dijkstra extension: cheapest accumulated cost

Use Dijkstra when edge weights are **nonnegative**. It uses a min-priority queue ordered by the best known cost from the source, called `dist` or g.

Consider `A—B` cost 10, `A—C` cost 1, and `C—B` cost 1. BFS can choose the one-hop path A→B. Dijkstra chooses A→C→B, cost 2. Fewest edges and least total cost are different objectives.

**Relaxation** means checking whether a new route improves a distance: `candidate = dist[u] + weight(u,v)`. If candidate is smaller than dist[v], update both the distance and parent.

```python
import heapq
import math

def dijkstra(graph, start, goal):
    # graph[u] maps neighbor -> nonnegative weight
    if start not in graph or goal not in graph:
        return [], math.inf, 0
    if any(w < 0 for neighbors in graph.values() for w in neighbors.values()):
        raise ValueError("Dijkstra requires nonnegative weights")
    dist = {start: 0}
    parent = {start: None}
    heap = [(0, start)]
    closed = set()
    expanded = 0
    while heap:
        cost, u = heapq.heappop(heap)
        if u in closed or cost != dist.get(u, math.inf):
            continue
        closed.add(u)
        expanded += 1
        if u == goal:
            return reconstruct_path(parent, goal), cost, expanded
        for v in sorted(graph[u]):
            candidate = cost + graph[u][v]
            if candidate < dist.get(v, math.inf):
                dist[v] = candidate
                parent[v] = u
                heapq.heappush(heap, (candidate, v))
    return [], math.inf, expanded

weighted = {0:{1:10, 2:1}, 1:{0:10, 2:1}, 2:{0:1, 1:1}}
print(dijkstra(weighted, 0, 1)) # ([0,2,1], 2, 3)
```

Stop when the destination is accepted from the heap, not when it is first discovered. The first discovered route might be expensive.

Python heaps do not directly lower an existing item's key in this implementation. Push a new improved entry and skip the stale one later. Count accepted nodes rather than every raw heap pop. Tuple priorities break equal-cost ties by node ID here; the code assumes comparable integer IDs.

For simple graphs with adjacency lists and binary heaps, the common bound is O((V+E) log V). This lazy-duplicate implementation can store O(E) queue entries; a more literal bound uses log E. Input plus working storage is O(V+E). A matrix/linear-selection implementation has an O(V²) bound.

Negative edges invalidate the ordinary “settled distance is final” guarantee. Zero-weight edges are allowed. For floating-point route lengths, compare independent results with a tolerance.

The road assignment asks for nodes 100→6000, the largest connected component, total road length, path cost and expansion count. Count each undirected road segment once when totaling lengths. Node coordinates and node IDs are not edge lengths. Do not infer a geometric A* heuristic from coordinates unless its units and lower-bound property are established.

## 13. A* extension: cost so far plus estimated cost remaining

A* prioritizes `f(u) = g(u) + h(u)`:

- g is the best known cost from the source to u.
- h estimates the remaining cost from u to the goal.
- f estimates a total route cost through u.

A node with g=4 and h=3 has priority 7. Another with g=2 and h=10 has priority 12. A* examines the first sooner even though its cost so far is larger.

An **admissible** heuristic never overestimates the true remaining cost. A **consistent** heuristic satisfies `h(u) <= w(u,v) + h(v)` on every traversable edge and has h(goal)=0. Consistency supports closing nodes permanently. Admissibility by itself may require reopening a node when a better g is found.

Setting h=0 reduces A* to Dijkstra's priority rule. A large-looking heuristic is not automatically useful; it must obey the correctness assumptions. A* is not guaranteed to expand fewer nodes on every input, and it has no universal O(log V) runtime.

### A reusable implementation that permits improved nodes to reopen

```python
import heapq
import math

def extract_min(open_set):
    return heapq.heappop(open_set)

def astar_search(graph, weights, start, goal, heuristic_fn):
    # graph[u] lists neighbors; weights[(u,v)] stores directed lookup costs.
    if start not in graph or goal not in graph:
        return [], math.inf, 0
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("This implementation requires nonnegative weights")
    g = {start: 0}
    parent = {start: None}
    open_set = [(heuristic_fn(start, goal), 0, start)]
    expanded_at = {}
    expansions = 0
    while open_set:
        f, current_g, u = extract_min(open_set)
        if current_g != g.get(u, math.inf):
            continue
        if current_g >= expanded_at.get(u, math.inf):
            continue
        expanded_at[u] = current_g
        expansions += 1
        if u == goal:
            return reconstruct_path(parent, goal), current_g, expansions
        for v in sorted(graph[u]):
            new_g = current_g + weights[(u, v)]
            if new_g < g.get(v, math.inf):
                g[v] = new_g
                parent[v] = u
                heapq.heappush(open_set, (new_g + heuristic_fn(v, goal), new_g, v))
    return [], math.inf, expansions

adj = {0:[1,2], 1:[0,2], 2:[0,1]}
weights = {(u,v): w for u, neighbors in weighted.items() for v,w in neighbors.items()}
print(astar_search(adj, weights, 0, 1, lambda u,t: 0)) # ([0,2,1], 2, 3)
```

This example requires the `weighted` dictionary from section 12. The heap entries use `(f,g,node)`, matching the assignment's tie priorities. If reopening occurs, expansions can exceed the number of distinct nodes. This robust learning implementation is a variation on the supplied permanent-closed-set pseudocode; use the exact requested convention when reporting assignment counts.

## 14. Social-network assignment: Jaccard weights and heuristic

The take-home requests the Facebook graph with 4,039 nodes and 88,234 undirected edges. The benchmark pairs are `(107,1684)` and `(107,692)`. These are dataset expectations from the assignment, not results newly computed here.

For a node u, N(u) is its immediate-neighbor set. Jaccard similarity compares shared neighbors with all distinct neighbors:

`J(u,v) = |N(u) intersection N(v)| / |N(u) union N(v)|`.

```python
Nu = {1, 2, 3, 4}
Nv = {3, 4, 5, 6, 7}
J = len(Nu & Nv) / len(Nu | Nv)
print(J) # 2/7, about 0.2857
```

The denominator is 7, not 9: shared neighbors must not be counted twice. The assignment's friction weight is `1 + floor(10*(1-J))`, so this example has cost 8.

### Compute weights without premature floating-point rounding

```python
def friction_weight(neighbors_u, neighbors_v):
    common = len(neighbors_u & neighbors_v)
    union = len(neighbors_u | neighbors_v)
    if union == 0:
        raise ValueError("An actual edge should have a nonempty neighborhood union")
    # Exact integer arithmetic for floor(10*(1-common/union)).
    return 1 + (10 * (union - common)) // union

print(friction_weight({1,2,3,4}, {3,4,5,6,7})) # 8
print(friction_weight({1}, {2}))              # 11
```

The formula permits values 1 through 11. At J=0, cost is 11. At J=1, cost is 1. In a loop-free graph, adjacent nodes cannot have identical **open** neighbor sets: u belongs to N(v), but not N(u). Thus the J=1 boundary is a general set-formula example, not an attainable adjacent-pair example under that graph definition. Do not force an actual dataset to achieve both theoretical endpoints.

Store undirected lookup weights in both directions, or consistently use a canonical key like `(min(u,v), max(u,v))`. When reporting weight statistics, count original undirected edges once, not both stored directions.

### Degree from an edge array

```python
import numpy as np

edges = np.array([[0,1], [0,2], [1,2], [2,3]])
degrees = np.bincount(edges.ravel(), minlength=4)
print(degrees) # [2 2 3 1]
top3 = sorted(range(len(degrees)), key=lambda u: (-degrees[u], u))[:3]
print(top3)    # [2,0,1]: decreasing degree, increasing ID on ties
print(degrees.mean()) # 2.0 = 2E/V
```

`bincount` assumes nonnegative integer IDs; noncontiguous IDs require care about absent nodes. For Facebook's stated IDs 0…4038, use `minlength=4039`. Assert the edge count, node count and IDs after loading. Do not claim all IDs exist merely from the minimum and maximum.

### The assignment heuristic and a subtle proof issue

The prescribed heuristic is:

```python
def neighborhood_heuristic(u, goal, graph, weights):
    if u == goal:
        return 0
    if goal in graph[u]:
        return weights[(u, goal)]
    return 2
```

The value 2 for a nonadjacent node is a lower bound because any route requires at least two edges, each costing at least 1. For an adjacent node, however, “the direct edge exists” **alone** is not a proof: in an arbitrary weighted graph, a direct edge of cost 10 may have a two-edge alternative of cost 2.

For the **exact Jaccard-derived weights in this assignment**, there is extra structure. Jaccard distance `d=1−J` obeys the triangle inequality. Therefore the quantized weight `1+floor(10d)` obeys a corresponding path bound: over k edges, `floor(10*d_direct) <= sum(floor(10*d_edge)) + k−1`. Adding 1 makes the direct weight no larger than the k-edge cost. Thus a direct edge is an optimal route for adjacent endpoints under this particular formula. This is an explanatory derivation, not something to assume for arbitrary weights.

Admissibility and consistency remain different concepts. Check consistency separately before transferring a permanent-closed-set implementation to a new heuristic. For a safe general baseline, h=0 gives Dijkstra. For this assignment, retain the prescribed heuristic and verification procedure when matching required results.

Compute neighbor sets and Jaccard costs before searching. Their preprocessing cost is separate from A* search cost; it is not automatically O(E) because each set intersection/union has work to do.

## 15. Algorithm categories and simulated annealing

An **exact** algorithm finds an optimal answer under its assumptions, such as Dijkstra with nonnegative weights. A **heuristic** uses a practical rule to guide choices and may have no optimality guarantee. An **approximation algorithm** has a provable quality guarantee relative to an optimum under stated assumptions; “approximately good” alone is not such a guarantee.

The lecture also uses “analytical.” This is not one universal algorithm category with a standard definition; here it is useful to contrast a mathematically derived method with a practical rule of thumb. These labels can overlap: A* uses a heuristic yet can be exact when its conditions hold.

### Why local improvement can get stuck

Imagine minimizing a loss. Your current solution has loss 10, a nearby solution has loss 11, but crossing that uphill step could eventually lead to loss 2. A greedy rule that accepts only improvements cannot cross the first uphill step.

**Simulated annealing** sometimes accepts worse moves, particularly at a high temperature. For minimization, let `delta = new_loss - current_loss`:

- If delta≤0, accept the move.
- If delta>0, accept with probability `exp(-delta/T)` for positive temperature T.
- Gradually reduce T so the search becomes less willing to move uphill.

For delta=2, T=10 gives probability about 0.819, while T=1 gives about 0.135. Higher temperature means more exploration. The randomness must still be compared to that probability; a positive probability is not automatic acceptance.

```python
import math

def acceptance_probability(delta, temperature):
    if delta <= 0:
        return 1.0
    if temperature <= 0:
        return 0.0
    return math.exp(-delta / temperature)

print(round(acceptance_probability(2, 10), 3)) # 0.819
print(round(acceptance_probability(2, 1), 3))  # 0.135
```

### Small executable annealing example

```python
import random
import math

def anneal(seed=42, iterations=200):
    rng = random.Random(seed)
    current = 8.0
    best = current
    temperature = 5.0
    loss = lambda x: (x - 2) ** 2
    for _ in range(iterations):
        candidate = current + rng.uniform(-1, 1)
        delta = loss(candidate) - loss(current)
        if rng.random() < acceptance_probability(delta, temperature):
            current = candidate
            if loss(current) < loss(best):
                best = current
        temperature *= 0.97
    return best, loss(best)

best, best_loss = anneal()
print(round(best, 3), round(best_loss, 3)) # near x=2; a stochastic search result
```

Track the best-so-far separately: the current solution may worsen after an accepted uphill move. This convex toy objective explains mechanics; annealing's exploration is more useful on landscapes with local minima. A finite run and an arbitrary cooling schedule do not guarantee the global optimum. Too-fast cooling can freeze exploration early.

**Memory tip:** hot = adventurous, cold = cautious. For maximization, adjust the sign convention rather than copying the minimization formula blindly.

## 16. Assignment checklist and material-specific pitfalls

| Task | Required details |
|---|---|
| In-class BFS/DFS | Fixed 15-node graph from `nx.gnp_random_graph(15,0.2,seed=43)`; source 0, destination 13; return `(path, order)` |
| Road Dijkstra | Source 100, destination 6000; largest component; return `(path, cost, expanded)` |
| Take-home BFS/DFS | Benchmark pairs `(107,1684)`, `(107,692)`; return `(path, expansions)` with a count |
| Take-home A* | Jaccard friction costs; prescribed heuristic; modular `extract_min` and path reconstruction; return `(path, total_cost, expansions)` |

The in-class small graph is **not** the six-node lecture file. The functions in sections 8–9 work with adjacency dictionaries; convert NetworkX neighbors to such a dictionary or adapt the neighbor lookup. To obtain a take-home-style result, use `len(order)` instead of returning the whole order.

Common mistakes worth checking before an exam:

- Sort neighbors numerically, not as strings: `'10'` sorts before `'2'`.
- Set iteration order is not your deterministic traversal rule.
- A fixed graph seed fixes graph generation, while a layout seed fixes drawing positions; these are separate.
- Distinguish the path, path node count, hop count, weighted cost and expansion count.
- An undirected edge has two adjacency entries; count it once for E and cost summaries.
- Preserve isolated nodes when loading graphs from matrices or edge files.
- Mark BFS discoveries on enqueue; do not endlessly traverse cycles.
- Skip duplicate DFS candidates and stale priority-queue entries.
- Stop Dijkstra/A* when accepting a goal from the queue, rather than when first seeing a goal neighbor.
- Do not compare equal-priority heap tuples containing incompatible node-label types. A counter can break ties for general objects; integer IDs work for these examples.
- Be explicit about source=goal, absent nodes and disconnected goals.
- The lecture's `Heap Sort/BFS` heading names two separate algorithms; BFS is not heap-based sorting.
- File names spell hypergraph as `hyprgraph`; use the supplied spelling when opening them.
- Report numerical route costs with a tolerance when checking floating-point results.

## 17. Coding practice: try before opening solutions

### A. Shortest-hop path in a cyclic graph

For `{0:[1,2], 1:[0,3], 2:[0,3], 3:[1,2]}`, find a shortest-hop path from 0 to 3, its hop count and expansion order. Use increasing neighbor order and stop when the goal is popped.

<details>
<summary>Solution</summary>

```python
g = {0:[1,2], 1:[0,3], 2:[0,3], 3:[1,2]}
path, order = bfs(g, 0, 3)
print(path)        # [0,1,3]
print(len(path)-1) # 2
print(order)       # [0,1,2,3]
```

Node 3 is discovered from 1, so exploring 2 does not overwrite its parent.

</details>

### B. Explain a DFS output

For `{0:[1,2], 1:[0,2,3], 2:[0,1], 3:[1]}`, trace the section 9 DFS from 0 to 3. Explain why 2 is reached through 1.

<details>
<summary>Solution</summary>

```python
g = {0:[1,2], 1:[0,2,3], 2:[0,1], 3:[1]}
path, order = dfs(g, 0, 3)
print(path)  # [0,1,3]
print(order) # [0,1,2,3]
```

The candidate `(2,1)` is above the earlier `(2,0)` on the stack. It is accepted first, so parent[2]=1. The old candidate is skipped later if it is popped.

</details>

### C. Minimum hops versus minimum cost

For edges `0—1:8`, `0—2:2`, `2—1:2`, compare BFS and Dijkstra from 0 to 1.

<details>
<summary>Solution</summary>

```python
g = {0:[1,2], 1:[0,2], 2:[0,1]}
w = {0:{1:8,2:2}, 1:{0:8,2:2}, 2:{0:2,1:2}}
print(bfs(g, 0, 1)[0])        # [0,1]: 1 hop, cost 8
print(dijkstra(w, 0, 1)[:2])  # ([0,2,1], 4): 2 hops, cost 4
```

</details>

### D. Count nodes and undirected edges

For `{0:[1], 1:[0,2], 2:[1], 3:[]}`, count nodes and edges. Does isolated node 3 belong to the graph?

<details>
<summary>Solution</summary>

```python
g = {0:[1], 1:[0,2], 2:[1], 3:[]}
V = len(g)
E = sum(len(vs) for vs in g.values()) // 2
print(V, E) # 4 2
```

There are two components. Isolated nodes are still nodes.

</details>

### E. Implement a reusable path validator

Check that a returned path starts/ends correctly and every consecutive pair is an edge. Explain why validity alone does not prove optimality.

<details>
<summary>Solution</summary>

```python
def valid_path(graph, path, start, goal):
    return bool(path) and path[0] == start and path[-1] == goal and all(
        v in graph[u] for u,v in zip(path, path[1:])
    )

g = {0:[1], 1:[0,2], 2:[1]}
print(valid_path(g, [0,1,2], 0, 2)) # True
print(valid_path(g, [0,2], 0, 2))   # False
```

A valid path can be longer or more expensive than another valid path. Verify cost/hop optimality independently.

</details>

### F. Heapsort and annealing calculations

Sort `[5,1,5,-2]` using in-place heapsort. Then calculate whether a worse move with delta=3, T=2 is accepted if the uniform random draw is 0.2.

<details>
<summary>Solution</summary>

```python
print(heap_sort_inplace([5,1,5,-2])) # [-2,1,5,5]
p = acceptance_probability(3, 2)
print(round(p, 3)) # 0.223
print(0.2 < p)     # True: accept
```

Compare the random draw with the probability; do not round before making the comparison.

</details>

## 18. MCQs and output questions

Choose one option per question. Work through queues/stacks on paper when needed.

| # | Question | Options |
|---|---|---|
| 1 | A 4-node undirected clique has how many edges? | A 4; B 6; C 8; D 12 |
| 2 | Adjacency-matrix space is? | A O(V); B Θ(V²); C O(E); D O(log V) |
| 3 | An undirected graph with 7 edges has degree sum? | A 7; B 14; C 49; D depends on connectivity |
| 4 | BFS uses? | A FIFO queue; B LIFO stack; C min-heap always; D sorted array only |
| 5 | BFS guarantees a shortest path by what criterion in an unweighted graph? | A arbitrary weighted cost; B number of edges; C Euclidean length; D node ID |
| 6 | Best time to mark a BFS node discovered? | A when enqueued; B only after search ends; C never; D after every edge scan |
| 7 | To pop smallest DFS neighbor first, push neighbors in what order? | A increasing; B decreasing; C random; D insertion order always |
| 8 | `[2,4,7,9]` contains how many hops? | A 4; B 3; C 2; D 9 |
| 9 | Does DFS always find the minimum-hop path? | A yes; B no; C only if recursive; D only if iterative |
| 10 | `heapq.heapify` construction time? | A Θ(n); B Θ(n²); C Θ(log n); D Θ(1) |
| 11 | Min-heap guarantees? | A entire array sorted; B root is a smallest item; C children sorted left to right; D all leaves equal |
| 12 | In-place ascending heapsort usually builds? | A min-heap; B max-heap; C BFS queue; D adjacency matrix |
| 13 | `3n+5` is tightly bounded by? | A Θ(n); B Θ(n²); C Θ(log n); D Θ(1) |
| 14 | Big-O means? | A worst case by definition; B asymptotic upper bound; C exact runtime; D lower bound |
| 15 | n compared with n² satisfies? | A n=ω(n²); B n=Θ(n²); C n=o(n²); D none |
| 16 | Standard Dijkstra permits which weights? | A negative weights freely; B nonnegative weights; C only ones; D only integer weights |
| 17 | Dijkstra may safely stop at the goal when? | A first seeing its ID; B first discovering any route to it; C accepting its minimum-cost heap entry; D after first edge |
| 18 | A* priority is? | A h−g; B g+h; C g*h; D node degree |
| 19 | An admissible heuristic? | A never overestimates true remaining cost; B always equals it; C always overestimates; D ignores goal |
| 20 | A* with h=0 has which priority rule? | A DFS; B Dijkstra; C heapsort; D annealing |
| 21 | Jaccard for sets `{1,2,3}` and `{2,3,4}`? | A 2/6; B 2/4; C 3/4; D 1 |
| 22 | Friction weight when J=0? | A 0; B 1; C 10; D 11 |
| 23 | A 4-node hyperedge creates how many pair combinations? | A 4; B 6; C 8; D 16 |
| 24 | For a worse annealing move, raising T does what? | A decreases acceptance; B increases acceptance probability; C guarantees rejection; D guarantees optimum |
| 25 | A finite simulated annealing run guarantees a global optimum? | A always; B no; C if seeded; D if the temperature starts high |

<details>
<summary>Answer key with explanations</summary>

1. **B** — 4×3/2 = 6.
2. **B** — V rows and V columns.
3. **B** — every edge contributes two degree incidences.
4. **A** — first discovered waits ahead of later discoveries.
5. **B** — all edges have equal hop cost.
6. **A** — prevents duplicate queue insertions.
7. **B** — LIFO reverses the push order.
8. **B** — four nodes form three transitions.
9. **B** — branch order is not distance order.
10. **A** — bottom-up heap construction is linear.
11. **B** — the heap property is weaker than full sorting.
12. **B** — move the largest remaining element to the end.
13. **A** — ignore constants and lower-order terms for tight growth.
14. **B** — case selection is a separate idea.
15. **C** — n/n² tends to zero.
16. **B** — negative edges break the settled-distance guarantee.
17. **C** — a first-discovered route may not be cheapest.
18. **B** — cost so far plus estimated remaining cost.
19. **A** — h≤true remaining distance.
20. **B** — priority becomes g alone.
21. **B** — intersection size 2; union size 4.
22. **D** — 1+floor(10) = 11.
23. **B** — choose two out of four.
24. **B** — exp(−delta/T) rises as positive T rises.
25. **B** — a finite stochastic run need not find the global best.

</details>

## 19. Quick revision and a practical study plan

| Trigger in a question | What to remember |
|---|---|
| Unweighted minimum hops | BFS, queue, discovery on enqueue |
| Follow deepest branch | DFS, stack, reverse neighbor pushes |
| Nonnegative weighted minimum cost | Dijkstra, relaxation, min g |
| Estimated remaining cost | A*, min g+h, check heuristic assumptions |
| Path reconstruction | Parents backwards, reverse once |
| Graph complexity | Name V, E, representation and neighbor-ordering cost |
| Heap | Root extremum; array is not fully sorted |
| Heapsort | Build heap O(n), repeated removals O(n log n) |
| O versus Θ | Upper bound versus tight bound |
| o versus ω | Strictly slower versus strictly faster growth |
| Jaccard | Shared neighbors / distinct combined neighbors |
| Annealing | Improvements accepted; worse moves sometimes accepted |

First pass: read sections 2–11 and trace BFS/DFS without running code. Second pass: implement path reconstruction, BFS, DFS and heapsort from memory, then compare results. Third pass: study the weighted-search extensions and annealing, solve the coding tasks, and explain the wrong MCQ options.

Before submitting exam code, try a one-node graph, an unreachable goal, a cycle and two routes of different costs. Check path validity separately from optimality. State whether expansion counts include the destination. A small written trace can reveal errors faster than staring at the whole program.

## 20. Sources and scope

Course materials used:

- `Lectures/Week 6/Graphs_sorting_searching_and_traversal.ipynb`
- `Lectures/Week 6/Graphs_sorting_searching_and_traversal_post_lecture.ipynb`
- All three supplied small graph text files, with comparison to their formats
- `Assignment/DA5301W-Assignment-2/InClass/DA5301W_Assignment_2_InClass.pdf`
- `Assignment/DA5301W-Assignment-2/InClass/DA5301W_Assignment_2_InClass_Starter.ipynb`
- `Assignment/DA5301W-Assignment-2/TakeHome/DA5301W___TakeHome_Assignment.pdf`
- `Assignment/DA5301W-Assignment-2/TakeHome/DA5301W-2_takehome_starter.ipynb`

Official Python heap documentation was checked for heap invariants and construction. NetworkX traversal and A* documentation were checked for neighbor ordering and heuristic assumptions. The Jaccard triangle-inequality argument uses Sven Kosub's research paper; the quantized path-bound argument in section 14 is a derivation for the assignment formula.

Reference addresses are given as text for offline notes; prefix with `https://` when opening them:

```text
docs.python.org/3/library/heapq.html
networkx.org/documentation/stable/reference/algorithms/traversal.html
networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.shortest_paths.astar.astar_path.html
arxiv.org/abs/1612.02696
```

The medium graph files are additional practice inputs. The external road/Facebook datasets are not required for the small examples here, and no uncomputed benchmark costs or traversal counts are presented as verified results.
