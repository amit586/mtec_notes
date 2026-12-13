# Weeks 1–4: Python foundations and text processing

One beginner-friendly MTech final-exam guide with small examples, coding practice, MCQs and memory tips.

## 1. What is covered, and where it comes from

The Week 1 slides are mainly course orientation. There is no `Lectures/Week 2` folder; Week 2's tutorial PDF covers Git, environments, Jupyter and Euclid's algorithm. Week 3's two notebooks cover lists, functions, tuples, classes and small algorithms. Week 4 covers strings, regex, word counting, generators and a tokenizer example.

This guide connects those materials rather than repeating them four times. Basic types/operators/control flow are explained as foundations, including topics that are assumed rather than fully written out in the supplied notes. `lambda` and `zip` are explained because they appear in the Week 4 notebook title even though its saved cells do not develop them.

| Source period | Main material | Priority for the exam |
|---|---|---|
| Week 1 | Orientation and prerequisite Python ideas | Know how code, values and notebook execution work |
| Week 2 tutorial / Assignment 0 | Environments, Git, notebooks, GCD and leap-year logic | Understand reproducibility and write small validated functions |
| Week 3 | Containers, loops, functions, classes and vectors | Trace output/mutation and solve short coding questions |
| Week 4 | Strings, regex, counting, generators, tokenization | Clean text correctly and avoid iterator/regex traps |

The guide is self-contained: start at types and loops if you missed the classes. The HTML has clickable contents, expandable answers, diagrams and interactive loop/leap-year/slicing demonstrations. Python examples use the standard library; no model download is needed.

## 2. Values, variables and assignment

A value is an object such as an integer, string or list. A variable name refers to an object. Assignment binds a name; it does not always copy the object's contents.

```python
x = 10
y = x
x = 20
print(x,y) # 20 10
```

The assignment x=20 binds x to another integer object. It does not change the integer that y refers to. Later, lists will show why **rebinding a name** differs from **mutating an object**.

Names are case-sensitive: score and Score differ. Use meaningful names and avoid replacing built-ins such as `sum`, `list`, `str`, `dict` and `input`. The lecture uses `sum=0`; that works as a variable, but later `sum(...)` would fail until the built-in name is restored.

Python objects have types at runtime. You can rebind a name to a different type, but operations still obey the current objects' types:

```python
x = 3
x = 'three'
print(type(x).__name__) # str
# '3' + 4 raises TypeError; the string is not an integer.
```

“Dynamically typed” does not mean all combinations are valid. Python does not silently add an integer to a string.

## 3. Common types, conversion and truth values

| Type | Example | Main idea |
|---|---|---|
| int | `7` | Whole number |
| float | `2.5` | Floating-point approximation |
| bool | `True`, `False` | Logical result |
| str | `'cat'` | Immutable Unicode text |
| list | `[1,'cat']` | Mutable ordered sequence |
| tuple | `(1,'cat')` | Immutable ordered sequence |
| dict | `{'cat':2}` | Key→value mapping |
| set | `{'cat','dog'}` | Unique hashable elements |
| NoneType | `None` | Explicit absence/no returned value |

```python
print(int('12'))     # 12
print(float('2.5'))  # 2.5
print(str(12))       # '12' is printed as 12
print(int(3.9))      # 3: truncates toward zero, not rounding
print(int(-3.9))     # -3
print(bool('False')) # True: a nonempty string
```

False-like values include False, None, numeric zero and empty strings/containers. Nonempty strings are truthy even if they contain '0' or 'False'. `None` is not automatically the same as 0 or an empty list.

`input()` returns a string. Convert and validate it before numerical calculations. The examples here use direct values to keep them reproducible; you do not need interactive input just to test a function.

Floating-point arithmetic is approximate:

```python
import math
print(0.1+0.2==0.3)           # False
print(math.isclose(0.1+0.2,0.3)) # True
```

For approximate computations, use a suitable tolerance. Do not replace exact integer comparisons, such as year divisibility, with floating-point tolerances.

## 4. Operators and comparisons

```python
print(7/2)    # 3.5: true division
print(7//2)   # 3: floor division
print(-7//2)  # -4: floor, not truncation toward zero
print(7%2)    # 1: remainder
print(2**3)   # 8: exponentiation
print(2^3)    # 1: bitwise XOR, not exponentiation
```

`a=b` assigns; `a==b` compares values. `a is b` asks whether both references identify the same object; it is not a replacement for equality. Use `is None` for checking None.

```python
print(2<3<5)       # True: chained comparison
print(3 in [1,3])  # True: membership
print('cat' in {'cat':2}) # True: dictionary membership checks keys
```

Arithmetic order includes parentheses, exponentiation, multiplication/division, then addition/subtraction. For a tricky expression, add parentheses to show your intent. `-2**2` is −4, whereas `(-2)**2` is 4.

`and`, `or` and `not` work with truth values. `and`/`or` short-circuit and can return operands, not just bools:

```python
print(0 or 7)       # 7
print('cat' and 5)  # 5
print(False and 1/0) # False: right side is not evaluated
```

This is ordinary Python logic. Later NumPy arrays need elementwise logical operators for masks, as covered in Week 5.

## 5. Indentation and if/elif/else

Indentation identifies which statements belong to a block. Colons begin blocks after constructs such as if, for, while and def. Prefer consistent four-space indentation.

```python
mark = 72
if mark>=80:
    grade='A'
elif mark>=60:
    grade='B'
else:
    grade='C'
print(grade) # B
```

Only the first true branch in this chain runs. Two separate if statements are different: both can run. Put narrow/high-priority conditions before broad ones when necessary.

Avoid `if x==1 or 2`: Python reads `(x==1) or 2`, which is always truthy. Use `x==1 or x==2`, or `x in (1,2)`.

**Memory tip:** a block is a group of steps; indentation tells Python which steps stay together.

## 6. for loops and range

A for loop takes items from an iterable one at a time. `range(start,stop,step)` produces an integer sequence with an **excluded stop**.

```python
print(list(range(5)))       # [0,1,2,3,4]
print(list(range(2,8,2)))   # [2,4,6]
print(list(range(5,0,-2)))  # [5,3,1]

total=0
for number in range(1,4):
    total+=number
print(total) # 6
```

Initialize the accumulator before the loop. Resetting total=0 inside each iteration discards previous work. Use range directly when a loop is enough; constructing a large list(range(...)) is unnecessary.

An empty range runs no iterations. A step of zero is invalid. A negative step needs compatible start/stop direction.

```python
words=['cat','dog']
for i,word in enumerate(words):
    print(i,word)
# 0 cat
# 1 dog
```

enumerate gives index/value pairs without repeatedly indexing manually. A nested loop runs the inner loop for each outer item; trace the order carefully before predicting output.

## 7. while, break and continue

A while loop repeats while its condition is truthy. You must update something that can make the condition false, or choose an explicit break.

```python
n=3
while n>0:
    print(n)
    n-=1
# 3, then 2, then 1

kept=[]
for n in range(6):
    if n==2:
        continue
    if n==5:
        break
    kept.append(n)
print(kept) # [0,1,3,4]
```

continue skips the rest of the current iteration; break exits the nearest loop. A break in an inner loop does not automatically exit all outer loops.

The optional loop else block runs if the loop ends without break. It is useful for search failure, though the supplied notebooks do not emphasize it:

```python
for value in [2,4,6]:
    if value==5:
        print('found')
        break
else:
    print('not found') # printed
```

## 8. Assignment 0: leap years and boundary cases

A year is a leap year if divisible by 4, except centuries must be divisible by 400. That means 1900 is not a leap year, 2000 is, and 2100 is not.

```python
def is_leap_year(year):
    if type(year) is not int: # deliberately reject bool too
        raise TypeError('year must be an integer')
    if year<=0:
        raise ValueError('this example expects a positive year')
    return year%400==0 or (year%4==0 and year%100!=0)

print([is_leap_year(y) for y in [1900,2000,2100,1984,2001]])
# [False,True,False,True,False]
```

The type/positive-year checks are this guide's explicit input policy. The Gregorian divisibility rule is the assignment's core logic. `bool` is an int subclass in Python, so `isinstance(True,int)` would accept it; use your required validation convention.

Equivalent branch order: check divisible by 400 first, then 100, then 4. Checking `%4==0` and immediately returning True incorrectly accepts 1900.

**Memory tip:** “four, except hundreds, unless four hundreds.” Test the exceptions, not only obvious years.

## 9. Lists: positions, slices and nested items

Lists are ordered, mutable containers. They can hold different types; the Week 3 prose's homogeneous-list statement is misleading.

```python
items=[1,2.0,'cat',['dog','fox']]
print(len(items)) # 4: the nested list is one top-level item
print(items[0])   # 1
print(items[-1])  # ['dog','fox']
print(items[-1][0]) # dog

a=[10,20,30,40,50]
print(a[1:4]) # [20,30,40]
print(a[::2]) # [10,30,50]
print(a[::-1]) # [50,40,30,20,10]
```

Slice syntax is start:stop:step, excluding stop. An out-of-range single index raises IndexError; slice bounds are usually clipped rather than raising. Negative indices count from the end.

A slice of a Python list is a new list. For nested objects, it is still a **shallow** copy: the outer container changes, while inner objects may be shared. Week 5 contrasts this with basic NumPy slices, which usually share their data.

## 10. List methods: what changes and what returns

| Method | Action | Return value / key detail |
|---|---|---|
| append(x) | Add one item at end | None; a list x stays one nested item |
| extend(iterable) | Add each item from iterable | None |
| insert(i,x) | Insert x before position i | None; index comes first |
| remove(x) | Remove first equal value | None; ValueError if absent |
| pop(i) | Remove/return indexed item | Defaults to last item |
| sort() | Sort the existing list | None |
| reverse() | Reverse existing order | None; not sorting |
| copy() | New shallow list | A list |

```python
a=[1,2]
a.append([3,4])
print(a) # [1,2,[3,4]]
b=[1,2]
b.extend([3,4])
print(b) # [1,2,3,4]
b.insert(1,99)
print(b) # [1,99,2,3,4]
print(b.pop()) # 4

values=[3,1,2]
result=values.sort()
print(values,result) # [1,2,3] None
print(sorted([3,1,2])) # [1,2,3]: new list
```

`insert(57,3)` appends 3 to a shorter list because the index is beyond its end. It does not insert 57 at position 3. The two Week 3 notebooks use different argument orders; read the actual call.

Do not write `values=values.sort()` unless you intentionally want values to become None. Mixed int/string entries are not generally order-comparable; list validity does not guarantee sortability.

## 11. Aliasing, shallow copies and nested-list traps

```python
a=[1,2,3]
b=a
b.append(4)
print(a) # [1,2,3,4]: both names refer to the same list
print(a is b) # True

c=a.copy()
c[0]=99
print(a,c) # [1,2,3,4] [99,2,3,4]
```

`b=a` aliases; it does not copy. Assigning `b=[]` later would rebind b without changing a. Mutating b's existing list affects all references to that list.

```python
a=[[1],[2]]
b=a.copy()
b[0].append(9)
print(a) # [[1,9],[2]]: inner list was shared

bad=[[0]*2]*3
bad[0][0]=7
print(bad) # [[7,0],[7,0],[7,0]]: repeated references to one row
good=[[0]*2 for _ in range(3)]
good[0][0]=7
print(good) # [[7,0],[0,0],[0,0]]
```

Use `copy.deepcopy` when you deliberately need recursive independence of nested data. For a flat list of immutable numbers, a shallow copy is enough.

**Memory tip:** assignment shares; shallow copy separates the outer list; deep copy also copies nested contents.

## 12. Tuples, sets and choosing a container

```python
t=(1,2,3)
single=(5,)
print(type(single).__name__) # tuple: comma makes the singleton tuple
print(type((5)).__name__)    # int: parentheses alone do not

t=(1,[2,3])
t[1].append(4)
print(t) # (1,[2,3,4])
```

A tuple cannot replace its stored references, but a referenced list can still mutate. “Tuple is immutable” does not mean every object reachable through it is immutable. A tuple containing a list is unhashable and cannot serve as a dictionary key.

Sets store unique hashable elements, with no positional indexing or guaranteed iteration order:

```python
print(sorted(set([3,1,3,2]))) # [1,2,3]
A={1,2,3};B={3,4}
print(sorted(A|B)) # [1,2,3,4]: union
print(sorted(A&B)) # [3]: intersection
print(sorted(A-B)) # [1,2]: difference
print(type({}).__name__) # dict; empty set is set()
```

Use a list for ordered mutable items, a tuple for a fixed record, a dictionary for lookup by key, and a set for uniqueness/membership. A NumPy array is for later homogeneous numerical array operations; it is not a requirement that ordinary Python lists be homogeneous.

## 13. Dictionaries and frequency counting

A dictionary maps unique hashable keys to values. Modern Python dictionaries preserve insertion order, not sorted-key order.

```python
counts={'cat':2,'dog':1}
print(counts['cat']) # 2
print(counts.get('fox',0)) # 0, without inserting fox
counts['fox']=3
counts['cat']+=1
print(list(counts.items())) # [('cat',3),('dog',1),('fox',3)]
```

`d[key]` raises KeyError if absent; `d.get(key,default)` provides a fallback. Dictionary iteration visits keys by default; `.items()` gives key/value pairs. Assigning an existing key replaces its value, not a second copy of that key.

```python
words=['cat','dog','cat']
counts={}
for word in words:
    counts[word]=counts.get(word,0)+1
print(counts) # {'cat':2,'dog':1}

counts.pop('dog',None)
print(counts) # {'cat':2}
```

There is no dictionary `.remove()` method. Use `del d[key]` or `d.pop(key,default)`. Do not change a dictionary's size while iterating over that same live dictionary; iterate over a copied key list or build a new result when needed.

## 14. Functions: inputs, return values and scope

A function packages reusable steps. Parameters are names in the definition; arguments are values supplied by a call.

```python
def add(a,b=0):
    return a+b

print(add(3,4)) # 7
print(add(3))   # 3
print(add(b=4,a=3)) # 7: keyword arguments
```

return sends a value to the caller and exits that function call. print displays text but does not send that text back as a return value. Falling off a function returns None.

```python
def show_double(x):
    print(2*x)

value=show_double(3) # prints 6
print(value)        # None
```

Most names assigned inside a function are local. A function can mutate a list passed to it because the parameter refers to that object; rebinding the parameter does not rebind the caller's name.

```python
def append_item(values):
    values.append(9)
def replace_local(values):
    values=[0]

a=[1]
append_item(a)
replace_local(a)
print(a) # [1,9]
```

Functions can return tuples that you unpack: `return quotient,remainder` followed by `q,r=...`. Type annotations describe intent but do not automatically enforce runtime validation.

Errors can be handled with a specific try/except. TypeError signals an incompatible type/operation, ValueError an invalid value for a supported operation, IndexError an invalid sequence index, and KeyError a missing dictionary key. Raising an exception stops normal execution until it is caught; printing an error message alone does not stop a function.

```python
try:
    number=int('not-a-number')
except ValueError:
    print('Please supply integer text')
```

Catch the expected exception rather than hiding every possible bug with a broad except. This matters in the lecture's random-number constructor, which prints a message but can leave an incompletely initialized object.

### Mutable defaults are evaluated once

```python
def collect(value,items=None):
    if items is None:
        items=[]
    items.append(value)
    return items
print(collect(1),collect(2)) # [1] [2]
```

Using `items=[]` directly as a default would reuse one list across calls. That supporting exam trap connects functions to aliasing.

## 15. Lecture problem: multiples of 3 or 5

Sum positive integers **below** a limit that are divisible by 3 or 5. Below 10, the relevant values are 3,5,6,9, totaling 23. Below 1000, the sum is 233168.

```python
def sum_multiples(limit):
    total=0
    for value in range(limit):
        if value%3==0 or value%5==0:
            total+=value
    return total

print(sum_multiples(10),sum_multiples(1000)) # 23 233168
```

The OR condition adds each qualifying number once. Two independent additions for divisibility by 3 and by 5 would double-count multiples of 15.

An arithmetic-series solution uses inclusion–exclusion:

```python
def sum_multiples_fast(limit):
    if limit<=0:
        return 0
    def total_for(k):
        n=(limit-1)//k
        return k*n*(n+1)//2
    return total_for(3)+total_for(5)-total_for(15)

print(sum_multiples_fast(10),sum_multiples_fast(1000)) # 23 233168
```

`limit−1` enforces the excluded bound. Subtract the multiples of 15 because they were counted in both sums. This uses a constant number of arithmetic operations in a fixed-word model; arbitrarily large integer arithmetic has its own bit-cost considerations.

The notebook's saved output 2318 for the shown call `mysecondfunction(1000)` is stale/inconsistent. 2318 is the result below 100; the shown formula gives 233168 below 1000. Trust a fresh run rather than that saved output.

## 16. Euclid's GCD algorithm

The greatest common divisor is the largest positive integer dividing both numbers. Euclid repeatedly replaces `(a,b)` with `(b,a%b)` until b becomes zero.

```python
def gcd(a,b):
    a,b=abs(a),abs(b)
    while b:
        a,b=b,a%b
    return a

print(gcd(48,18))  # 6
print(gcd(270,192))# 6
print(gcd(0,7))    # 7
print(gcd(-48,18)) # 6
```

Trace for 48,18: `(48,18)→(18,12)→(12,6)→(6,0)`. The final a is 6. GCD(0,0) returns 0 under this implementation/common programming convention.

The right side of `a,b=b,a%b` is evaluated before either assignment. Two sequential statements `a=b; b=a%b` would use the **new** a in the remainder and usually break the algorithm.

**Memory tip:** swap divisor into the first position and keep the remainder; stop when the remainder is zero.

## 17. Comprehensions and Cartesian products

```python
squares=[x*x for x in range(5)]
even_squares=[x*x for x in range(5) if x%2==0]
print(squares)      # [0,1,4,9,16]
print(even_squares) # [0,4,16]

sizes=['s','m','l'];colors=['red','green']
choices=[(size,color) for size in sizes for color in colors]
print(choices)
# [('s','red'),('s','green'),('m','red'),('m','green'),('l','red'),('l','green')]
```

Read nested comprehension clauses in the same order as nested loops. The rightmost loop runs fastest here. This is a **Cartesian product**, not permutations of one collection, despite the lecture's informal wording.

A filter `if condition` after the for clause skips items. A conditional expression before for chooses a value for every item:

```python
labels=['even' if x%2==0 else 'odd' for x in range(4)]
print(labels) # ['even','odd','even','odd']
```

Concise syntax does not automatically improve asymptotic efficiency. A short comprehension can still repeatedly scan a list or perform expensive nested work.

## 18. Iterables, iterators and generators

An iterable can supply an iterator, such as a list or range. An iterator gives its next item when requested and remembers progress. A generator is an iterator that computes values lazily.

```python
values=[x*x for x in range(4)]
gen=(x*x for x in range(4))
print(next(gen)) # 0
print(list(gen)) # [1,4,9]
print(list(gen)) # []: exhausted
print(values)    # [0,1,4,9]: stored list remains reusable
```

A generator expression uses parentheses rather than list-comprehension brackets. It saves storing the full sequence up front, but downstream operations can still store outputs. Printing the generator object does not print all its values.

```python
total=sum(x*x for x in range(4))
print(total) # 14
```

`sys.getsizeof` measures a shallow object's memory footprint, not every referenced object's complete memory use. The notebook's exact list/generator byte counts depend on interpreter/build and should not be memorized as universal constants.

Generator functions use yield and resume between values; they are a supporting extension to the lecture's generator expressions:

```python
def countdown(n):
    while n>0:
        yield n
        n-=1
print(list(countdown(3))) # [3,2,1]
```

## 19. lambda, sorted, map, filter and zip

A lambda creates a small anonymous function with one expression. It is useful for keys and simple transforms; a normal def is clearer for multiple steps.

```python
double=lambda x:2*x
print(double(4)) # 8
records=[('Asha',80),('Ravi',95),('Meena',80)]
print(sorted(records,key=lambda row:row[1],reverse=True))
# [('Ravi',95),('Asha',80),('Meena',80)]
```

Sorting by a key does not modify records when using sorted. Python sorting is stable, so Asha and Meena retain input order among equal scores. Reverse changes key order, not the meaning of the key function.

```python
print(list(map(lambda x:x*x,[1,2,3]))) # [1,4,9]
print(list(filter(lambda x:x%2==0,[1,2,3,4]))) # [2,4]
```

map/filter return iterators in Python 3; comprehensions often express the same work more readably. Converting to list consumes the iterator.

zip pairs corresponding positions and stops at the shortest input by default:

```python
names=['Asha','Ravi','Meena'];marks=[80,90]
z=zip(names,marks)
print(list(z)) # [('Asha',80),('Ravi',90)]
print(list(z)) # []: exhausted
```

Use `zip(...,strict=True)` when mismatched lengths should be an error. That check happens when the iterator is consumed. `itertools.zip_longest` is another option when missing partners need a fill value.

**Memory tip:** zip pairs; nested loops cross all combinations. This distinction echoes NumPy paired versus grid indexing later.

## 20. Classes, objects and self

A class defines behavior and stored attributes for instances. `__init__` initializes a newly created instance; it should not return a non-None value. self refers to the particular instance receiving a method call.

```python
class CounterBox:
    def __init__(self,start=0):
        self.value=start
    def increment(self):
        self.value+=1
        return self.value

a=CounterBox(10);b=CounterBox(0)
print(a.increment(),b.value) # 11 0: separate instances
```

`a.increment()` passes a as self automatically. Instance attributes such as self.value belong to that object. A mutable class-level attribute can be shared by all instances; create per-instance mutable state inside __init__ when appropriate.

Methods returning results are different from methods that only print them. The source's `print(c.show())` prints the vector inside show, then prints None because show has no return value.

Writing a name such as `__X__` does not automatically connect it to a Python operation. Only recognized special methods, such as `__repr__` or `__abs__`, have the corresponding language behavior.

## 21. Correct the lecture's vector class

Use a 2-D vector object with two coordinates. Addition adds matching coordinates; scaling multiplies both; dot returns a scalar. The 2-D cross calculation returns the signed z component of the corresponding 3-D cross product with both z coordinates zero.

```python
import math
class Vector2:
    def __init__(self,x=0.,y=0.):
        self.x,self.y=x,y
    def add(self,other):
        return Vector2(self.x+other.x,self.y+other.y)
    def scale(self,c):
        return Vector2(c*self.x,c*self.y)
    def magnitude(self):
        return math.hypot(self.x,self.y)
    def dot(self,other):
        return self.x*other.x+self.y*other.y
    def cross_z(self,other):
        return self.x*other.y-self.y*other.x
    def __repr__(self):
        return f'Vector2({self.x}, {self.y})'

a=Vector2(5,6);b=Vector2(7,11)
print(a.add(b)) # Vector2(12, 17)
print(a.scale(2)) # Vector2(10, 12)
print(a.dot(b),a.cross_z(b)) # 101 13
```

The earlier notebook accidentally uses self.X in the y addition and returns undefined uppercase names in scale. The later version fixes some of this, but its cross method returns `(x1*y2,y1*x2)` rather than their difference. For the displayed vectors, (55,42) is not the cross product; **55−42=13** is its signed 2-D cross component.

For N-dimensional vectors, dot is the sum of matching products and magnitude is sqrt(sum of squares). The ordinary 3-D cross product does not extend as the same vector operation to arbitrary dimensions.

## 22. Random numbers and independent generator state

Python `random.randint(low,high)` includes both endpoints. `random.sample(population,k)` samples without replacement; `random.choices` samples with replacement. A seed makes a sequence reproducible, not magically random in a cryptographic sense.

```python
import random
class RandomNumbers:
    def __init__(self,low=0,high=100,seed=None,n=0):
        if low>high:
            raise ValueError('low must not exceed high')
        if type(n) is not int or n<0:
            raise ValueError('n must be a nonnegative integer')
        self.low,self.high,self.n=low,high,n
        self.rng=random.Random(seed)
    def integer(self):
        return self.rng.randint(self.low,self.high)
    def integers(self):
        return [self.integer() for _ in range(self.n)]

a=RandomNumbers(1,10,seed=42,n=5)
b=RandomNumbers(1,10,seed=42,n=5)
assert a.integers()==b.integers()
```

The source's mylist uses global N instead of self.N, so an instance configured for 20 values can accidentally generate 10. Its other version leaves mylist unimplemented. The corrected version stores the count and uses each instance's own random generator, avoiding accidental reseeding of shared global state.

Calling integer() consumes one value and advances the sequence. Two separately seeded instances agree if called in the same order; repeated calls to one instance are not required to return the same number.

## 23. Stacks and queues using containers

A stack is last-in, first-out: push with list.append and pop with list.pop. A queue is first-in, first-out; collections.deque avoids shifting the whole list when removing the front.

```python
stack=[]
stack.append('A');stack.append('B')
print(stack.pop()) # B

from collections import deque
queue=deque(['A','B'])
queue.append('C')
print(queue.popleft()) # A
```

list.pop(0) can model a queue correctly but costs O(n) because items shift. append/pop at the end are appropriate stack operations; list append is amortized constant time, not a guarantee that every individual append has identical cost.

This foundation is reused directly in DFS and BFS in Weeks 6–7.

## 24. Strings: immutable Unicode sequences

Strings support indexing, slicing, iteration and len, but they are not mutable lists of one-character objects.

```python
s='Python'
print(s[0],s[-1]) # P n
print(s[1:4])     # yth
print(s[::-1])    # nohtyP
print(list('cat'))# ['c','a','t']
print('ab'*3)     # ababab
```

You cannot assign `s[0]='J'`. Build another string, such as `'J'+s[1:]`. String methods generally return new strings rather than modifying the original.

```python
s='  Cat, DOG!  '
print(s.strip())       # Cat, DOG!
print(s.lower())       # original spaces remain
print(s.strip().casefold()) # cat, dog!
```

strip removes specified characters from the ends, not punctuation everywhere. `strip('ab')` removes any a/b characters at either end, not an exact prefix 'ab'. Use removeprefix/removesuffix when that is the intended operation.

```python
print('abbaXbaba'.strip('ab')) # X
print('  a  b '.split())      # ['a','b']: whitespace groups collapse
print('a  b'.split(' '))      # ['a','','b']: literal separator preserves an empty part
print('-'.join(['a','b','c'])) # a-b-c
```

split turns text into pieces; join combines strings with a separator. Elements passed to join must be strings. `str.find` returns −1 when absent; `str.index` raises ValueError.

## 25. Unicode, bytes and basic encoding

Python str stores Unicode text. ord converts one Unicode character to its code point; chr does the reverse. Encoded bytes are a different representation.

```python
print(ord('A'),chr(65)) # 65 A
text='café'
encoded=text.encode('utf-8')
print(len(text),len(encoded)) # 4 5: four code points, five UTF-8 bytes
assert encoded.decode('utf-8')==text
```

Length in code points is not always the number of visible user-perceived characters: combining marks and emoji sequences can use several code points. Token counts are different again.

**Memory tip:** str is text; bytes are its encoded storage/transport form; tokens are a chosen segmentation.

## 26. Palindromes and deliberate text-cleaning rules

A palindrome reads the same forward/backward. Decide whether case, spaces and punctuation should count.

```python
def is_palindrome(text):
    cleaned=''.join(c for c in text.casefold() if c.isalnum())
    return cleaned==cleaned[::-1]

print(is_palindrome('Madam')) # True
print(is_palindrome('A man, a plan, a canal: Panama!')) # True
print(is_palindrome('Python')) # False
```

This accepts only alphanumeric characters and ignores case. It treats a cleaned empty string as a palindrome; state a different policy if required. Casefold is useful for case-insensitive Unicode comparisons, though full linguistic normalization can require more processing.

Index-based traversal with left/right pointers is another solution; the reverse-string approach is simple but creates extra string storage.

## 27. Regex: patterns rather than one exact delimiter

The Week 4 notebook first splits at ':' and spaces. That handles 'First Citizen:' but does not remove commas/periods in other lines. A regular expression describes a broader pattern.

```python
import re
text='Before we proceed, hear me speak.'
print(text.split()) # punctuation remains attached to words
print(re.findall(r'\w+',text)) # ['Before','we','proceed','hear','me','speak']
```

| Pattern | Meaning |
|---|---|
| `.` | Any character except newline by default |
| `\d` / `\D` | Digit / nondigit |
| `\w` / `\W` | Word character / nonword character |
| `\s` / `\S` | Whitespace / nonwhitespace |
| `[abc]` | One listed character |
| `[^abc]` | One character not listed |
| `*`, `+`, `?` | Zero-or-more, one-or-more, zero-or-one |
| `{m,n}` | Repetition count between m and n |
| `^`, `$` | Start/end anchors, with mode-specific details |
| `\b` | Word boundary, not a literal backspace |
| `a\|b` | Alternation |
| `(...)` | Capturing group |
| `(?:...)` | Noncapturing group |

For ordinary Unicode str patterns, `\w` includes Unicode alphanumeric characters and underscore, not only a–z letters. `\d` is also broader than ASCII digits unless you restrict it. `[A-Za-z]+` is deliberately ASCII-only and will not preserve every language's words.

Use raw pattern strings such as `r'\bcat\b'` to keep backslashes for the regex engine. In a normal string, `'\b'` represents a backspace character. Raw strings are a convenience for Python string parsing, not a different regex language.

## 28. search, match, fullmatch, findall and sub

```python
text='ID: 42, next 105'
print(re.findall(r'\d+',text)) # ['42','105']
print(re.search(r'\d+',text).group()) # 42
print(re.match(r'\d+',text)) # None: match starts at position 0
print(bool(re.fullmatch(r'\d+','42'))) # True
print(bool(re.fullmatch(r'\d+','42x'))) # False
print(re.sub(r'\d+','#',text)) # ID: #, next #
```

search finds a match anywhere; match checks the beginning; fullmatch requires the whole string. A match object gives .group and .span. Check for None before calling those methods.

Capturing groups change findall's returned structure:

```python
text='A12 B34'
print(re.findall(r'[A-Z]\d+',text))      # ['A12','B34']
print(re.findall(r'([A-Z])\d+',text))    # ['A','B']
print(re.findall(r'([A-Z])(\d+)',text))  # [('A','12'),('B','34')]
```

Use noncapturing groups when grouping is needed but output should be the whole match. `finditer` yields match objects lazily, including spans.

Greedy quantifiers take as much as possible while allowing a match; adding ? makes a quantifier lazy:

```python
text='<a>one</a><b>two</b>'
print(re.findall(r'<.*>',text)) # ['<a>one</a><b>two</b>']
print(re.findall(r'<.*?>',text)) # ['<a>','</a>','<b>','</b>']
```

This is a regex mechanics example, not a recommendation to parse arbitrary HTML with a simple regex. Multiline/DOTALL flags and anchor subtleties require explicit choices when matching across lines.

## 29. Word counting: fix empty tokens and repeated scans

`re.split(r'[^\w]',...)` splits at every single nonword character. Adjacent separators, trailing punctuation and blank lines create empty strings. The lecture counts those as words, producing 55,755 empty tokens in the supplied corpus.

```python
print(re.split(r'[^\w]','First Citizen:')) # ['First','Citizen','']
print(re.findall(r'\w+','First Citizen:')) # ['First','Citizen']
```

Prefer extracting word-like spans or deliberately filter empty split parts. Case normalization also matters: 'The' and 'the' are otherwise different keys.

```python
from collections import Counter
text='Cat, cat! Dog...'
tokens=re.findall(r'\w+',text.casefold())
counts=Counter(tokens)
print(counts) # Counter({'cat':2,'dog':1})
```

The notebook checks for the key `' '` but the frequent unwanted key is `''`. Its attempted dictionary remove is wrong too: use `word_dict.pop('',None)` or avoid inserting it.

`{word:words.count(word) for word in set(words)}` scans the full words list once per unique word. With T tokens and U unique words, that costs O(T*U) scans, worst-case quadratic. One-pass Counter/dictionary counting is expected O(T) with ordinary hash assumptions, plus storage for U unique words.

A generator avoids storing every token at once, but Counter still stores the unique keys/counts. Casefolding and tokenization policies affect results, so compare methods only under the same policy.

## 30. The supplied Shakespeare corpus and tokenization limits

```python
from pathlib import Path
from collections import Counter
import re

corpus_path=Path('../Week 4/tiny_shake.txt')
with corpus_path.open(encoding='utf-8') as file:
    counts=Counter(token for line in file for token in re.findall(r'\w+',line.casefold()))
print(sum(counts.values()),len(counts)) # 208530 tokens, 11456 unique word-like strings
print(counts.most_common(3)) # [('the',6287),('and',5690),('i',5111)]
```

Run from the consolidated guide's folder, `Lectures/Weeks 1-4`. The local file has 40,000 lines. These counts are verified for the exact casefold+Unicode-word policy above, not universal counts of linguistic words.

`readlines()` loads all lines into a list; iterating directly over the file streams them. `with` closes the file automatically. A relative path is interpreted from the working directory, not always from the notebook's displayed location.

Regex word counting does not identify nouns or pronouns by itself. It also does not merge plurals or conjugations: 'walk', 'walks', 'walked' are separate tokens. Stemming/lemmatization and part-of-speech tagging solve additional tasks with their own assumptions.

The Week 4 BERT example uses a pretrained subword tokenizer. Tokens can be whole words or word pieces; WordPiece continuation tokens are commonly displayed with `##`. Token IDs are vocabulary indices, not Unicode ord values and not learned embedding vectors [D4]. Exact segmentation/IDs depend on the tokenizer vocabulary/version. These notes explain the concept without requiring transformers installation or a model download.

## 31. Jupyter, environments and Git: the useful basics

A notebook stores code, prose and outputs, but its kernel keeps live variables between cells. Editing a cell does not execute it. Running cells out of order can create stale outputs, as several supplied examples demonstrate.

Before trusting a notebook, restart the kernel and run all cells. A .py script normally runs top-to-bottom in a fresh process. The kernel's interpreter can differ from the terminal's active interpreter.

```python
import sys
print(sys.executable) # inspect which Python this kernel is actually using
```

If an import fails for a package you installed, check the interpreter/kernel first. Notebook `%pip` targets the current kernel more reliably than a bare shell `!pip`; the lecture's installation cell is not needed to run this foundation guide.

### Environments and recording dependencies

Conda can manage Python versions and Python/non-Python dependencies. venv uses the interpreter that creates it and isolates Python packages. A dependency file describes what to rebuild; it is not the environment directory itself.

The commands below are **reference examples**, not steps this guide automatically executes:

```text
conda create -n intro-python python=3.11 ipykernel
conda activate intro-python
conda install numpy scipy -c conda-forge
conda env export > environment.yml
conda env export --from-history > environment.yml
python -m pip freeze > requirements.txt
python -m pip install -r requirements.txt
conda env create -f environment.yml
```

The version in the tutorial is an example, not a claim that it is today's latest Python. Full Conda exports can include platform-specific builds; --from-history focuses on explicitly requested packages and needs attention to pip-installed dependencies. pip freeze records Python-package distributions, not a complete replacement for every Conda/system dependency.

Assignment 0 asks for numpy/scipy and dependency records. Distinguish environment.yml from requirements.txt and inspect what each export actually contains [D3].

### Git snapshots versus GitHub hosting

Git records local commit history; GitHub hosts repositories. git add stages a snapshot, git commit records it locally, and git push transfers commits to a remote. Editing after staging requires staging again if the new edit belongs in the commit.

| Command | Meaning |
|---|---|
| git status | Inspect tracked/untracked/staged changes |
| git diff | Unstaged differences |
| git diff --staged | Staged differences |
| git add file | Stage a file |
| git commit -m "message" | Commit staged contents locally |
| git push | Send commits to the configured remote |
| git log --oneline | Inspect history |
| git switch -c name | Create/switch to a branch |

`git commit -am` includes changes to already tracked files, not new untracked files. .gitignore does not stop tracking a file already in history. A branch is a name pointing into history, not a second permanent copy of every file.

The tutorial uses Linux/Codespaces paths and shell commands; this workspace uses Windows/PowerShell. Do not copy shell-specific activation/path syntax blindly. Some tutorials recommend clearing notebook outputs for tidy diffs, while the assignments explicitly require visible outputs: follow the assignment's submission instructions.

Bonus Docker idea: an image is a packaged application/runtime blueprint; a container is an instance of it. A Dockerfile defines the build. It improves reproducibility but is not needed for the coding examples here and does not guarantee identical results under every hardware/external condition.

## 32. Coding practice

### A. Leap-year boundaries

Return leap-year results for 1900,2000,2100,1984,2001 and explain the century exception.

<details><summary>Solution</summary>

```python
assert [is_leap_year(y) for y in [1900,2000,2100,1984,2001]]==[False,True,False,True,False]
```

Divisibility by 4 alone is insufficient for centuries; divisibility by 400 restores leap status.

</details>

### B. Sum below a bound without double counting

Sum multiples of 3 or 5 below 20 using both implementations.

<details><summary>Solution</summary>

```python
print(sum_multiples(20),sum_multiples_fast(20)) # 78 78
```

15 qualifies under both conditions but is included only once. 20 is excluded.

</details>

### C. Predict aliasing and copying

What happens after `a=[1,2]; b=a; c=a.copy(); b.append(3); c[0]=9`?

<details><summary>Solution</summary>

```python
a=[1,2];b=a;c=a.copy();b.append(3);c[0]=9
print(a,b,c) # [1,2,3] [1,2,3] [9,2]
```

b shares a's list; c is a separate outer list.

</details>

### D. Palindrome with a defined cleaning policy

Check 'Never odd or even' and 'data' using case-insensitive alphanumeric comparison.

<details><summary>Solution</summary>

```python
print(is_palindrome('Never odd or even'),is_palindrome('data')) # True False
```

</details>

### E. Count words without empty keys

For 'The cat, the CAT!', return case-insensitive counts and verify no empty key exists.

<details><summary>Solution</summary>

```python
counts=Counter(re.findall(r'\w+','The cat, the CAT!'.casefold()))
print(dict(counts)) # {'the':2,'cat':2}
assert '' not in counts
```

</details>

### F. Extract and validate numerical text

Extract the digit groups in 'Room 12, floor 3'; then validate whether '123x' contains only digits.

<details><summary>Solution</summary>

```python
print(re.findall(r'\d+','Room 12, floor 3')) # ['12','3']
print(bool(re.fullmatch(r'\d+','123x'))) # False
```

Finding some digits and validating the entire string are different operations.

</details>

### G. Pair names/scores and sort

Given names=['Asha','Ravi','Meena'] and scores=[80,95,80], pair them and sort by decreasing score while preserving ties.

<details><summary>Solution</summary>

```python
names=['Asha','Ravi','Meena'];scores=[80,95,80]
pairs=list(zip(names,scores,strict=True))
print(sorted(pairs,key=lambda pair:pair[1],reverse=True))
# [('Ravi',95),('Asha',80),('Meena',80)]
```

</details>

### H. Complete the vector operations

For a=(5,6),b=(7,11), return addition, dot, cross_z and a's magnitude.

<details><summary>Solution</summary>

```python
a=Vector2(5,6);b=Vector2(7,11)
print(a.add(b),a.dot(b),a.cross_z(b),round(a.magnitude(),3))
# Vector2(12,17) 101 13 7.81, with representation spacing as defined above
```

</details>

### I. Consume a generator deliberately

For a generator of squares from range(4), consume the first item, then sum the rest. What happens to another sum?

<details><summary>Solution</summary>

```python
g=(n*n for n in range(4))
print(next(g),sum(g),sum(g)) # 0 14 0
```

The final sum sees an exhausted iterator and uses the empty-sum identity 0.

</details>

### J. Verify GCD and tuple assignment

Compute gcd(48,18), and explain why simultaneous assignment uses the old pair.

<details><summary>Solution</summary>

```python
assert gcd(48,18)==6
a,b=48,18
a,b=b,a%b
print(a,b) # 18 12
```

</details>

## 33. MCQs and output questions

Choose one answer. Assume modern Python 3 and the policies stated in this guide.

| # | Question | Options |
|---|---|---|
| 1 | input() returns? | A int always; B str; C bool; D list |
| 2 | int(−3.9) gives? | A −4; B −3; C 3; D error |
| 3 | −7//2 gives? | A −3; B −4; C −3.5; D 4 |
| 4 | 2**3 versus 2^3 gives? | A 8 and 1; B 1 and 8; C 8 and 8; D 1 and 1 |
| 5 | bool('False') is? | A False; B True; C None; D error |
| 6 | `0 or 7` returns? | A True; B False; C 0; D 7 |
| 7 | `False and 1/0` does what? | A division error; B returns False; C returns 0; D returns None |
| 8 | range(2,8,2) includes? | A 2,4,6,8; B 2,4,6; C 0,2,4,6; D 2,3,4,5,6,7 |
| 9 | continue does what? | A exits all loops; B skips rest of current iteration; C returns from function; D resets variables |
| 10 | Leap year among these? | A 1900; B 2000; C 2100; D 2001 |
| 11 | Below 10, multiples of 3 or 5 sum? | A 18; B 23; C 33; D 15 |
| 12 | Why subtract multiples of 15 in the series formula? | A odd numbers excluded; B prevent double counting; C 15 is prime; D fix float division |
| 13 | `a=[1,2]; b=a; b.append(3)` changes a? | A yes; B no; C only if ints; D only if b copied |
| 14 | list.copy() is? | A deep copy always; B shallow copy; C alias only; D immutable tuple |
| 15 | `[[0]*2]*3` has? | A three independent rows; B three references to one row; C no rows; D a NumPy matrix |
| 16 | append([3,4]) adds? | A two independent items; B one nested item; C only 3; D only 4 |
| 17 | extend([3,4]) adds? | A both elements; B one nested list; C no elements; D a tuple |
| 18 | list.sort() returns? | A sorted list; B None; C original copy; D True |
| 19 | insert(i,x) means? | A insert i at position x; B insert x before index i; C append always; D remove x |
| 20 | (5,) versus (5) types? | A tuple/int; B int/tuple; C tuple/tuple; D int/int |
| 21 | Can a list inside a tuple mutate? | A no; B yes; C only empty tuples; D only strings |
| 22 | Empty set is created by? | A {}; B set(); C []; D () |
| 23 | Dictionary membership tests? | A values; B keys; C indexes; D sorted order |
| 24 | d.get('x',0) for absent x does? | A raises KeyError; B returns 0 without inserting x; C inserts x=0; D deletes d |
| 25 | A function without return gives? | A printed text always; B None; C 0; D empty tuple |
| 26 | Mutable default list can cause? | A automatic fresh list every call; B shared state across calls; C syntax error always; D no mutation |
| 27 | Rightmost comprehension loop here runs? | A fastest; B only once; C before all outer setup; D randomly |
| 28 | Generator after full consumption? | A resets automatically; B stays exhausted; C becomes a list; D sorts itself |
| 29 | zip default stops at? | A longest input; B shortest input; C no input; D infinite repetition |
| 30 | lambda supports? | A one expression; B arbitrary statements; C class definition only; D no arguments |
| 31 | self refers to? | A every instance simultaneously; B the instance receiving the method; C global module; D parent class always |
| 32 | Dot of (5,6) and (7,11)? | A 13; B 101; C (55,42); D 17 |
| 33 | Signed cross_z of those vectors? | A 101; B 13; C (55,42); D −101 |
| 34 | random.randint(1,3) can return? | A only 1,2; B 1,2,3; C only 2,3; D any float |
| 35 | Why use self.n rather than global n in a class? | A fewer characters; B respect each instance's configured count; C change randomness to secure; D disable loops |
| 36 | str can be modified with s[0]='x'? | A yes; B no, strings are immutable; C only if short; D only ASCII |
| 37 | 'a  b'.split(' ') gives? | A ['a','b']; B ['a','','b']; C ['a  b']; D [] |
| 38 | 'a  b'.split() gives? | A ['a','b']; B ['a','','b']; C error; D ['a  b'] |
| 39 | str versus UTF-8 bytes lengths for café? | A 4,4; B 4,5; C 5,4; D 5,5 |
| 40 | re.search versus re.match? | A both only beginning; B anywhere versus beginning; C both whole string; D neither returns matches |
| 41 | Whole-string regex validation uses? | A findall only; B fullmatch; C split; D count |
| 42 | Unicode \w includes? | A only ASCII letters; B alphanumeric characters and underscore; C whitespace only; D punctuation only |
| 43 | r'\b' in a regex means? | A word boundary; B a literal backspace; C any digit; D newline |
| 44 | Empty regex split tokens should be? | A counted as words automatically; B handled/filtered deliberately; C confused with ' '; D always impossible |
| 45 | One-pass Counter versus repeated words.count per unique word? | A always slower; B avoids repeated full-list scans; C removes all plurals; D identifies nouns |
| 46 | Token IDs are? | A always Unicode code points; B tokenizer vocabulary indices; C embedding vectors themselves; D byte lengths |
| 47 | Editing a notebook cell changes live variables immediately? | A yes; B only when executed; C only when saved; D only when Git pushed |
| 48 | git add then git commit records? | A all future edits automatically; B staged snapshot; C only remote files; D installed environments |
| 49 | git commit versus git push? | A identical; B local record versus transfer to remote; C both delete files; D both choose a kernel |
| 50 | gcd pair update for (48,18) becomes? | A (18,0); B (18,12); C (48,12); D (12,18) |

<details><summary>Answer key with short explanations</summary>

1. **B** — convert numerical input explicitly.
2. **B** — int conversion truncates toward zero.
3. **B** — // floors toward negative infinity.
4. **A** — exponentiation versus bitwise XOR.
5. **B** — nonempty string is truthy.
6. **D** — or returns the first truthy operand here.
7. **B** — short-circuit avoids evaluation.
8. **B** — stop 8 is excluded.
9. **B** — continue proceeds to the next iteration.
10. **B** — century divisible by 400.
11. **B** — 3+5+6+9.
12. **B** — multiples shared by both divisibility tests.
13. **A** — a and b alias one list.
14. **B** — nested objects may remain shared.
15. **B** — repetition duplicates references.
16. **B** — append adds one object.
17. **A** — extend consumes/adds each input item.
18. **B** — sort mutates and returns None.
19. **B** — first argument is the position.
20. **A** — comma creates the singleton tuple.
21. **B** — tuple immutability does not freeze referenced lists.
22. **B** — {} makes an empty dict.
23. **B** — keys are the lookup domain.
24. **B** — get doesn't insert missing keys.
25. **B** — implicit return value.
26. **B** — defaults are evaluated once.
27. **A** — it is the inner loop.
28. **B** — create a new generator to repeat.
29. **B** — use strict or longest behavior deliberately if needed.
30. **A** — use def for multiple statements.
31. **B** — instance-specific attributes/state.
32. **B** — 5*7+6*11.
33. **B** — 5*11−6*7.
34. **B** — Python random includes the high endpoint.
35. **B** — global variables can disagree with instance settings.
36. **B** — build a new string instead.
37. **B** — literal repeated separators create an empty part.
38. **A** — whitespace groups collapse.
39. **B** — Unicode code points versus encoded bytes.
40. **B** — search scans; match begins at position 0.
41. **B** — all characters must be covered.
42. **B** — not a natural-language word definition.
43. **A** — raw string preserves the backslash for the regex engine.
44. **B** — blank strings are not linguistic words.
45. **B** — expected single-pass counting under normal hash assumptions.
46. **B** — IDs depend on the vocabulary.
47. **B** — kernel state changes on execution.
48. **B** — stage again after further edits if required.
49. **B** — a commit can exist only locally.
50. **B** — evaluate the old 48%18=12 before rebinding.

</details>

## 34. Last revision checklist and source corrections

Remember: names refer to objects; a loop's stop is excluded; return and print differ; assignment can alias; list mutations often return None; tuples can reference mutable objects; zip pairs while nested loops cross; generators exhaust; regex find/validate operations differ; counting policies change text results.

Corrections to the supplied materials:

- Python lists allow mixed types; they are not required to be homogeneous.
- Saved list contents and None outputs sometimes reflect earlier execution state.
- The fast multiples formula at limit 1000 gives 233168, not the saved 2318.
- The random-number list method must use self.N rather than a global N.
- Early vector add/scale implementations contain coordinate/name errors.
- The shown vector cross implementation's two products must be subtracted for the 2-D signed cross component.
- Text regex split creates '' keys; checking ' ' and calling dictionary remove does not fix them.
- Some explanatory prose is stored in code cells and would raise syntax errors if run as Python.
- Exact sys.getsizeof byte counts and random outputs are not universal exam constants.
- Environment/kernel details in the tutorial are Linux/Codespaces examples, not this machine's literal paths.
- Generic repository habits and assignment-specific dataset/output submission rules can differ; follow the task's actual requirements.

Suggested revision: first run the small output examples, then predict them without execution. Next write the leap-year, GCD, multiples, palindrome and word-count functions from memory. Finally solve all ten coding tasks and the MCQs, explaining why the tempting alternatives are wrong.

## 35. Sources and scope

Primary course materials used:

- `Lectures/Week 1/DA5301W_Intro_Python.pptx`
- `Tutorial/Week 2/Tutorial-01-notes.pdf`
- `Assignment/DA5301W-Assignment-0/DA5301W-Assignment-0.pdf`
- Both notebooks in `Lectures/Week 3`
- `Lectures/Week 4/String_Operations_Regexes_lambda_zip.ipynb`
- `Lectures/Week 4/tiny_shake.txt`

There is no Week 2 lecture folder in the supplied repository. Python foundations, lambda/zip examples, shallow-copy/default-argument traps and corrected classes expand topics that are brief or implied in the materials. Orientation-only dates, contact details and suggested book purchases are omitted because this is an exam study guide.

Official references used for API/concept checks:

```text
[D1] docs.python.org/3/tutorial/datastructures.html
[D2] docs.python.org/3/library/re.html
[D3] docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html
[D4] huggingface.co/docs/transformers/v4.57.0/en/tokenizer_summary
```

Prefix with `https://` when opening reference addresses. The pretrained tokenizer is explained conceptually rather than downloaded or executed. Every executable example in this guide otherwise uses local data or the standard library.
