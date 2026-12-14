"""Sorting + searching algorithms that record a snapshot at every step.

Every function: (list_of_numbers, target) -> (snapshots, result_text, legend)
"""
from .common import BLUE, GRAY, GREEN, ORANGE, PURPLE, RED

SAMPLE = [38, 27, 43, 3, 9, 82, 10, 55]


def parse_numbers(text):
    parts = [p for p in text.replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    try:
        nums = [int(float(p)) if float(p).is_integer() else float(p) for p in parts]
    except ValueError:
        raise ValueError("Write numbers like: 5, 2, 9, 1")
    if not 2 <= len(nums) <= 12:
        raise ValueError("Please give between 2 and 12 numbers so the pictures stay readable.")
    return nums


def _snap(snaps, a, text, base, hi=None, marks=None, lines=None):
    colors = list(base)
    for i, c in (hi or {}).items():
        colors[i] = c
    snaps.append(dict(values=list(a), colors=colors, marks=marks or {}, lines=lines or [], text=text))


def bubble_sort(a, target=None):
    a, n, snaps = list(a), len(a), []
    base = lambda done: [GREEN if i >= done else BLUE for i in range(n)]
    done = n
    _snap(snaps, a, "Bubble sort: compare neighbours, swap if left > right", base(done))
    for p in range(n - 1):
        swapped = False
        for j in range(n - 1 - p):
            _snap(snaps, a, f"Compare {a[j]} and {a[j + 1]}", base(done), {j: ORANGE, j + 1: ORANGE},
                  {j: "j", j + 1: "j+1"}, [f"Pass {p + 1}"])
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
                swapped = True
                _snap(snaps, a, f"{a[j + 1]} > {a[j]} -> SWAP", base(done), {j: RED, j + 1: RED},
                      {j: "j", j + 1: "j+1"}, [f"Pass {p + 1}"])
        done = n - 1 - p
        _snap(snaps, a, f"Pass {p + 1} done: {a[done]} 'bubbled up' to its final place", base(done))
        if not swapped:
            done = 0
            _snap(snaps, a, "No swaps in this pass -> already sorted, stop early", base(done))
            break
    _snap(snaps, a, "Sorted!", base(0))
    legend = [(BLUE, "unsorted"), (ORANGE, "comparing"), (RED, "swapping"), (GREEN, "final place")]
    return snaps, f"Sorted: {a}", legend


def selection_sort(a, target=None):
    a, n, snaps = list(a), len(a), []
    base = lambda done: [GREEN if i < done else BLUE for i in range(n)]
    _snap(snaps, a, "Selection sort: find the smallest, put it at the front", base(0))
    for i in range(n - 1):
        m = i
        _snap(snaps, a, f"Find the minimum of a[{i}..{n - 1}]. Start with {a[i]}", base(i),
              {i: PURPLE}, {i: "min"})
        for j in range(i + 1, n):
            _snap(snaps, a, f"Is {a[j]} smaller than current min {a[m]}?", base(i),
                  {m: PURPLE, j: ORANGE}, {m: "min", j: "j"})
            if a[j] < a[m]:
                m = j
                _snap(snaps, a, f"Yes -> new minimum is {a[m]}", base(i), {m: PURPLE}, {m: "min"})
        if m != i:
            a[i], a[m] = a[m], a[i]
            _snap(snaps, a, f"Swap minimum {a[i]} to position {i}", base(i), {i: RED, m: RED})
        _snap(snaps, a, f"{a[i]} is in its final place", base(i + 1))
    _snap(snaps, a, "Sorted!", base(n))
    legend = [(BLUE, "unsorted"), (PURPLE, "current min"), (ORANGE, "checking"), (RED, "swap"),
              (GREEN, "final place")]
    return snaps, f"Sorted: {a}", legend


def insertion_sort(a, target=None):
    a, n, snaps = list(a), len(a), []
    base = lambda k: [GREEN if i < k else BLUE for i in range(n)]
    _snap(snaps, a, "Insertion sort: grow a sorted part on the left, like sorting cards", base(1))
    for i in range(1, n):
        key = a[i]
        _snap(snaps, a, f"Take key = {key}. Insert it into the sorted (green) part", base(i),
              {i: ORANGE}, {i: "key"})
        j = i - 1
        while j >= 0 and a[j] > key:
            a[j + 1] = a[j]
            _snap(snaps, a, f"{a[j]} > {key} -> shift {a[j]} one step right", base(i),
                  {j: RED, j + 1: RED}, {j: "j"}, [f"key = {key}"])
            j -= 1
        a[j + 1] = key
        _snap(snaps, a, f"Insert {key} at position {j + 1}", base(i + 1), {j + 1: ORANGE},
              {j + 1: "key"})
    _snap(snaps, a, "Sorted!", base(n))
    legend = [(BLUE, "not yet"), (GREEN, "sorted part"), (ORANGE, "key"), (RED, "shifting")]
    return snaps, f"Sorted: {a}", legend


def merge_sort(a, target=None):
    a, n, snaps = list(a), len(a), []

    def base(lo, hi):
        return [BLUE if lo <= i < hi else GRAY for i in range(n)]

    def sort(lo, hi, depth):
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        _snap(snaps, a, f"Split a[{lo}..{hi - 1}] into a[{lo}..{mid - 1}] and a[{mid}..{hi - 1}]",
              base(lo, hi), {i: PURPLE for i in range(lo, mid)}, lines=[f"Recursion depth {depth}"])
        sort(lo, mid, depth + 1)
        sort(mid, hi, depth + 1)
        left, right, merged = a[lo:mid], a[mid:hi], []
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i]); i += 1
            else:
                merged.append(right[j]); j += 1
        merged += left[i:] + right[j:]
        _snap(snaps, a, f"Merge sorted {left} and {right}", base(lo, hi),
              {i: PURPLE for i in range(lo, mid)}, lines=[f"Recursion depth {depth}"])
        for k, val in enumerate(merged):
            a[lo + k] = val
            hi_colors = {x: GREEN for x in range(lo, lo + k)}
            hi_colors[lo + k] = RED
            _snap(snaps, a, f"Write the next smallest: {val}", base(lo, hi), hi_colors,
                  {lo + k: "write"}, [f"Merging {left} + {right}"])
        _snap(snaps, a, f"a[{lo}..{hi - 1}] is now sorted", base(lo, hi),
              {x: GREEN for x in range(lo, hi)})

    _snap(snaps, a, "Merge sort: split in halves, sort each, merge them", [BLUE] * n)
    sort(0, n, 0)
    _snap(snaps, a, "Sorted!", [GREEN] * n)
    legend = [(GRAY, "not involved"), (BLUE, "current part"), (PURPLE, "left half"),
              (RED, "writing"), (GREEN, "merged")]
    return snaps, f"Sorted: {a}", legend


def quick_sort(a, target=None):
    a, n, snaps, final = list(a), len(a), [], set()

    def base(lo, hi):
        return [GREEN if i in final else BLUE if lo <= i <= hi else GRAY for i in range(n)]

    def sort(lo, hi):
        if lo > hi:
            return
        if lo == hi:
            final.add(lo)
            _snap(snaps, a, f"Single element {a[lo]} -> already in place", base(lo, hi))
            return
        pivot, i = a[hi], lo
        _snap(snaps, a, f"Pivot = {pivot} (last element of a[{lo}..{hi}])", base(lo, hi),
              {hi: PURPLE}, {hi: "pivot"})
        for j in range(lo, hi):
            marks = {hi: "pivot", j: "j"}
            marks[i] = "i" if i != j else "i,j"
            _snap(snaps, a, f"Is {a[j]} < pivot {pivot}?", base(lo, hi), {hi: PURPLE, j: ORANGE}, marks,
                  ["Left of i = smaller than pivot"])
            if a[j] < pivot:
                a[i], a[j] = a[j], a[i]
                if i != j:
                    _snap(snaps, a, f"Yes -> swap {a[i]} into the 'smaller' side", base(lo, hi),
                          {hi: PURPLE, i: RED, j: RED}, {i: "i", j: "j", hi: "pivot"})
                i += 1
        a[i], a[hi] = a[hi], a[i]
        final.add(i)
        _snap(snaps, a, f"Put pivot {pivot} at position {i}: smaller left, bigger right",
              base(lo, hi), {i: GREEN}, {i: "pivot"})
        sort(lo, i - 1)
        sort(i + 1, hi)

    _snap(snaps, a, "Quick sort: pick a pivot, split into smaller / bigger", [BLUE] * n)
    sort(0, n - 1)
    _snap(snaps, a, "Sorted!", [GREEN] * n)
    legend = [(GRAY, "not involved"), (BLUE, "current part"), (PURPLE, "pivot"),
              (ORANGE, "checking"), (RED, "swap"), (GREEN, "final place")]
    return snaps, f"Sorted: {a}", legend


def heap_sort(a, target=None):
    a, n, snaps = list(a), len(a), []
    base = lambda end: [GREEN if i >= end else BLUE for i in range(n)]

    def sift(root, end, phase):
        while 2 * root + 1 < end:
            child = 2 * root + 1
            if child + 1 < end and a[child + 1] > a[child]:
                child += 1
            _snap(snaps, a, f"Parent {a[root]} vs bigger child {a[child]}", base(end),
                  {root: ORANGE, child: ORANGE}, {root: "parent", child: "child"}, [phase])
            if a[root] < a[child]:
                a[root], a[child] = a[child], a[root]
                _snap(snaps, a, "Child is bigger -> swap (sift down)", base(end),
                      {root: RED, child: RED}, lines=[phase])
                root = child
            else:
                break

    _snap(snaps, a, "Heap sort: children of index i are at 2i+1 and 2i+2", base(n))
    for s in range((n - 2) // 2, -1, -1):
        sift(s, n, "Phase 1: build a max-heap")
    _snap(snaps, a, f"Max-heap built: biggest ({a[0]}) is at the top a[0]", base(n), {0: PURPLE},
          {0: "max"})
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        _snap(snaps, a, f"Move max {a[end]} to the end", base(end), {0: RED, end: RED},
              lines=["Phase 2: take the max out"])
        sift(0, end, "Phase 2: repair the heap")
    _snap(snaps, a, "Sorted!", base(0))
    legend = [(BLUE, "heap"), (ORANGE, "comparing"), (RED, "swap"), (PURPLE, "max"),
              (GREEN, "final place")]
    return snaps, f"Sorted: {a}", legend


def linear_search(a, target):
    a, n, snaps = list(a), len(a), []
    _snap(snaps, a, f"Linear search for {target}: check one by one", [BLUE] * n)
    for i in range(n):
        base = [GRAY if k < i else BLUE for k in range(n)]
        _snap(snaps, a, f"Is a[{i}] = {a[i]} equal to {target}?", base, {i: ORANGE}, {i: "i"})
        if a[i] == target:
            _snap(snaps, a, f"Found {target} at index {i} after {i + 1} checks", base, {i: GREEN},
                  {i: "found"})
            return snaps, f"Found {target} at index {i} ({i + 1} checks)", _search_legend()
    _snap(snaps, a, f"{target} is not in the list ({n} checks)", [GRAY] * n)
    return snaps, f"{target} not found ({n} checks)", _search_legend()


def binary_search(a, target):
    a, n, snaps = sorted(a), len(a), []
    _snap(snaps, a, "Binary search needs SORTED data -> sorted it first", [BLUE] * n)
    lo, hi, steps = 0, n - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        steps += 1
        base = [BLUE if lo <= i <= hi else GRAY for i in range(n)]
        marks = {lo: "low", hi: "high"}
        marks[mid] = (marks.get(mid, "") + " mid").strip()
        _snap(snaps, a, f"Check the middle: a[{mid}] = {a[mid]}", base, {mid: ORANGE}, marks,
              [f"Looking for {target}, step {steps}"])
        if a[mid] == target:
            _snap(snaps, a, f"Found {target} at index {mid} in only {steps} steps!", base,
                  {mid: GREEN}, {mid: "found"})
            return snaps, f"Found {target} at index {mid} ({steps} steps)", _search_legend()
        if a[mid] < target:
            _snap(snaps, a, f"{a[mid]} < {target} -> target is on the RIGHT, drop the left half",
                  base, {i: GRAY for i in range(lo, mid + 1)}, marks)
            lo = mid + 1
        else:
            _snap(snaps, a, f"{a[mid]} > {target} -> target is on the LEFT, drop the right half",
                  base, {i: GRAY for i in range(mid, hi + 1)}, marks)
            hi = mid - 1
    _snap(snaps, a, f"Range is empty -> {target} is not in the list", [GRAY] * n)
    return snaps, f"{target} not found ({steps} steps)", _search_legend()


def _search_legend():
    return [(BLUE, "still possible"), (GRAY, "ruled out"), (ORANGE, "checking"), (GREEN, "found")]
