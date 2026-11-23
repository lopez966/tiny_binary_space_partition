# tiny_binary_space_partition

A minimal, dependency-free 2D binary space partitioning tree for indexing line segments.

## Usage

```python
from tiny_binary_space_partition import Point, Segment, build_bsp, query_point, query_region

segments = [
    Segment(Point(0.0, 0.0), Point(1.0, 1.0)),
    Segment(Point(2.0, 2.0), Point(3.0, 3.0)),
]
tree = build_bsp(segments, max_leaf_size=2)

hits = query_point(tree, Point(0.5, 0.5))
print(hits)  # [Segment(Point(0.0, 0.0), Point(1.0, 1.0))]

region_hits = query_region(tree, 0.0, 0.0, 1.5, 1.5)
print(region_hits)  # [Segment(Point(0.0, 0.0), Point(1.0, 1.0))]
```

## Why this exists

Spatial indexing usually pulls in a heavyweight dependency or a C extension. This library
keeps a BSP tree small enough to read in one sitting. The trade-off: segments are stored
whole in leaves rather than being split by the dividing planes. That keeps the structure
simple and avoids duplicating primitives, but a query region may return a segment whose
bounding box only grazes the region. Callers who need exact intersection tests should
filter the results.

## Edge cases

- `max_leaf_size` must be at least 1; `build_bsp` raises `ValueError` otherwise.
- If all segment centroids coincide, the tree cannot split and the root becomes a leaf
  containing every segment, regardless of `max_leaf_size`.
- `query_region` accepts bounds in either order and normalises them.
- `query_point` is a broad-phase test: it returns segments whose axis-aligned bounding
  box contains the point, not necessarily segments that pass through it exactly.

## Performance

The window keeps a bounded buffer, so `push` is constant time and memory does not
grow with the length of the stream. `peak` and `trough` are linear in the window
size, which is the trade that keeps `push` cheap.

