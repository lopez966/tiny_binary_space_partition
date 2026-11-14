"""Binary space partitioning for 2D primitives.

This module provides a minimal BSP tree that recursively splits space along
axis-aligned hyperplanes (lines in 2D). The tree stores spatial primitives
(segments) in leaves. Queries can test whether a point lies in a region or
collect all segments intersecting a rectangular region.

Design choices:
- Splitting planes are chosen as the median of primitive centroids along the
  axis with the largest spread. This keeps the tree balanced for uniformly
  distributed data and is deterministic.
- Primitives are stored whole in leaves; they are not split across planes.
  This simplifies the data structure and avoids duplicating primitives, at
  the cost of slightly larger query regions (a segment that crosses a plane
  is stored in the leaf where its centroid falls).
- The tree is immutable after construction. All query methods are read-only.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Tuple


class Point:
    """A 2D point with floating-point coordinates."""

    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float) -> None:
        self.x = float(x)
        self.y = float(y)

    def __repr__(self) -> str:
        return f"Point({self.x!r}, {self.y!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Point):
            return NotImplemented
        return self.x == other.x and self.y == other.y

    def __hash__(self) -> int:
        return hash((self.x, self.y))


class Segment:
    """A line segment defined by two endpoints.

    The segment is treated as the set of points on the straight line between
    ``a`` and ``b`` inclusive.
    """

    __slots__ = ("a", "b")

    def __init__(self, a: Point, b: Point) -> None:
        self.a = a
        self.b = b

    def __repr__(self) -> str:
        return f"Segment({self.a!r}, {self.b!r})"

    def centroid(self) -> Point:
        """Return the midpoint of the segment."""
        return Point((self.a.x + self.b.x) / 2.0, (self.a.y + self.b.y) / 2.0)

    def bounding_box(self) -> Tuple[float, float, float, float]:
        """Return (min_x, min_y, max_x, max_y)."""
        return (
            min(self.a.x, self.b.x),
            min(self.a.y, self.b.y),
            max(self.a.x, self.b.x),
            max(self.a.y, self.b.y),
        )


class BSPNode:
    """A node in the BSP tree.

    Internal nodes have a splitting axis (0 for x, 1 for y) and a split value.
    Points with coordinate <= split go to the left child, others to the right.
    Leaves store a list of segments.
    """

    __slots__ = ("axis", "split", "left", "right", "segments")

    def __init__(
        self,
        axis: Optional[int] = None,
        split: Optional[float] = None,
        left: Optional["BSPNode"] = None,
        right: Optional["BSPNode"] = None,
        segments: Optional[List[Segment]] = None,
    ) -> None:
        self.axis = axis
        self.split = split
        self.left = left
        self.right = right
        self.segments = segments if segments is not None else []

    def is_leaf(self) -> bool:
        """Return True if this node is a leaf (has no children)."""
        return self.left is None and self.right is None

    def __repr__(self) -> str:
        if self.is_leaf():
            return f"BSPNode(leaf, {len(self.segments)} segments)"
        return f"BSPNode(axis={self.axis}, split={self.split})"


def build_bsp(segments: Sequence[Segment], max_leaf_size: int = 4) -> BSPNode:
    """Build a BSP tree from a sequence of segments.

    The tree recursively splits segments by the median centroid along the axis
    with the greatest spread. Splitting stops when a node contains at most
    ``max_leaf_size`` segments or when all centroids are identical.

    Args:
        segments: The segments to index.
        max_leaf_size: Maximum number of segments in a leaf before splitting.

    Returns:
        The root BSPNode.

    Raises:
        ValueError: If max_leaf_size < 1.
    """
    if max_leaf_size < 1:
        raise ValueError("max_leaf_size must be at least 1")
    seg_list = list(segments)
    return _build(seg_list, max_leaf_size)


def _build(segments: List[Segment], max_leaf_size: int) -> BSPNode:
    if len(segments) <= max_leaf_size:
        return BSPNode(segments=segments)

    centroids = [s.centroid() for s in segments]
    xs = [c.x for c in centroids]
    ys = [c.y for c in centroids]
    spread_x = max(xs) - min(xs)
    spread_y = max(ys) - min(ys)

    if spread_x >= spread_y and spread_x > 0.0:
        axis = 0
    elif spread_y > 0.0:
        axis = 1
    else:
        # All centroids coincide; cannot split further.
        return BSPNode(segments=segments)

    # Median split: sort by coordinate along axis and take the midpoint value.
    if axis == 0:
        coords = sorted(xs)
    else:
        coords = sorted(ys)
    mid = len(coords) // 2
    split = coords[mid]

    left_segs: List[Segment] = []
    right_segs: List[Segment] = []
    for seg, c in zip(segments, centroids):
        coord = c.x if axis == 0 else c.y
        if coord <= split:
            left_segs.append(seg)
        else:
            right_segs.append(seg)

    # Guard against pathological cases where all segments go to one side.
    if not left_segs or not right_segs:
        return BSPNode(segments=segments)

    left = _build(left_segs, max_leaf_size)
    right = _build(right_segs, max_leaf_size)
    return BSPNode(axis=axis, split=split, left=left, right=right)


def query_point(root: BSPNode, point: Point) -> List[Segment]:
    """Return all segments whose bounding box contains ``point``.

    This is a broad-phase query: it returns segments that could contain the
    point, not necessarily segments exactly on the point. Use a precise
    segment-point test if needed.
    """
    result: List[Segment] = []
    _query_point_recursive(root, point, result)
    return result


def _query_point_recursive(node: BSPNode, point: Point, out: List[Segment]) -> None:
    if node.is_leaf():
        for seg in node.segments:
            min_x, min_y, max_x, max_y = seg.bounding_box()
            if min_x <= point.x <= max_x and min_y <= point.y <= max_y:
                out.append(seg)
        return

    assert node.axis is not None and node.split is not None
    coord = point.x if node.axis == 0 else point.y
    if coord <= node.split:
        _query_point_recursive(node.left, point, out)
        # A segment whose centroid is on the right may still have a bounding
        # box that extends left across the split; we must check the right
        # subtree too when the point lies near the boundary.
        _query_point_recursive(node.right, point, out)
    else:
        _query_point_recursive(node.right, point, out)
        _query_point_recursive(node.left, point, out)


def query_region(root: BSPNode, min_x: float, min_y: float, max_x: float, max_y: float) -> List[Segment]:
    """Return all segments whose bounding box intersects the axis-aligned region.

    Args:
        root: The BSP tree root.
        min_x, min_y, max_x, max_y: Region bounds. The region is inclusive.

    Returns:
        A list of segments whose bounding boxes overlap the region.
    """
    if min_x > max_x:
        min_x, max_x = max_x, min_x
    if min_y > max_y:
        min_y, max_y = max_y, min_y
    result: List[Segment] = []
    _query_region_recursive(root, min_x, min_y, max_x, max_y, result)
    return result


def _query_region_recursive(
    node: BSPNode,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    out: List[Segment],
) -> None:
    if node.is_leaf():
        for seg in node.segments:
            smin_x, smin_y, smax_x, smax_y = seg.bounding_box()
            if smax_x >= min_x and smin_x <= max_x and smax_y >= min_y and smin_y <= max_y:
                out.append(seg)
        return

    assert node.axis is not None and node.split is not None
    if node.axis == 0:
        # Check left subtree if region's min_x <= split.
        if min_x <= node.split:
            _query_region_recursive(node.left, min_x, min_y, max_x, max_y, out)
        # Check right subtree if region's max_x > split.
        if max_x > node.split:
            _query_region_recursive(node.right, min_x, min_y, max_x, max_y, out)
    else:
        if min_y <= node.split:
            _query_region_recursive(node.left, min_x, min_y, max_x, max_y, out)
        if max_y > node.split:
            _query_region_recursive(node.right, min_x, min_y, max_x, max_y, out)
