import unittest

from tiny_binary_space_partition import (
    BSPNode,
    Point,
    Segment,
    build_bsp,
    query_point,
    query_region,
)


class TestPoint(unittest.TestCase):
    def test_equality(self):
        self.assertEqual(Point(1.0, 2.0), Point(1.0, 2.0))
        self.assertNotEqual(Point(1.0, 2.0), Point(1.0, 3.0))

    def test_hash(self):
        self.assertEqual(hash(Point(1.0, 2.0)), hash(Point(1.0, 2.0)))


class TestSegment(unittest.TestCase):
    def test_centroid(self):
        s = Segment(Point(0.0, 0.0), Point(2.0, 4.0))
        c = s.centroid()
        self.assertAlmostEqual(c.x, 1.0)
        self.assertAlmostEqual(c.y, 2.0)

    def test_bounding_box(self):
        s = Segment(Point(3.0, 1.0), Point(1.0, 5.0))
        self.assertEqual(s.bounding_box(), (1.0, 1.0, 3.0, 5.0))


class TestBuildBSP(unittest.TestCase):
    def test_empty(self):
        root = build_bsp([])
        self.assertTrue(root.is_leaf())
        self.assertEqual(root.segments, [])

    def test_small_leaf(self):
        segs = [
            Segment(Point(0.0, 0.0), Point(1.0, 1.0)),
            Segment(Point(2.0, 2.0), Point(3.0, 3.0)),
        ]
        root = build_bsp(segs, max_leaf_size=4)
        self.assertTrue(root.is_leaf())
        self.assertEqual(len(root.segments), 2)

    def test_splits_when_needed(self):
        segs = [
            Segment(Point(float(i), 0.0), Point(float(i), 1.0)) for i in range(10)
        ]
        root = build_bsp(segs, max_leaf_size=2)
        self.assertFalse(root.is_leaf())
        self.assertIn(root.axis, (0, 1))
        self.assertIsNotNone(root.split)

    def test_invalid_max_leaf_size(self):
        with self.assertRaises(ValueError):
            build_bsp([], max_leaf_size=0)

    def test_all_centroids_identical(self):
        segs = [
            Segment(Point(1.0, 1.0), Point(1.0, 1.0)),
            Segment(Point(1.0, 1.0), Point(1.0, 1.0)),
            Segment(Point(1.0, 1.0), Point(1.0, 1.0)),
        ]
        root = build_bsp(segs, max_leaf_size=1)
        self.assertTrue(root.is_leaf())
        self.assertEqual(len(root.segments), 3)


class TestQueryPoint(unittest.TestCase):
    def test_point_inside_segment_bbox(self):
        seg = Segment(Point(0.0, 0.0), Point(2.0, 2.0))
        root = build_bsp([seg])
        result = query_point(root, Point(1.0, 1.0))
        self.assertEqual(result, [seg])

    def test_point_outside(self):
        seg = Segment(Point(0.0, 0.0), Point(2.0, 2.0))
        root = build_bsp([seg])
        result = query_point(root, Point(3.0, 3.0))
        self.assertEqual(result, [])

    def test_point_on_boundary(self):
        seg = Segment(Point(0.0, 0.0), Point(2.0, 2.0))
        root = build_bsp([seg])
        result = query_point(root, Point(0.0, 0.0))
        self.assertEqual(result, [seg])

    def test_multiple_segments(self):
        segs = [
            Segment(Point(0.0, 0.0), Point(1.0, 1.0)),
            Segment(Point(2.0, 2.0), Point(3.0, 3.0)),
            Segment(Point(0.5, 0.5), Point(1.5, 1.5)),
        ]
        root = build_bsp(segs, max_leaf_size=1)
        result = query_point(root, Point(1.0, 1.0))
        self.assertIn(segs[0], result)
        self.assertIn(segs[2], result)
        self.assertNotIn(segs[1], result)


class TestQueryRegion(unittest.TestCase):
    def test_region_intersects(self):
        seg = Segment(Point(0.0, 0.0), Point(2.0, 2.0))
        root = build_bsp([seg])
        result = query_region(root, 0.5, 0.5, 1.5, 1.5)
        self.assertEqual(result, [seg])

    def test_region_no_intersection(self):
        seg = Segment(Point(0.0, 0.0), Point(1.0, 1.0))
        root = build_bsp([seg])
        result = query_region(root, 2.0, 2.0, 3.0, 3.0)
        self.assertEqual(result, [])

    def test_region_swapped_bounds(self):
        seg = Segment(Point(0.0, 0.0), Point(2.0, 2.0))
        root = build_bsp([seg])
        result = query_region(root, 1.5, 1.5, 0.5, 0.5)
        self.assertEqual(result, [seg])

    def test_region_multiple(self):
        segs = [
            Segment(Point(0.0, 0.0), Point(1.0, 0.0)),
            Segment(Point(0.0, 1.0), Point(1.0, 1.0)),
            Segment(Point(0.0, 2.0), Point(1.0, 2.0)),
            Segment(Point(0.0, 3.0), Point(1.0, 3.0)),
        ]
        root = build_bsp(segs, max_leaf_size=1)
        result = query_region(root, -0.5, 0.5, 1.5, 2.5)
        self.assertIn(segs[1], result)
        self.assertIn(segs[2], result)
        self.assertNotIn(segs[0], result)
        self.assertNotIn(segs[3], result)


if __name__ == "__main__":
    unittest.main()
