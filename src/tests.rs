#![cfg(test)]
use super::*;

#[test]
fn test_nearest() {
    let mut gen3d = random3d_generator();
    let kdtree = KdTree::build_by_ordered_float(vec(10000, |_| gen3d()));
    for _ in 0..100 {
        let query = gen3d();
        let found = kdtree.nearest(&query).unwrap().item;
        let expected = kdtree
            .iter()
            .min_by_key(|p| ordered_float::OrderedFloat(squared_distance(p, &query)))
            .unwrap();
        assert_eq!(found, expected);
    }
}

#[test]
fn test_nearests() {
    test_nearests_by(random3d_generator());
    test_nearests_by(random3d_10th_generator());
}

fn test_nearests_by(mut gen3d: impl FnMut() -> [f64; 3]) {
    let kdtree = KdTree::build_by_ordered_float(vec(10000, |_| gen3d()));
    const NUM: usize = 5;
    for _ in 0..100 {
        let query = gen3d();
        let neighborhood = kdtree.nearests(&query, NUM);
        assert_eq!(neighborhood.len(), NUM);
        for i in 1..neighborhood.len() {
            assert!(neighborhood[i - 1].squared_distance <= neighborhood[i].squared_distance);
        }
        let neighborhood_radius = neighborhood
            .iter()
            .max_by_key(|entry| ordered_float::OrderedFloat(entry.squared_distance))
            .unwrap()
            .squared_distance;
        let neighborhood_contains = |p: &[f64; 3]| {
            neighborhood
                .iter()
                .any(|entry| std::ptr::eq(entry.item as _, p as _))
        };
        assert!(kdtree.iter().all(
            |p| neighborhood_contains(p) || neighborhood_radius <= squared_distance(p, &query)
        ));
    }
}

#[test]
fn test_within() {
    let mut gen3d = random3d_generator();
    let kdtree = KdTree::build_by_ordered_float(vec(10000, |_| gen3d()));
    for _ in 0..100 {
        let mut p1 = gen3d();
        let mut p2 = gen3d();
        for k in 0..3 {
            if p1[k] > p2[k] {
                std::mem::swap(&mut p1[k], &mut p2[k]);
            }
        }
        let found = kdtree.within(&[p1, p2]);
        let count = kdtree
            .iter()
            .filter(|p| (0..3).all(|k| p1[k] <= p[k] && p[k] <= p2[k]))
            .count();
        assert_eq!(found.len(), count);
    }
}

#[test]
fn test_within_against_empty() {
    let empty: KdTree<[f64; 3]> = KdTree::build_by_ordered_float(vec![]);
    assert!(empty.within(&[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]).is_empty());
}

#[test]
fn test_within_radius() {
    let mut gen3d = random3d_generator();
    let kdtree = KdTree::build_by_ordered_float(vec(10000, |_| gen3d()));
    const RADIUS: f64 = 0.1;
    for _ in 0..100 {
        let query = gen3d();
        let found = kdtree.within_radius(&query, RADIUS);
        let count = kdtree
            .iter()
            .filter(|p| squared_distance(p, &query) < RADIUS * RADIUS)
            .count();
        assert_eq!(found.len(), count);
    }
}

fn squared_distance<T: num_traits::Num + Copy>(p1: &[T; 3], p2: &[T; 3]) -> T {
    let dx = p1[0] - p2[0];
    let dy = p1[1] - p2[1];
    let dz = p1[2] - p2[2];
    dx * dx + dy * dy + dz * dz
}

fn random3d_generator() -> impl FnMut() -> [f64; 3] {
    use rand::Rng;
    let mut rng = rand::rng();
    move || [rng.random(), rng.random(), rng.random()]
}

fn random3d_10th_generator() -> impl FnMut() -> [f64; 3] {
    // generates a random number between 0 and 1 with 0.1 step
    fn random_10th(rng: &mut impl rand::Rng) -> f64 {
        f64::from(rng.random_range(0u8..=10u8)) / 10.0
    }
    let mut rng = rand::rng();
    move || {
        [
            random_10th(&mut rng),
            random_10th(&mut rng),
            random_10th(&mut rng),
        ]
    }
}

fn vec<T>(count: usize, mut f: impl FnMut(usize) -> T) -> Vec<T> {
    let mut items = Vec::with_capacity(count);
    for i in 0..count {
        items.push(f(i));
    }
    items
}

#[cfg(feature = "nalgebra")]
#[test]
fn test_nalgebra_point() {
    use ::nalgebra as na;

    let mut gen3d = random3d_generator();
    let kdtree: KdTree<na::Point3<f64>> =
        KdTree::build_by_ordered_float(vec(10000, |_| gen3d().into()));
    for _ in 0..100 {
        let query: na::Point3<f64> = gen3d().into();
        let found = kdtree.nearest(&query).unwrap().item;
        let expected = kdtree
            .iter()
            .min_by_key(|p| ordered_float::OrderedFloat((query - **p).norm()))
            .unwrap();
        assert_eq!(found, expected);
    }
}

#[cfg(feature = "nalgebra")]
#[test]
fn test_nalgebra_vector() {
    use ::nalgebra as na;

    let mut gen3d = random3d_generator();
    let kdtree: KdTree<na::Vector3<f64>> =
        KdTree::build_by_ordered_float(vec(10000, |_| gen3d().into()));
    for _ in 0..100 {
        let query: na::Vector3<f64> = gen3d().into();
        let found = kdtree.nearest(&query).unwrap().item;
        let expected = kdtree
            .iter()
            .min_by_key(|p| ordered_float::OrderedFloat((query - **p).norm()))
            .unwrap();
        assert_eq!(found, expected);
    }
}

#[cfg(feature = "serde")]
#[test]
fn test_serde() {
    let src: KdTree3<[i32; 3]> = KdTree::build(vec![[1, 2, 3], [4, 5, 6]]);

    let json = serde_json::to_string(&src).unwrap();
    assert_eq!(json, "[[1,2,3],[4,5,6]]");

    let dst: KdTree3<[i32; 3]> = serde_json::from_str(&json).unwrap();
    assert_eq!(src, dst);
}

#[cfg(feature = "nalgebra-serde")]
#[test]
fn test_nalgebra_serde() {
    use ::nalgebra as na;

    let src: KdTree<na::Point3<f64>> = KdTree::build_by_ordered_float(vec![
        na::Point3::new(1.0, 2.0, 3.0),
        na::Point3::new(4.0, 5.0, 6.0),
    ]);

    let json = serde_json::to_string(&src).unwrap();
    assert_eq!(json, "[[1.0,2.0,3.0],[4.0,5.0,6.0]]");

    let dst: KdTree3<na::Point3<f64>> = serde_json::from_str(&json).unwrap();
    assert_eq!(src, dst);
}

#[cfg(feature = "rayon")]
#[test]
fn test_rayon() {
    let points = {
        let mut gen3d = random3d_generator();
        vec(1000, |_| gen3d())
    };
    let kdtree1 = KdTree::build_by_ordered_float(points.clone());
    let kdtree2 = KdTree::par_build_by_ordered_float(points.clone());
    assert_eq!(kdtree1, kdtree2);
}

#[cfg(feature = "rayon")]
#[test]
fn test_rayon_above_cutoff() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let points: Vec<[f64; 3]> = (0..5000)
        .map(|_| {
            [
                xorshift_f64(&mut state),
                xorshift_f64(&mut state),
                xorshift_f64(&mut state),
            ]
        })
        .collect();
    let kdtree1 = KdTree::build_by_ordered_float(points.clone());
    let kdtree2 = KdTree::par_build_by_ordered_float(points);
    assert_eq!(kdtree1, kdtree2);
}

fn xorshift_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn xorshift_f64(state: &mut u64) -> f64 {
    (xorshift_u64(state) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

fn dist_sq_nd<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    let mut sum = 0.0;
    for k in 0..D {
        let d = a[k] - b[k];
        sum += d * d;
    }
    sum
}

fn verify_nd_parity<const D: usize>(
    points: Vec<[f64; D]>,
    queries: &[[f64; D]],
    radius: f64,
    nearests_ks: &[usize],
) where
    [f64; D]: KdPoint<Scalar = f64>,
{
    let kdtree = KdTree::build_by_ordered_float(points);
    let r_sq = radius * radius;
    for q in queries {
        // nearest parity
        let found = kdtree.nearest(q).unwrap();
        let expected_min = kdtree
            .iter()
            .map(|p| dist_sq_nd(p, q))
            .fold(f64::INFINITY, f64::min);
        assert_eq!(found.squared_distance, expected_min);
        assert_eq!(dist_sq_nd(found.item, q), expected_min);

        // nearests parity
        let mut all_dists: Vec<f64> = kdtree.iter().map(|p| dist_sq_nd(p, q)).collect();
        all_dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for &k in nearests_ks {
            let res = kdtree.nearests(q, k);
            let expected_len = k.min(kdtree.len());
            assert_eq!(res.len(), expected_len);
            let got_dists: Vec<f64> = res.iter().map(|e| e.squared_distance).collect();
            assert_eq!(got_dists, &all_dists[..expected_len]);
            for i in 0..res.len() {
                assert_eq!(dist_sq_nd(res[i].item, q), res[i].squared_distance);
                for j in (i + 1)..res.len() {
                    assert!(!std::ptr::eq(res[i].item, res[j].item));
                }
            }
        }

        // within_radius parity (exact set of item pointers)
        let mut found_ptrs: Vec<usize> = kdtree
            .within_radius(q, radius)
            .into_iter()
            .map(|p| p as *const [f64; D] as usize)
            .collect();
        found_ptrs.sort_unstable();
        let mut expected_ptrs: Vec<usize> = kdtree
            .iter()
            .filter(|p| dist_sq_nd(p, q) < r_sq)
            .map(|p| p as *const [f64; D] as usize)
            .collect();
        expected_ptrs.sort_unstable();
        assert_eq!(found_ptrs, expected_ptrs);

        // within (box) parity
        let mut lo = [0.0; D];
        let mut hi = [0.0; D];
        for k in 0..D {
            lo[k] = q[k] - radius;
            hi[k] = q[k] + radius;
        }
        let mut box_ptrs: Vec<usize> = kdtree
            .within(&[lo, hi])
            .into_iter()
            .map(|p| p as *const [f64; D] as usize)
            .collect();
        box_ptrs.sort_unstable();
        let mut expected_box_ptrs: Vec<usize> = kdtree
            .iter()
            .filter(|p| (0..D).all(|k| lo[k] <= p[k] && p[k] <= hi[k]))
            .map(|p| p as *const [f64; D] as usize)
            .collect();
        expected_box_ptrs.sort_unstable();
        assert_eq!(box_ptrs, expected_box_ptrs);
    }
}

#[test]
fn test_parity_2d_3d_8d() {
    let mut state = 0xdead_beef_cafe_babeu64;

    // 2D across small sizes (leaf boundary coverage) and medium tree
    for &n in &[1usize, 2, 3, 7, 8, 9, 15, 16, 17, 512] {
        let pts: Vec<[f64; 2]> = (0..n)
            .map(|_| [xorshift_f64(&mut state), xorshift_f64(&mut state)])
            .collect();
        let qs: Vec<[f64; 2]> = (0..30)
            .map(|_| [xorshift_f64(&mut state), xorshift_f64(&mut state)])
            .collect();
        let ks: &[usize] = if n >= 64 { &[0, 1, 3, 5] } else { &[0, 1] };
        verify_nd_parity(pts, &qs, 0.25, ks);
    }

    // 3D
    let pts3: Vec<[f64; 3]> = (0..1024)
        .map(|_| {
            [
                xorshift_f64(&mut state),
                xorshift_f64(&mut state),
                xorshift_f64(&mut state),
            ]
        })
        .collect();
    let qs3: Vec<[f64; 3]> = (0..60)
        .map(|_| {
            [
                xorshift_f64(&mut state),
                xorshift_f64(&mut state),
                xorshift_f64(&mut state),
            ]
        })
        .collect();
    verify_nd_parity(pts3, &qs3, 0.25, &[0, 1, 3, 5]);

    // 8D (cube volume is ~63x larger than sphere volume, heavily exercises corner pruning)
    let pts8: Vec<[f64; 8]> = (0..1024)
        .map(|_| std::array::from_fn(|_| xorshift_f64(&mut state)))
        .collect();
    let qs8: Vec<[f64; 8]> = (0..40)
        .map(|_| std::array::from_fn(|_| xorshift_f64(&mut state)))
        .collect();
    verify_nd_parity(pts8, &qs8, 0.65, &[0, 1, 3, 5]);
}

#[test]
fn test_parity_duplicate_points() {
    let mut state = 0x55aa_55aa_1122_3344u64;
    let palette_2d = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]];
    let pts2: Vec<[f64; 2]> = (0..400)
        .map(|_| palette_2d[(xorshift_u64(&mut state) as usize) % palette_2d.len()])
        .collect();
    let qs2 = vec![[0.0, 0.0], [0.5, 0.5], [0.25, 0.25], [0.9, 0.1], [2.0, 2.0]];
    verify_nd_parity(pts2, &qs2, 0.75, &[0, 1, 5]);

    // All identical 3D points
    let identical: Vec<[f64; 3]> = vec![[1.5, -2.0, 3.25]; 128];
    verify_nd_parity(
        identical,
        &[[1.5, -2.0, 3.25], [1.5, -2.0, 4.0], [0.0, 0.0, 0.0]],
        1.0,
        &[0, 1, 4],
    );
}

#[test]
fn test_within_radius_edge_cases() {
    let empty: KdTree<[f64; 3]> = KdTree::build_by_ordered_float(vec![]);
    assert!(empty.within_radius(&[0.0, 0.0, 0.0], 1.0).is_empty());

    // Cube-corner exclusion & non-positive / NaN radii
    let points = vec![
        [0.0, 0.0, 0.0],
        [0.6, 0.6, 0.0],  // dist^2 = 0.72 < 1.0 (inside)
        [0.8, 0.8, 0.0],  // dist^2 = 1.28 >= 1.0 (inside cube, outside sphere)
        [1.0, 0.0, 0.0],  // dist^2 = 1.0 (strict < excludes boundary)
        [-0.7, 0.7, 0.7], // dist^2 = 1.47 >= 1.0 (inside cube, outside sphere)
        [-0.5, 0.5, 0.5], // dist^2 = 0.75 < 1.0 (inside)
    ];
    let tree = KdTree::build_by_ordered_float(points);
    assert!(tree.within_radius(&[0.0, 0.0, 0.0], 0.0).is_empty());
    assert!(tree.within_radius(&[0.0, 0.0, 0.0], -1.0).is_empty());
    assert!(tree.within_radius(&[0.0, 0.0, 0.0], f64::NAN).is_empty());

    let found = tree.within_radius(&[0.0, 0.0, 0.0], 1.0);
    assert_eq!(found.len(), 3);
    assert!(found.contains(&&[0.0, 0.0, 0.0]));
    assert!(found.contains(&&[0.6, 0.6, 0.0]));
    assert!(found.contains(&&[-0.5, 0.5, 0.5]));

    // Large i32 coordinates outside radius must not overflow when squaring differences
    let i32_tree = KdTree::build(vec![
        [0i32, 0, 0],
        [5, 5, 5],
        [5, 100_000, 0],
        [-100_000, 5, 5],
        [10, 0, 0],
    ]);
    let found_i32 = i32_tree.within_radius(&[0, 0, 0], 10);
    assert_eq!(found_i32.len(), 2);
    assert!(found_i32.contains(&&[0, 0, 0]));
    assert!(found_i32.contains(&&[5, 5, 5]));
}
