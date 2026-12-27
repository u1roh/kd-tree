use crate::KdPoint;
use std::cmp::Ordering;
use typenum::Unsigned;

pub fn kd_within_by_cmp<T, N: Unsigned>(
    kdtree: &[T],
    compare: impl Fn(&T, usize) -> Ordering + Copy,
) -> Vec<&T> {
    fn recurse<'a, T, N: Unsigned>(
        results: &mut Vec<&'a T>,
        mut kdtree: &'a [T],
        mut axis: usize,
        compare: impl Fn(&T, usize) -> Ordering + Copy,
    ) {
        let dim = N::to_usize();
        loop {
            let axis_checked = if axis < dim { axis } else { 0 };
            let mid = kdtree.len() / 2;
            let item = &kdtree[mid];
            let next_axis = if axis_checked + 1 == dim {
                0
            } else {
                axis_checked + 1
            };
            match compare(item, axis_checked) {
                Ordering::Equal => {
                    if (0..axis_checked).all(|k| compare(item, k) == Ordering::Equal)
                        && (axis_checked + 1..dim).all(|k| compare(item, k) == Ordering::Equal)
                    {
                        results.push(item);
                    }
                    let lower = &kdtree[..mid];
                    let upper = &kdtree[mid + 1..];
                    if !lower.is_empty() && !upper.is_empty() {
                        recurse::<T, N>(results, lower, next_axis, compare);
                        kdtree = upper;
                        axis = next_axis;
                    } else if !lower.is_empty() {
                        kdtree = lower;
                        axis = next_axis;
                    } else if !upper.is_empty() {
                        kdtree = upper;
                        axis = next_axis;
                    } else {
                        return;
                    }
                }
                Ordering::Less => {
                    kdtree = &kdtree[mid + 1..];
                    if kdtree.is_empty() {
                        return;
                    }
                    axis = next_axis;
                }
                Ordering::Greater => {
                    kdtree = &kdtree[..mid];
                    if kdtree.is_empty() {
                        return;
                    }
                    axis = next_axis;
                }
            }
        }
    }
    let mut results = Vec::new();
    if !kdtree.is_empty() {
        recurse::<T, N>(&mut results, kdtree, 0, compare);
    }
    results
}

pub fn kd_within_radius_by<'a, T, Q: KdPoint>(
    kdtree: &'a [T],
    query: &Q,
    radius: Q::Scalar,
    coord: impl Fn(&T, usize) -> Q::Scalar + Copy,
) -> Vec<&'a T> {
    use num_traits::Zero;
    const LEAF_SIZE: usize = 8;

    #[inline(always)]
    fn is_within_radius<T, Q: KdPoint>(
        item: &T,
        query: &Q,
        radius: Q::Scalar,
        r_sq: Q::Scalar,
        coord: impl Fn(&T, usize) -> Q::Scalar + Copy,
    ) -> bool {
        let mut distance = Q::Scalar::zero();
        for k in 0..Q::dim() {
            let c = coord(item, k);
            let q = query.at(k);
            if c < q - radius || c > q + radius {
                return false;
            }
            let diff = c - q;
            distance += diff * diff;
        }
        distance < r_sq
    }
    fn recurse<'a, T, Q: KdPoint>(
        results: &mut Vec<&'a T>,
        mut kdtree: &'a [T],
        mut axis: usize,
        query: &Q,
        radius: Q::Scalar,
        r_sq: Q::Scalar,
        coord: impl Fn(&T, usize) -> Q::Scalar + Copy,
    ) {
        let dim = Q::dim();
        loop {
            if kdtree.len() <= LEAF_SIZE {
                for item in kdtree {
                    if is_within_radius(item, query, radius, r_sq, coord) {
                        results.push(item);
                    }
                }
                return;
            }
            let axis_checked = if axis < dim { axis } else { 0 };
            let mid = kdtree.len() / 2;
            let item = &kdtree[mid];
            let q_axis = query.at(axis_checked);
            let item_axis = coord(item, axis_checked);
            let next_axis = if axis_checked + 1 == dim {
                0
            } else {
                axis_checked + 1
            };

            if item_axis < q_axis - radius {
                kdtree = &kdtree[mid + 1..];
                axis = next_axis;
            } else if item_axis > q_axis + radius {
                kdtree = &kdtree[..mid];
                axis = next_axis;
            } else {
                if is_within_radius(item, query, radius, r_sq, coord) {
                    results.push(item);
                }
                let lower = &kdtree[..mid];
                let upper = &kdtree[mid + 1..];
                recurse(results, lower, next_axis, query, radius, r_sq, coord);
                kdtree = upper;
                axis = next_axis;
            }
        }
    }
    if kdtree.is_empty() || radius.partial_cmp(&Q::Scalar::zero()) != Some(Ordering::Greater) {
        return Vec::new();
    }
    let r_sq = radius * radius;
    let mut results = Vec::new();
    recurse(&mut results, kdtree, 0, query, radius, r_sq, coord);
    results
}
