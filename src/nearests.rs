use crate::nearest::kd_nearest_by;
use crate::{ItemAndDistance, KdPoint};

pub fn kd_nearests<'a, T: KdPoint>(
    kdtree: &'a [T],
    query: &impl KdPoint<Scalar = T::Scalar, Dim = T::Dim>,
    num: usize,
) -> Vec<ItemAndDistance<'a, T, T::Scalar>> {
    kd_nearests_by(kdtree, query, num, |item, k| item.at(k))
}

#[inline]
fn sift_up<T, S: PartialOrd>(heap: &mut [ItemAndDistance<'_, T, S>], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) / 2;
        if heap[parent].squared_distance < heap[idx].squared_distance {
            heap.swap(parent, idx);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn sift_down<T, S: PartialOrd>(heap: &mut [ItemAndDistance<'_, T, S>], mut idx: usize) {
    let len = heap.len();
    loop {
        let left = 2 * idx + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let largest = if right < len && heap[left].squared_distance < heap[right].squared_distance {
            right
        } else {
            left
        };
        if heap[idx].squared_distance < heap[largest].squared_distance {
            heap.swap(idx, largest);
            idx = largest;
        } else {
            break;
        }
    }
}

pub fn kd_nearests_by<'a, T, P: KdPoint>(
    kdtree: &'a [T],
    query: &P,
    num: usize,
    get: impl Fn(&T, usize) -> P::Scalar + Copy,
) -> Vec<ItemAndDistance<'a, T, P::Scalar>> {
    #[inline(always)]
    fn distance_squared<P: KdPoint, T>(
        p1: &P,
        p2: &T,
        get: impl Fn(&T, usize) -> P::Scalar,
    ) -> P::Scalar {
        let mut squared_distance = <P::Scalar as num_traits::Zero>::zero();
        for i in 0..P::dim() {
            let diff = p1.at(i) - get(p2, i);
            squared_distance += diff * diff;
        }
        squared_distance
    }
    fn recurse<'a, T, Q: KdPoint>(
        nearests: &mut Vec<ItemAndDistance<'a, T, Q::Scalar>>,
        num: usize,
        mut kdtree: &'a [T],
        get: impl Fn(&T, usize) -> Q::Scalar + Copy,
        query: &Q,
        mut axis: usize,
    ) {
        const LEAF_SIZE: usize = 8;
        let dim = Q::dim();
        loop {
            if nearests.len() == num && kdtree.len() <= LEAF_SIZE {
                let mut worst = nearests[0].squared_distance;
                for item in kdtree {
                    let squared_distance = distance_squared(query, item, get);
                    if squared_distance < worst {
                        nearests[0] = ItemAndDistance {
                            item,
                            squared_distance,
                        };
                        sift_down(nearests, 0);
                        worst = nearests[0].squared_distance;
                    }
                }
                return;
            }
            let axis_checked = if axis < dim { axis } else { 0 };
            let mid_idx = kdtree.len() / 2;
            let item = &kdtree[mid_idx];
            let q_pos = query.at(axis_checked);
            let mid_pos = get(item, axis_checked);
            let diff = q_pos - mid_pos;
            let diff_sq = diff * diff;

            let [branch1, branch2] = if q_pos < mid_pos {
                [&kdtree[..mid_idx], &kdtree[mid_idx + 1..]]
            } else {
                [&kdtree[mid_idx + 1..], &kdtree[..mid_idx]]
            };
            let next_axis = if axis_checked + 1 == dim {
                0
            } else {
                axis_checked + 1
            };

            if nearests.len() < num {
                let squared_distance = distance_squared(query, item, get);
                let idx = nearests.len();
                nearests.push(ItemAndDistance {
                    item,
                    squared_distance,
                });
                sift_up(nearests, idx);
                if !branch1.is_empty() {
                    if branch2.is_empty() {
                        kdtree = branch1;
                        axis = next_axis;
                        continue;
                    }
                    recurse(nearests, num, branch1, get, query, next_axis);
                }
                if !branch2.is_empty() && diff_sq < nearests[0].squared_distance {
                    kdtree = branch2;
                    axis = next_axis;
                    continue;
                }
                return;
            }

            // Heap is full: descend branch1 first to tighten threshold before checking item/branch2.
            if !branch1.is_empty() {
                recurse(nearests, num, branch1, get, query, next_axis);
            }
            if diff_sq < nearests[0].squared_distance {
                let squared_distance = distance_squared(query, item, get);
                if squared_distance < nearests[0].squared_distance {
                    nearests[0] = ItemAndDistance {
                        item,
                        squared_distance,
                    };
                    sift_down(nearests, 0);
                }
                if !branch2.is_empty() && diff_sq < nearests[0].squared_distance {
                    kdtree = branch2;
                    axis = next_axis;
                    continue;
                }
            }
            return;
        }
    }
    if num == 0 || kdtree.is_empty() {
        return Vec::new();
    }
    if num == 1 {
        return vec![kd_nearest_by(kdtree, query, get)];
    }
    let mut nearests = Vec::with_capacity(num);
    recurse(&mut nearests, num, kdtree, get, query, 0);
    for end in (1..nearests.len()).rev() {
        nearests.swap(0, end);
        sift_down(&mut nearests[..end], 0);
    }
    nearests
}
