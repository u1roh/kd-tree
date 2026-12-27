use std::cmp::Ordering;

fn kd_sort_by_axis<T>(
    mut items: &mut [T],
    mut axis: usize,
    dim: usize,
    kd_compare: impl Fn(&T, &T, usize) -> Ordering + Copy,
) {
    loop {
        match items.len() {
            0 | 1 => return,
            2 => {
                if kd_compare(&items[0], &items[1], axis) == Ordering::Greater {
                    items.swap(0, 1);
                }
                return;
            }
            3 => {
                if kd_compare(&items[0], &items[1], axis) == Ordering::Greater {
                    items.swap(0, 1);
                }
                if kd_compare(&items[1], &items[2], axis) == Ordering::Greater {
                    items.swap(1, 2);
                    if kd_compare(&items[0], &items[1], axis) == Ordering::Greater {
                        items.swap(0, 1);
                    }
                }
                return;
            }
            len => {
                let mid = len / 2;
                items.select_nth_unstable_by(mid, |x, y| kd_compare(x, y, axis));
                let next_axis = if axis + 1 == dim { 0 } else { axis + 1 };
                let (lhs, rhs) = items.split_at_mut(mid);
                kd_sort_by_axis(lhs, next_axis, dim, kd_compare);
                items = &mut rhs[1..];
                axis = next_axis;
            }
        }
    }
}

pub fn kd_sort_by<T>(
    items: &mut [T],
    dim: usize,
    kd_compare: impl Fn(&T, &T, usize) -> Ordering + Copy,
) {
    kd_sort_by_axis(items, 0, dim, kd_compare);
}

#[cfg(feature = "rayon")]
pub fn kd_par_sort_by<T: Send>(
    items: &mut [T],
    dim: usize,
    kd_compare: impl Fn(&T, &T, usize) -> Ordering + Copy + Send,
) {
    const PAR_CUTOFF: usize = 2048;

    fn recurse<T: Send>(
        items: &mut [T],
        axis: usize,
        dim: usize,
        kd_compare: impl Fn(&T, &T, usize) -> Ordering + Copy + Send,
    ) {
        if items.len() < PAR_CUTOFF {
            kd_sort_by_axis(items, axis, dim, kd_compare);
            return;
        }
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |x, y| kd_compare(x, y, axis));
        let next_axis = if axis + 1 == dim { 0 } else { axis + 1 };
        let (lhs, rhs) = items.split_at_mut(mid);
        rayon::join(
            move || recurse(lhs, next_axis, dim, kd_compare),
            move || recurse(&mut rhs[1..], next_axis, dim, kd_compare),
        );
    }
    recurse(items, 0, dim, kd_compare);
}
