//! How the coordinates of an iteration map to a buffer: broadcasting, permuting, slicing and
//! joining tensors differ only in this.

/// The element at `offset + sum(coordinate * stride)`. A stride is 0 on a broadcast dimension
/// and negative on one read backwards.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct View {
    pub offset: i64,
    pub strides: Vec<i64>,
}

impl View {
    /// A whole tensor of this shape, in order. The number of its elements must fit an i64,
    /// unless it is 0.
    pub(crate) fn of(shape: &[usize]) -> View {
        let mut strides = vec![0; shape.len()];
        let mut stride = 1i64;
        for (axis, size) in shape.iter().enumerate().rev() {
            strides[axis] = stride;
            // [0, 1 << 33, 1 << 33] has no elements, so its shape is accepted, but the product
            // of its last dimensions does not fit. No element is read through such a stride.
            stride = stride.saturating_mul(*size as i64);
        }
        View { offset: 0, strides }
    }

    /// A tensor of shape `from` read over the coordinates of `to`, which it broadcasts to: its
    /// dimensions line up with the last ones of `to`, and those of 1 repeat.
    pub(crate) fn broadcast(from: &[usize], to: &[usize]) -> View {
        let own = View::of(from);
        let missing = to.len() - from.len();
        let strides = (0..to.len())
            .map(|axis| match axis.checked_sub(missing) {
                Some(axis) if from[axis] != 1 => own.strides[axis],
                _ => 0,
            })
            .collect();
        View { offset: 0, strides }
    }

    /// Whether this view of a tensor of shape `source`, over `shape`, is that tensor unchanged.
    pub(crate) fn is_whole(&self, shape: &[usize], source: &[usize]) -> bool {
        let mut views = [self.clone()];
        let dims = collapse(shape, &mut views);
        // Saturating: asked before a shape that is too large is refused.
        let count = |s: &[usize]| s.iter().fold(1usize, |n, d| n.saturating_mul(*d));
        self.offset == 0
            && count(shape) == count(source)
            && (count(shape) == 1 || (dims.len() == 1 && views[0].strides == [1]))
    }
}

/// Drops the dimensions of 1 and joins neighbours that every view walks as one. Fewer
/// dimensions are fewer divisions in the kernel; a tensor read in order becomes one dimension.
pub(crate) fn collapse(dims: &[usize], views: &mut [View]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    let mut kept: Vec<Vec<i64>> = vec![Vec::new(); views.len()];
    for (axis, size) in dims.iter().enumerate() {
        if *size == 1 {
            continue;
        }
        let joins = !out.is_empty()
            && views.iter().zip(&kept).all(|(view, kept)| {
                kept.last() == Some(&view.strides[axis].saturating_mul(*size as i64))
            });
        if joins {
            let last = out.last_mut().unwrap();
            *last = last.saturating_mul(*size);
        } else {
            out.push(*size);
        }
        for (view, kept) in views.iter().zip(&mut kept) {
            if joins {
                *kept.last_mut().unwrap() = view.strides[axis];
            } else {
                kept.push(view.strides[axis]);
            }
        }
    }
    if out.is_empty() {
        out.push(1);
        kept.iter_mut().for_each(|kept| kept.push(0));
    }
    for (view, kept) in views.iter_mut().zip(kept) {
        view.strides = kept;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(offset: i64, strides: &[i64]) -> View {
        View {
            offset,
            strides: strides.to_vec(),
        }
    }

    #[test]
    fn strides_of_a_shape() {
        assert_eq!(View::of(&[2, 3, 4]), view(0, &[12, 4, 1]));
        assert_eq!(View::of(&[]), view(0, &[]));
    }

    #[test]
    fn broadcasting_repeats_missing_dimensions_and_ones() {
        assert_eq!(View::broadcast(&[3, 1], &[2, 3, 4]), view(0, &[0, 1, 0]));
        assert_eq!(View::broadcast(&[], &[2, 3]), view(0, &[0, 0]));
        assert_eq!(View::broadcast(&[2, 3], &[2, 3]), View::of(&[2, 3]));
    }

    #[test]
    fn whole_tensors_collapse_to_one_dimension() {
        let mut views = [View::of(&[1, 2, 3, 4]), View::broadcast(&[], &[1, 2, 3, 4])];
        assert_eq!(collapse(&[1, 2, 3, 4], &mut views), [24]);
        assert_eq!(views, [view(0, &[1]), view(0, &[0])]);
    }

    #[test]
    fn a_permutation_keeps_what_it_separates() {
        // [2, 3, 4, 5] with the middle two swapped.
        let mut views = [view(0, &[60, 5, 20, 1]), View::of(&[2, 4, 3, 5])];
        assert_eq!(collapse(&[2, 4, 3, 5], &mut views), [2, 4, 3, 5]);
        // The last two stay together when they move as one.
        let mut views = [view(0, &[20, 60, 5, 1]), View::of(&[3, 2, 4, 5])];
        assert_eq!(collapse(&[3, 2, 4, 5], &mut views), [3, 2, 20]);
        assert_eq!(views[0], view(0, &[20, 60, 1]));
    }

    #[test]
    fn a_tensor_of_one_element_still_has_a_dimension() {
        let mut views = [View::of(&[1, 1])];
        assert_eq!(collapse(&[1, 1], &mut views), [1]);
        assert_eq!(views[0], view(0, &[0]));
    }

    #[test]
    fn whole_or_not() {
        assert!(View::of(&[2, 3]).is_whole(&[2, 3], &[2, 3]));
        assert!(View::of(&[1, 1]).is_whole(&[1, 1], &[1]));
        // Swapping a dimension of 1 moves nothing.
        assert!(view(0, &[1, 3]).is_whole(&[3, 1], &[1, 3]));
        assert!(!view(0, &[1, 3]).is_whole(&[3, 2], &[2, 3]));
        // The first half of a tensor is in order, but not all of it.
        assert!(!View::of(&[2]).is_whole(&[2], &[4]));
        assert!(!view(2, &[1]).is_whole(&[2], &[2]));
        assert!(!view(0, &[0]).is_whole(&[4], &[1]));
        assert!(!view(0, &[2]).is_whole(&[2], &[2]));
    }

    #[test]
    fn a_negative_stride_with_an_offset_collapses() {
        // [2, 3] read backwards from its last element.
        let mut views = [view(5, &[-3, -1])];
        assert_eq!(collapse(&[2, 3], &mut views), [6]);
        assert_eq!(views[0], view(5, &[-1]));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_shape_of_no_elements_but_huge_dimensions_does_not_overflow() {
        let shape = [0, 1 << 33, 1 << 33];
        let own = View::of(&shape);
        assert_eq!(own.strides[1..], [1 << 33, 1]);
        own.is_whole(&shape, &shape);
    }
}
