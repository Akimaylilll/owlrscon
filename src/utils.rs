//! General helpers: pure data-shape transforms, independent of business logic.

/// Simply put, this converts 2D row-major data into a flat 1D vector.
///
/// # Arguments
///
/// * `rows` - A slice of rows to flatten. If `rows` is empty, the returned
///   `dim` is `0`.
///
/// # Returns
///
/// A tuple `(flat, dim, num)`:
///
/// * `flat` - The row-major flattened vector containing all row elements in
///   order.
/// * `dim` - The row width, i.e. the length of the first row, or `0` if `rows`
///   is empty.
/// * `num` - The number of rows, i.e. `rows.len()`.
pub(crate) fn flatten_rows<T: Clone>(rows: &[Vec<T>]) -> (Vec<T>, usize, usize) {
    let dim = rows.first().map(|r| r.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(rows.len() * dim);
    for r in rows {
        flat.extend_from_slice(r);
    }
    (flat, dim, rows.len())
}

/// Simply put, this turns row-major 1D data into column-major 1D data. 
///
/// # Arguments
///
/// * `flat` - Flattened row-major input with logical shape `[num][dim]`, where
///   `flat[q * dim + k]` is element `[q][k]`.
/// * `dim` - Number of columns in the logical `[num][dim]` matrix, i.e. the row
///   width.
/// * `num` - Number of rows in the logical `[num][dim]` matrix.
///
/// # Returns
///
/// A `Vec<T>` containing the flattened column-major transpose with logical
/// shape `[dim][num]`, where element `[k][q]` is stored at `k * num + q`. The
/// returned vector has the same length as `flat`.
pub(crate) fn transpose<T: Clone + Default>(flat: &[T], dim: usize, num: usize) -> Vec<T> {
    let mut t = vec![T::default(); flat.len()];
    for q in 0..num {
        for k in 0..dim {
            t[k * num + q] = flat[q * dim + k].clone();
        }
    }
    t
}
