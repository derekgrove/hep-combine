//! Matrices as plain slices.

use nalgebra::DMatrix;

/// The columns of a matrix. (An iterator over the elements of a column of `nalgebra` allows for gaps between them,
/// which makes a loop over it some ten times slower.)
pub(crate) fn columns(matrix: &DMatrix<f64>) -> impl Iterator<Item = &[f64]> {
    let n = matrix.nrows();
    (0..matrix.ncols()).map(move |c| &matrix.as_slice()[c * n..(c + 1) * n])
}
