use std::fmt::Display;

use rand::rngs::ThreadRng;

use crate::math::uniform_n;

pub trait VecOps {
    fn sum(&self) -> f64;
    fn add(&mut self, vec: &[f64]) -> &mut [f64];
    fn add_scalar(&mut self, scalar: f64) -> &mut [f64];
    fn sub(&mut self, vec: &[f64]) -> &mut [f64];
    fn sub_scalar(&mut self, scalar: f64) -> &mut [f64];
    fn mult(&mut self, vec: &[f64]) -> &mut [f64];
    fn mult_scalar(&mut self, scalar: f64) -> &mut [f64];
    fn div(&mut self, vec: &[f64]) -> &mut [f64];
    fn div_scalar(&mut self, scalar: f64) -> &mut [f64];
}

pub fn apply<F>(this: &mut [f64], mut f: F) -> &mut [f64]
where
    F: FnMut(f64) -> f64,
{
    for x in this.iter_mut() {
        *x = f(*x);
    }

    this
}

pub fn apply_vec<'a, 'b, F>(this: &'a mut [f64], vec: &'b [f64], mut f: F) -> &'a mut [f64]
where
    F: FnMut(f64, f64) -> f64,
{
    assert!(this.len() == vec.len());

    for (this, &that) in this.iter_mut().zip(vec.iter()) {
        *this = f(*this, that);
    }

    this
}

impl VecOps for [f64] {
    fn sum(&self) -> f64 {
        self.iter().fold(0.0, |a, b| a + b)
    }

    fn add_scalar(&mut self, scalar: f64) -> &mut Self {
        apply(self, |x| x + scalar)
    }

    fn sub_scalar(&mut self, scalar: f64) -> &mut Self {
        apply(self, |x| x - scalar)
    }

    fn mult_scalar(&mut self, scalar: f64) -> &mut Self {
        apply(self, |x| x * scalar)
    }

    fn div_scalar(&mut self, scalar: f64) -> &mut Self {
        apply(self, |x| x / scalar)
    }

    fn add(&mut self, vec: &[f64]) -> &mut Self {
        apply_vec(self, vec, |a, b| a + b)
    }

    fn sub(&mut self, vec: &[f64]) -> &mut Self {
        apply_vec(self, vec, |a, b| a + b)
    }

    fn mult(&mut self, vec: &[f64]) -> &mut Self {
        apply_vec(self, vec, |this, that| this * that)
    }

    fn div(&mut self, vec: &[f64]) -> &mut Self {
        apply_vec(self, vec, |this, that| this / that)
    }
}

#[derive(Debug, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Display for Matrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let max_cols = 10;

        writeln!(f, "{} x {}", self.rows, self.cols)?;

        for i in 0..self.rows {
            write!(f, "[ ")?;

            let col_range: Vec<Option<usize>> = if self.cols > max_cols {
                let mut r = (0..max_cols - 1).map(|i| Some(i)).collect::<Vec<_>>();

                r.push(None);
                r.push(Some(self.cols - 1));

                r
            } else {
                (0..self.cols).map(|i| Some(i)).collect::<Vec<_>>()
            };

            for (idx, maybe_j) in col_range.iter().enumerate() {
                match *maybe_j {
                    Some(j) => {
                        let val = self.at(i, j);

                        if val < 0.0 {
                            write!(f, "{:.3}", self.at(i, j))?;
                        } else {
                            write!(f, " {:.3}", self.at(i, j))?;
                        }
                    }
                    None => {
                        write!(f, "...")?;
                    }
                }

                if idx < col_range.len() - 1 {
                    write!(f, ", ")?;
                }
            }

            writeln!(f, " ]")?;
        }

        Ok(())
    }
}

impl Matrix {
    pub fn new_zero(rows: usize, cols: usize) -> Self {
        Matrix::new_fill(rows, cols, 0.0)
    }

    pub fn new_fill(rows: usize, cols: usize, val: f64) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![val; rows * cols],
        }
    }

    pub fn new_uniform_rng(
        rows: usize,
        cols: usize,
        low: f64,
        high: f64,
        rng: &mut ThreadRng,
    ) -> Self {
        Matrix::new(
            rows,
            cols,
            uniform_n(rows * cols, low, high, rng).as_slice(),
        )
    }

    pub fn new(rows: usize, cols: usize, data: &[f64]) -> Self {
        Matrix {
            rows,
            cols,
            data: data.to_owned(),
        }
    }

    pub fn fill(&mut self, fill: f64) -> &mut Self {
        self.data.fill(fill);
        self
    }

    pub fn dim(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn at(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    pub fn at_mut(&mut self, row: usize, col: usize) -> &mut f64 {
        &mut self.data[row * self.cols + col]
    }

    pub fn raw(&self) -> &[f64] {
        self.data.as_slice()
    }

    pub fn raw_mut(&mut self) -> &mut [f64] {
        self.data.as_mut_slice()
    }

    pub fn row(&self, row: usize) -> &[f64] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.data[row * self.cols..(row + 1) * self.cols]
    }

    pub fn add_scalar(&mut self, scalar: f64) -> &mut Self {
        self.apply(|x| x + scalar)
    }

    pub fn sub_scalar(&mut self, scalar: f64) -> &mut Self {
        self.apply(|x| x - scalar)
    }

    pub fn mult_scalar(&mut self, scalar: f64) -> &mut Self {
        self.apply(|x| x * scalar)
    }

    pub fn div_scalar(&mut self, scalar: f64) -> &mut Self {
        self.apply(|x| x / scalar)
    }

    pub fn add(&mut self, mtx: &Matrix) -> &mut Self {
        self.apply_mtx(mtx, |x, y| x + y)
    }

    pub fn sub(&mut self, mtx: &Matrix) -> &mut Self {
        self.apply_mtx(mtx, |x, y| x - y)
    }

    pub fn mult(&mut self, mtx: &Matrix) -> &mut Self {
        self.apply_mtx(mtx, |x, y| x * y)
    }

    pub fn transpose(&mut self) -> &mut Self {
        let rows = self.rows;
        let cols = self.cols;

        let mut transposed: Vec<f64> = Vec::with_capacity(self.data.len());

        for new_row in 0..cols {
            for new_col in 0..rows {
                transposed.push(self.at(new_col, new_row));
            }
        }

        self.cols = rows;
        self.rows = cols;
        self.data = transposed;

        self
    }

    pub fn mat_mul(&self, mtx: &Matrix) -> Self {
        let dim_n = self.rows;
        let dim_k = mtx.cols;

        // Assert valid matrix multiplication dimensions
        assert!(mtx.rows == self.cols);

        let mut out = Matrix::new_zero(dim_n, dim_k);

        // Matrix multiplication algorithm
        // Try not to stare at it too hard
        for i in 0..dim_n {
            let a_row = self.row(i);
            let out_row = out.row_mut(i);

            for (k, &a_ik) in a_row.iter().enumerate() {
                let b_row = mtx.row(k);

                // out[i][..] += a[i][k] * b[k][..]
                for (o, &b_kj) in out_row.iter_mut().zip(b_row) {
                    *o += a_ik * b_kj;
                }
            }
        }

        out
    }

    pub fn reshape(&mut self, rows: usize, cols: usize) -> &mut Self {
        assert_eq!(
            rows * cols,
            self.data.len(),
            "Cannot reshape {} items to a {rows} x {cols} Matrix",
            self.data.len()
        );

        self.rows = rows;
        self.cols = cols;
        self
    }

    /// Apply a monadic element-wise operation to every element in the matrix
    pub fn apply<F>(&mut self, mut f: F) -> &mut Self
    where
        F: FnMut(f64) -> f64,
    {
        for x in self.data.iter_mut() {
            *x = f(*x);
        }

        self
    }

    /// Apply a dyadic operation to a pairwise union of this matrix and an input matrix
    pub fn apply_mtx<F>(&mut self, mtx: &Matrix, mut f: F) -> &mut Self
    where
        F: FnMut(f64, f64) -> f64,
    {
        // Pairwise operations only make sense when the matrices are of the same shape
        // Otherwise, panic.
        assert!(self.dim() == mtx.dim());

        for (this, &that) in self.data.iter_mut().zip(mtx.data.iter()) {
            *this = f(*this, that);
        }

        self
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn build_fixture_matrix() -> Matrix {
        Matrix::new(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    }

    #[test]
    fn it_gets_data_from_row_and_column() {
        let mtx = build_fixture_matrix();

        assert_eq!(mtx.at(0, 0), 1.0);
        assert_eq!(mtx.at(1, 1), 5.0);
        assert_eq!(mtx.at(2, 2), 9.0);
        assert_eq!(mtx.at(0, 2), 3.0);
    }

    #[test]
    fn it_can_mutate_data_at_row_and_column() {
        let mut mtx = build_fixture_matrix();

        *mtx.at_mut(0, 2) = 42.0;

        assert_eq!(mtx.at(0, 2), 42.0);
    }

    #[test]
    fn it_can_do_scalar_operations() {
        let mut mtx = build_fixture_matrix();

        mtx.add_scalar(4.0)
            .mult_scalar(2.0)
            .sub_scalar(2.0)
            .div_scalar(2.0);

        // Position (0, 1) = 2
        // (((2 + 4) * 2) - 2) / 2 = 5
        assert_eq!(mtx.at(0, 1), 5.0);

        // Position (1, 2) = 6
        // (((6 + 4) * 2) - 2) / 2 = 9
        assert_eq!(mtx.at(1, 2), 9.0);
    }

    #[test]
    // This test doesn't assert anything; it just pretty prints an example
    // Run cargo test -- --show-output to see test output
    fn it_pretty_prints_matrices() {
        let mut mtx = build_fixture_matrix();

        // Negative signs shouldn't throw off the alignment
        *mtx.at_mut(1, 1) *= -1.0;

        println!("{}", mtx);
    }

    #[test]
    fn it_operates_on_row_vectors() {
        let mut mtx = build_fixture_matrix();
        let row = mtx.row_mut(0);

        row.add_scalar(4.0)
            .mult_scalar(2.0)
            .sub_scalar(2.0)
            .div_scalar(2.0);

        assert_eq!(mtx.at(0, 1), 5.0);
        assert_eq!(mtx.at(1, 2), 6.0);
    }

    #[test]
    fn it_operates_pairwise_on_row_vectors() {
        let mut mtx = build_fixture_matrix();

        mtx.row_mut(0).add(&[1.0, 2.0, 3.0]);

        assert_eq!(mtx.at(0, 0), 2.0);
        assert_eq!(mtx.at(0, 1), 4.0);
        assert_eq!(mtx.at(0, 2), 6.0);
    }

    #[test]
    fn it_matrix_multiplies() {
        let a = Matrix::new(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::new(2, 2, &[5.0, 6.0, 7.0, 8.0]);

        let result = a.mat_mul(&b);

        println!("{result}");

        assert_eq!(result.at(0, 0), 19.0);
        assert_eq!(result.at(0, 1), 22.0);
        assert_eq!(result.at(1, 0), 43.0);
        assert_eq!(result.at(1, 1), 50.0);
    }

    #[test]
    fn it_transposes() {
        let mut mtx = Matrix::new(2, 1, &[1.0, 2.0]);

        mtx.transpose();

        assert_eq!(mtx.dim(), (1, 2));
        assert_eq!(mtx.at(0, 0), 1.0);
        assert_eq!(mtx.at(0, 1), 2.0);
    }
}
