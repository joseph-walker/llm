use crate::math::softmax;
use crate::matrix::{Matrix, VecOps as _};

#[derive(Debug)]
enum NodeOrigin {
    /// A Leaf node is an input to an equation - the independent variable
    /// Leaf nodes do not propagate backward
    Leaf,

    /// Argument 0 is a handle, argument 1 is a Vec<row_index>
    Rows(usize, Vec<usize>),

    /// Argument 0 is a handle, argument 1 is a Vec<col_index>
    CrossEntropy(usize, Vec<usize>),

    /// Both arguments are handles
    MatMul(usize, usize),

    /// Both arguments are handles
    Add(usize, usize),

    /// Argument is a handle
    Tanh(usize),

    /// Argument is a handle
    Reshape(usize)
}

#[derive(Debug)]
pub struct Tape {
    values: Vec<Matrix>,
    gradients: Vec<Matrix>,
    origins: Vec<NodeOrigin>,
}

impl Tape {
    pub fn new() -> Self {
        Tape {
            values: Vec::new(),
            gradients: Vec::new(),
            origins: Vec::new(),
        }
    }

    pub fn leaf(&mut self, mtx: Matrix) -> usize {
        self.push(mtx, NodeOrigin::Leaf)
    }

    /// Constructs a new Matrix of N rows by using the row numbers provided by indices
    /// as the rows of the new Matrix. The same row can be sampled multiple times.
    ///
    /// Given:
    /// [1, 2, 3]
    /// [4, 5, 6]
    /// [7, 8, 9]
    ///
    /// Calling `rows(mtx, [0, 0, 2, 1])` would result in:
    /// [1, 2, 3]
    /// [1, 2, 3]
    /// [7, 8, 9]
    /// [4, 5, 6]
    pub fn rows(&mut self, handle: usize, indices: &[usize]) -> usize {
        let mtx = self.value(handle);
        let (_, cols) = mtx.dim();

        let mut data: Vec<f64> = Vec::new();

        for i in indices {
            data.extend(mtx.row(*i));
        }

        self.push(
            Matrix::new(indices.len(), cols, &data),
            NodeOrigin::Rows(handle, Vec::from(indices)),
        )
    }

    /// Computes the cross-entropy loss of the given Matrix.
    ///
    /// Given:
    /// [1, 2, 3]
    /// [4, 5, 6]
    /// [7, 8, 9]
    ///
    /// The cross-entropy operation computes the softmax() of each row, then uses the
    /// given targets to calculate a running loss:
    ///
    /// softmax([1, 2, 3]) -> expected index [0] -> loss_a = -ln(softmax[0])
    /// softmax([4, 5, 6]) -> expected index [2] -> loss_b = -ln(softmax[2])
    /// softmax([7, 8, 9]) -> expected index [1] -> loss c = -ln(softmax[1])
    ///
    /// total_loss = (loss_a + loss_b + loss_c) / 3
    pub fn cross_entropy(&mut self, logits_handle: usize, targets: &[usize]) -> usize {
        let logits = self.value(logits_handle);

        assert_eq!(logits.rows(), targets.len(), "Mismatch in logits and targets");

        let mut total = 0.0;

        for r in 0..logits.rows() {
            let p = softmax(logits.row(r));

            total += -f64::ln(p[targets[r]]);
        }

        self.push(
            Matrix::new(1, 1, &[total / logits.rows() as f64]),
            NodeOrigin::CrossEntropy(logits_handle, targets.to_vec()),
        )
    }

    /// Computes the matrix multiplication of two given Matrices.
    pub fn mat_mul(&mut self, handle_a: usize, handle_b: usize) -> usize {
        let a = &self.values[handle_a];
        let b = &self.values[handle_b];

        let out = a.mat_mul(b);

        self.push(out, NodeOrigin::MatMul(handle_a, handle_b))
    }

    /// Add two matrices together
    pub fn add(&mut self, handle_a: usize, handle_b: usize) -> usize {
        // The node needs to own its value, and add() needs to mutate
        let mut a = self.values[handle_a].clone();

        a.add(&self.values[handle_b]);

        self.push(a, NodeOrigin::Add(handle_a, handle_b))
    }

    /// Compute tanh on every element of a matrix
    pub fn tanh(&mut self, handle: usize) -> usize {
        let mut mtx = self.values[handle].clone();

        mtx.apply(|x| x.tanh());

        self.push(mtx, NodeOrigin::Tanh(handle))
    }

    pub fn reshape(&mut self, handle: usize, rows: usize, cols: usize) -> usize {
        let mut mtx = self.values[handle].clone();

        mtx.reshape(rows, cols);

        self.push(mtx, NodeOrigin::Reshape(handle))
    }

    pub fn backward(&mut self, from: usize) {
        // Backward propagation must start from a scalar, i.e. a 1x1 Matrix
        assert_eq!(self.values[from].dim(), (1, 1));

        self.gradients[from].fill(1.0);

        for i in (0..=from).rev() {
            let (gradients, tail) = self.gradients.split_at_mut(i);
            let g = &tail[0];

            match &self.origins[i] {
                // Backward propagation of a Row operation forwards the current node's
                // gradients to the source rows of the parent node's gradient.
                //
                // If a Row operation referenced rows [0, 0, 2, 1] of a parent node:
                //
                // The first row is forwarded twice, because it was referenced twice:
                // Current Gradient, Row 0 -> Parent Gradient, Row 0
                // Current Gradient, Row 1 -> Parent Gradient, Row 0
                //
                // Then the last rows are forwarded:
                // Current Gradient, Row 2 -> Parent Gradient, Row 2
                // Current Gradient, Row 3 -> Parent Gradient, Row 1
                NodeOrigin::Rows(handle, indices) => {
                    let parent_grad = &mut gradients[*handle];

                    for (r, &target_row) in indices.iter().enumerate() {
                        parent_grad.row_mut(target_row).add(g.row(r));
                    }
                }

                // Backward propagation of a Cross Entropy operation computes the gradient
                // of the parent node by computing the predicted probabilities minus the correct
                // answer.
                //
                // For every row in the parent gradient:
                // 1) Compute the probability distribution of the columns, p
                // 2) Assign that probability as the corresponding gradient row, multiplied by a
                //    scaling factor
                // 3) For the correct answer in this row (target[row]), subtract 1 from the
                //    corresponding cell in the gradient
                NodeOrigin::CrossEntropy(handle, targets) => {
                    // Back propagation of a cross-entropy arm must be a scalar, i.e.
                    // a 1x1 Matrix
                    assert_eq!(g.dim(), (1, 1));

                    let logits_grad = &mut gradients[*handle];
                    let logits_value = &self.values[*handle];

                    // The gradient of the cross-entropy node, which is a scalar
                    let g = g.at(0, 0);

                    // The number of rows in the parent matrix
                    let b = logits_value.rows() as f64;

                    for r in 0..logits_value.rows() {
                        let p = softmax(logits_value.row(r));

                        for j in 0..logits_value.cols() {
                            // Parent gradient is p[r][j] scaled by g / b
                            *logits_grad.at_mut(r, j) += g * p[j] / b;
                        }

                        // Subract 1 from p[r][target] multiplied by the same scaling factor
                        // (which is just g / b)
                        *logits_grad.at_mut(r, targets[r]) -= g / b;
                    }
                }

                // Backward propagation of matrix multiplication is equal to the gradient of the
                // current node * the transposition of the multiplicand - this is the partial
                // derivate of matrix multiplication for a and b.
                //
                // grad[a] = grad * B_transpose
                // grad[b] = A_transpose * grad
                NodeOrigin::MatMul(handle_a, handle_b) => {
                    let a = &self.values[*handle_a];
                    let b = &self.values[*handle_b];

                    let dim_n = a.rows();
                    let dim_m = a.cols();
                    let dim_k = b.cols();

                    // In place transposition & multiplication - grad * B_transpose
                    let a_grad = &mut gradients[*handle_a];
                    for i in 0..dim_n {
                        for k in 0..dim_m {
                            for j in 0..dim_k {
                                *a_grad.at_mut(i, k) += g.at(i, j) * b.at(k, j);
                            }
                        }
                    }

                    // In place transposition & multiplication - A_transpose * grad
                    let b_grad = &mut gradients[*handle_b];
                    for i in 0..dim_n {
                        for k in 0..dim_m {
                            for j in 0..dim_k {
                                *b_grad.at_mut(k, j) += a.at(i, k) * g.at(i, j);
                            }
                        }
                    }
                }

                // Backward propagation of an Add operation simply adds the current
                // gradient to both parent nodes' gradients
                NodeOrigin::Add(handle_a, handle_b) => {
                    let a = &mut gradients[*handle_a];
                    a.add(g);

                    let b = &mut gradients[*handle_b];
                    b.add(g);
                }

                // Backward propagation of tanh is equal to the partial derivative
                // of tanh, which is sech^2 - equivalent to 1 - tanh^2
                NodeOrigin::Tanh(handle) => {
                    let mut mtx = self.values[i].clone();
                    let grad = &mut gradients[*handle];

                    // g * (1 - tanh^2)
                    mtx.apply(|x| 1.0 - x.powi(2));
                    mtx.mult(&g);

                    grad.add(&mtx);
                }

                // Backward on a reshape forwards this gradient to the parent, back in
                // the parent node's shape
                NodeOrigin::Reshape(handle) => {
                    let grad = &mut gradients[*handle];

                    // Propagate the reshaped gradient back to the raw representation
                    // of the parent gradient, ignoring dimensions
                    grad.raw_mut().add(g.raw());
                }

                NodeOrigin::Leaf => (),
            }
        }
    }

    fn push(&mut self, value: Matrix, origin: NodeOrigin) -> usize {
        let (rows, cols) = value.dim();

        self.values.push(value);
        self.gradients.push(Matrix::new_fill(rows, cols, 0.0));
        self.origins.push(origin);

        self.values.len() - 1
    }

    pub fn learn(&mut self, handle: usize, learning_rate: f64) {
        let gradient = &self.gradients[handle];

        self.values[handle].apply_mtx(gradient, |v, g| v - learning_rate * g);
    }

    pub fn checkpoint(&self) -> usize {
        self.values.len()
    }

    pub fn rewind(&mut self, keep: usize) {
        self.values.truncate(keep);
        self.gradients.truncate(keep);
        self.origins.truncate(keep);

        for gradient in self.gradients.iter_mut() {
            gradient.fill(0.0);
        }
    }

    pub fn value(&self, a: usize) -> &Matrix {
        &self.values[a]
    }

    pub fn gradient(&self, a: usize) -> &Matrix {
        &self.gradients[a]
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[track_caller]
    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 0.001,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn uniform_logits() {
        let mut tape = Tape::new();

        let l = tape.leaf(Matrix::new_zero(2, 4));
        let e = tape.cross_entropy(l, &[1, 3]);

        tape.backward(e);

        assert_close(tape.value(e).at(0, 0), 1.386294);

        let grad = tape.gradient(l);

        // Expected:
        // [ 0.125, -0.375,  0.125,  0.125 ]
        // [ 0.125,  0.125,  0.125, -0.375 ]
        assert_close(grad.at(0, 0), 0.125);
        assert_close(grad.at(0, 1), -0.375);
        assert_close(grad.at(0, 2), 0.125);
        assert_close(grad.at(1, 3), -0.375);
    }

    #[test]
    fn rows_feed_cross_entropy() {
        let mut tape = Tape::new();

        let w = tape.leaf(Matrix::new(
            3,
            3,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        ));
        let l = tape.rows(w, &[0, 0, 2]);
        let e = tape.cross_entropy(l, &[0, 2, 1]);

        tape.backward(e);

        assert_close(tape.value(e).at(0, 0), 1.407606);

        let grad = tape.gradient(w);

        // Expected:
        // [ -0.273313,  0.163152,  0.110161 ]
        // [  0.000000,  0.000000,  0.000000 ]
        // [  0.030010, -0.251757,  0.221747 ]
        assert_close(grad.at(0, 1), 0.163152);
        assert_close(grad.at(1, 0), 0.0);
        assert_close(grad.at(2, 0), 0.03001);
        assert_close(grad.at(2, 2), 0.221747);
    }

    #[test]
    fn mat_mult_backpropagation() {
        let mut tape = Tape::new();

        let a = tape.leaf(Matrix::new(1, 2, &[2.0, 3.0]));
        let b = tape.leaf(Matrix::new(2, 1, &[4.0, 5.0]));
        let m = tape.mat_mul(a, b);

        tape.backward(m);

        let grad_a = tape.gradient(a);
        let grad_b = tape.gradient(b);

        assert_close(grad_a.at(0, 0), 4.0);
        assert_close(grad_a.at(0, 1), 5.0);
        assert_close(grad_b.at(0, 0), 2.0);
        assert_close(grad_b.at(1, 0), 3.0);
    }

    #[test]
    fn add_operation() {
        let mut tape = Tape::new();

        let a = tape.leaf(Matrix::new(1, 1, &[2.0]));
        let b = tape.leaf(Matrix::new(1, 1, &[3.0]));
        let m = tape.add(a, b);

        tape.backward(m);

        let grad_a = tape.gradient(a);
        let grad_b = tape.gradient(b);

        assert_close(tape.value(m).at(0, 0), 5.0);
        assert_close(grad_a.at(0, 0), 1.0);
        assert_close(grad_b.at(0, 0), 1.0);
    }

    #[test]
    fn tanh_operation() {
        let mut tape = Tape::new();

        let a = tape.leaf(Matrix::new(1, 1, &[0.5]));
        let t = tape.tanh(a);

        tape.backward(t);

        let grad_a = tape.gradient(a);

        assert_close(tape.value(t).at(0, 0), 0.462117);
        assert_close(grad_a.at(0, 0), 0.786448);
    }

    #[test]
    fn reshape_cross_entropy() {
        let mut tape = Tape::new();

        let a = tape.leaf(Matrix::new(1, 6, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
        let r = tape.reshape(a, 2, 3);
        let e = tape.cross_entropy(r, &[0, 2]);

        tape.backward(e);

        assert_eq!(tape.gradient(r).dim(), (2, 3));
        assert_close(tape.value(e).at(0, 0), 1.407606);
        
        let grad = tape.gradient(a);

        assert_close(grad.at(0, 0), -0.454985);
        assert_close(grad.at(0, 1), 0.122364);
        assert_close(grad.at(0, 2), 0.332620);
    }
}
