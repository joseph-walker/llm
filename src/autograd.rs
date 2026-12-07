use crate::math::softmax;
use crate::matrix::{Matrix, VecOps as _};

#[derive(Debug, Clone)]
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
    Reshape(usize),

    /// Argument is a handle
    Transpose(usize),

    /// Argument 0 is a handle
    Scale(usize, f64),

    /// Argument is a handle
    CausalSoftmax(usize),

    /// Argument is a handle
    Norm(usize),
}

#[derive(Debug, Clone)]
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

    /// Merges the gradients of a list of tapes into the source tape
    /// Intended to be used after forking a training batch
    pub fn merge_gradients(&mut self, tapes: &[Tape]) {
        for tape in tapes.iter() {
            for i in 0..self.values.len() {
                let grad = &mut self.gradients[i];

                // The values and gradients can only be merged in if they match dimensions
                assert_eq!(grad.dim(), tape.gradients[i].dim());

                grad.add(&tape.gradients[i]);
            }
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

        assert_eq!(
            logits.rows(),
            targets.len(),
            "Mismatch in logits and targets"
        );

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

    /// Computes the causal softmax for an attention matrix, ie. a masked softmax
    ///
    /// Given:
    /// [1, 2, 3]
    /// [4, 5, 6]
    /// [7, 8, 9]
    ///
    /// The causal softmax of each row is the lower left diagonal mask of the input
    /// matrix softmax'ed:
    /// [1.0, 0.00, 0.00]
    /// [0.2, 0.70, 0.00]
    /// [0.1, 0.24, 0.66]
    pub fn causal_softmax(&mut self, handle: usize) -> usize {
        let mtx = self.value(handle);
        let (rows, cols) = mtx.dim();

        // Causal softmax is a diagonal operation so is only valid for square matrices
        assert_eq!(rows, cols);

        let mut cs = Matrix::new_zero(rows, cols);

        for i in 0..rows {
            let mask = &mtx.row(i)[0..=i];
            let soft = softmax(mask);

            // Set each element in the row to the softmax mask
            // Unset values will be zero-initialized by default
            for j in 0..=i {
                *cs.at_mut(i, j) = soft[j];
            }
        }

        self.push(cs, NodeOrigin::CausalSoftmax(handle))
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

    pub fn transpose(&mut self, handle: usize) -> usize {
        let mut mtx = self.values[handle].clone();

        mtx.transpose();

        self.push(mtx, NodeOrigin::Transpose(handle))
    }

    pub fn scale(&mut self, handle: usize, factor: f64) -> usize {
        let mut mtx = self.values[handle].clone();

        mtx.mult_scalar(factor);

        self.push(mtx, NodeOrigin::Scale(handle, factor))
    }

    pub fn rms_norm(&mut self, handle: usize) -> usize {
        let mut mtx = self.values[handle].clone();

        for row in 0..mtx.rows() {
            let n = mtx.cols() as f64;
            let mean_square = mtx.row(row).iter().map(|x| f64::powi(*x, 2)).sum::<f64>() / n;
            let r = f64::sqrt(mean_square + 1e-5);

            for col in 0..mtx.cols() {
                *mtx.at_mut(row, col) = mtx.at(row, col) / r;
            }
        }

        self.push(mtx, NodeOrigin::Norm(handle))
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

                    // In place transposition & multiplication - grad * B_transpose
                    let a_grad = &mut gradients[*handle_a];
                    for i in 0..dim_n {
                        let g_row = g.row(i);
                        let a_grad_row = a_grad.row_mut(i);

                        for (k, slot) in a_grad_row.iter_mut().enumerate() {
                            // a_grad[i][k] += g[i][..] . b[k][..]
                            *slot += g_row.iter().zip(b.row(k)).map(|(x, y)| x * y).sum::<f64>();
                        }
                    }

                    // In place transposition & multiplication - A_transpose * grad
                    let b_grad = &mut gradients[*handle_b];
                    for i in 0..dim_n {
                        let g_row = g.row(i);

                        for (k, &a_ik) in a.row(i).iter().enumerate() {
                            // b_grad[k][..] += a[i][k] * g[i][..]
                            for (slot, &g_ij) in b_grad.row_mut(k).iter_mut().zip(g_row) {
                                *slot += a_ik * g_ij;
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

                // Backwards is passing the gradient back in the original, untransposed
                // shape
                NodeOrigin::Transpose(handle) => {
                    let grad = &mut gradients[*handle];

                    for r in 0..g.rows() {
                        for c in 0..g.cols() {
                            // Propagate the gradient back in the reverse transposed shape
                            *grad.at_mut(c, r) += g.at(r, c);
                        }
                    }
                }

                // Backwards propagating the Scale operation scales the current node's gradient
                // by the same factor then passes it back
                NodeOrigin::Scale(handle, factor) => {
                    let grad = &mut gradients[*handle];

                    grad.apply_mtx(g, |a, b| a + factor * b);
                }

                // Backwards propagation of the causal softmax is the derivate of the softmax,
                // but applied only to the triangle mask
                NodeOrigin::CausalSoftmax(handle) => {
                    let out_value = &self.values[i];
                    let grad = &mut gradients[*handle];

                    for row_id in 0..g.rows() {
                        let mut s = 0.0;

                        for mask in 0..=row_id {
                            s += g.at(row_id, mask) * out_value.at(row_id, mask);
                        }

                        for j in 0..=row_id {
                            *grad.at_mut(row_id, j) +=
                                out_value.at(row_id, j) * (g.at(row_id, j) - s);
                        }
                    }
                }

                NodeOrigin::Norm(handle) => {
                    let input = &self.values[*handle];
                    let output = &self.values[i];
                    let grad = &mut gradients[*handle];

                    let n = input.cols() as f64;

                    for row in 0..input.rows() {
                        let mean_square =
                            input.row(row).iter().map(|&x| f64::powi(x, 2)).sum::<f64>() / n;
                        let r = f64::sqrt(mean_square + 1e-5);

                        let mut dot = 0.0;

                        for col in 0..input.cols() {
                            dot += g.at(row, col) * output.at(row, col);
                        }

                        for col in 0..input.cols() {
                            let direct = g.at(row, col);
                            let indirect = output.at(row, col) * dot / n;

                            *grad.at_mut(row, col) += (direct - indirect) / r;
                        }
                    }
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

    /// Truncate & Reset
    pub fn rewind(&mut self, keep: usize) {
        self.truncate(keep);
        self.reset_gradients();
    }

    /// Drop all nodes after a specific handle
    pub fn truncate(&mut self, keep: usize) {
        self.values.truncate(keep);
        self.gradients.truncate(keep);
        self.origins.truncate(keep);
    }

    /// Reset all gradients to 0
    pub fn reset_gradients(&mut self) {
        for gradient in self.gradients.iter_mut() {
            gradient.fill(0.0);
        }
    }

    /// Return a mutable reference to the given handle's value along with its
    /// gradient for manual gradient updates (i.e. ADAM Optimization)
    pub fn parameter_mut(&mut self, handle: usize) -> (&mut Matrix, &Matrix) {
        (&mut self.values[handle], &self.gradients[handle])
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

    #[test]
    fn causal_softmax() {
        let mut tape = Tape::new();

        let mtx = tape.leaf(Matrix::new(3, 3, &[1.0; 9]));
        let cs = tape.causal_softmax(mtx);

        let cs_value = tape.value(cs);

        assert_close(cs_value.at(0, 0), 1.0);
        assert_close(cs_value.at(1, 0), 0.5);
        assert_close(cs_value.at(2, 0), 1.0 / 3.0);
        assert_close(cs_value.at(0, 2), 0.0);
        assert_close(cs_value.at(1, 2), 0.0);
    }

    #[test]
    fn transposition_gradients() {
        let mut tape = Tape::new();

        let u = tape.leaf(Matrix::new(1, 3, &[1.0, 2.0, 3.0]));
        let v = tape.leaf(Matrix::new(1, 3, &[4.0, 5.0, 6.0]));

        let u_trans = tape.transpose(u);
        let p = tape.mat_mul(v, u_trans);

        let p_val = tape.value(p);

        assert_eq!(p_val.at(0, 0), 32.0);

        tape.backward(p);

        let grad_u = tape.gradient(u);
        let grad_v = tape.gradient(v);

        assert_close(grad_u.at(0, 0), 4.0);
        assert_close(grad_u.at(0, 1), 5.0);
        assert_close(grad_v.at(0, 0), 1.0);
        assert_close(grad_v.at(0, 1), 2.0);
    }

    #[test]
    fn cross_entropy_scale() {
        let mut tape = Tape::new();

        let mtx = tape.leaf(Matrix::new(2, 3, &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0]));
        let sca = tape.scale(mtx, 0.5);
        let ce = tape.cross_entropy(sca, &[0, 2]);

        tape.backward(ce);

        let loss = tape.value(ce).at(0, 0);

        assert_close(loss, 1.407606);

        let grad = tape.gradient(mtx);

        assert_close(grad.at(0, 0), -0.227492);
        assert_close(grad.at(0, 1), 0.061182);
        assert_close(grad.at(1, 0), 0.022508);
        assert_close(grad.at(1, 1), 0.061182);
    }

    #[test]
    fn norm_gradient() {
        let mut tape = Tape::new();

        let x = tape.leaf(Matrix::new(1, 2, &[3.0, 4.0]));
        let v = tape.leaf(Matrix::new(2, 1, &[1.0, 0.0]));
        let norm = tape.rms_norm(x);
        let mult = tape.mat_mul(norm, v);

        assert_close(tape.value(mult).at(0, 0), 0.848528);

        tape.backward(mult);

        let grad = tape.gradient(x);

        assert_close(grad.at(0, 0), 0.181019);
        assert_close(grad.at(0, 1), -0.135765);
    }
}
