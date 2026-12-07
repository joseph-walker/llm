use crate::{autograd::Tape, matrix::Matrix};

#[derive(Debug)]
pub struct Adam {
    m: Vec<Matrix>,
    v: Vec<Matrix>,
    t: i32,
    parameter_handles: Vec<usize>,
    learning_rate: f64,
}

impl Adam {
    pub fn new(tape: &Tape, parameters_handles: &[usize], learning_rate: f64) -> Self {
        let mut m: Vec<Matrix> = Vec::new();
        let mut v: Vec<Matrix> = Vec::new();

        for i in parameters_handles.iter() {
            let (rows, cols) = tape.value(*i).dim();

            m.push(Matrix::new_zero(rows, cols));
            v.push(Matrix::new_zero(rows, cols));
        }

        Adam {
            m,
            v,
            t: 0,
            parameter_handles: parameters_handles.to_owned(),
            learning_rate,
        }
    }

    pub fn step(&mut self, tape: &mut Tape, gradient_scale: f64) {
        self.t += 1;

        for handle in self.parameter_handles.iter() {
            let m = &mut self.m[*handle];
            let v = &mut self.v[*handle];
            let (value, gradient) = tape.parameter_mut(*handle);

            assert_eq!(m.dim(), value.dim());
            assert_eq!(v.dim(), value.dim());

            // ADAM optimzation secret sauce
            for row in 0..value.rows() {
                for col in 0..value.cols() {
                    let g = gradient.at(row, col) * gradient_scale;

                    *m.at_mut(row, col) = 0.9 * m.at(row, col) + 0.1 * g;
                    *v.at_mut(row, col) = 0.999 * v.at(row, col) + 0.001 * g * g;

                    let m_hat = m.at(row, col) / (1.0 - f64::powi(0.9, self.t));
                    let v_hat = v.at(row, col) / (1.0 - f64::powi(0.999, self.t));

                    *value.at_mut(row, col) -=
                        self.learning_rate * m_hat / (f64::sqrt(v_hat) + 1e-8);
                }
            }
        }
    }
}
