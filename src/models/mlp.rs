use crate::autograd::Tape;
use crate::math::uniform_n;
use crate::matrix::Matrix;

#[derive(Debug)]
pub struct MLPHyperParameters {
    pub context_length: usize,
    pub embedding_size: usize,
    pub hidden_size: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
}

#[derive(Debug)]
pub struct MLP {
    tape: Tape,
    checkpoint: usize,
    e: usize,
    w1: usize,
    w2: usize,
    hyper_parameters: MLPHyperParameters,
}

/// Multi-Layer Perceptron
/// AKA Feed-Forward Neural Network
impl MLP {
    pub fn new(hyper_parameters: MLPHyperParameters, vocab_size: usize) -> Self {
        // Model Parameters
        let e = Matrix::new(
            vocab_size,
            hyper_parameters.embedding_size,
            uniform_n(
                vocab_size * hyper_parameters.embedding_size,
                -1.0,
                1.0,
                &mut rand::rng(),
            )
            .as_slice(),
        );

        let w1 = {
            let rows = hyper_parameters.context_length * hyper_parameters.embedding_size;
            let cols = hyper_parameters.hidden_size;
            let dims = rows * cols;

            Matrix::new(
                rows,
                cols,
                uniform_n(dims, -1.0, 1.0, &mut rand::rng())
                    .into_iter()
                    .map(|x| x / f64::sqrt(rows as f64))
                    .collect::<Vec<_>>()
                    .as_slice(),
            )
        };

        let w2 = {
            let rows = hyper_parameters.hidden_size;
            let cols = vocab_size;
            let dims = rows * cols;

            Matrix::new(
                rows,
                cols,
                uniform_n(dims, -1.0, 1.0, &mut rand::rng())
                    .into_iter()
                    .map(|x| (x / f64::sqrt(rows as f64)) / 10.0)
                    .collect::<Vec<_>>()
                    .as_slice(),
            )
        };

        let mut tape = Tape::new();

        let e = tape.leaf(e);
        let w1 = tape.leaf(w1);
        let w2 = tape.leaf(w2);

        let checkpoint = tape.checkpoint();

        MLP {
            tape,
            e,
            w1,
            w2,
            checkpoint,
            hyper_parameters,
        }
    }

    fn logits(&mut self, contexts: &[usize]) -> usize {
        let examples = contexts.len() / self.hyper_parameters.context_length;

        // Get the embedddings for the training token contexts (.e.g "wha", expects "l")
        let embeddings_handle = self.tape.rows(self.e, &contexts);

        // Reshape the embeddings so the model consumes all of them at once;
        // 3 token embeddings is 3 rows; it needs to be 1 row.
        let concat_handle = self.tape.reshape(
            embeddings_handle,
            examples,
            self.hyper_parameters.context_length * self.hyper_parameters.embedding_size,
        );

        // Construct an intermediate hidden layer with a tanh activation
        let hidden_handle = self.tape.mat_mul(concat_handle, self.w1);
        let activation_handle = self.tape.tanh(hidden_handle);

        // Construct a logits layer
        let logits_handle = self.tape.mat_mul(activation_handle, self.w2);

        logits_handle
    }

    pub fn train(&mut self, contexts: &[usize], targets: &[usize]) -> f64 {
        let lr = self.hyper_parameters.learning_rate;

        let logits = self.logits(contexts);
        let loss = self.tape.cross_entropy(logits, targets);

        let loss_value = self.tape.value(loss).at(0, 0);

        self.tape.backward(loss);

        self.tape.learn(self.e, lr);
        self.tape.learn(self.w1, lr);
        self.tape.learn(self.w2, lr);

        self.tape.rewind(self.checkpoint);

        loss_value
    }

    pub fn next_token_probs(&mut self, context: &[usize]) -> Vec<f64> {
        let logits = self.logits(context);

        Vec::from(self.tape.value(logits).row(0))
    }
}

