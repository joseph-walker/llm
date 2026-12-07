use crate::adam::Adam;
use crate::autograd::Tape;
use crate::math::softmax;
use crate::matrix::Matrix;

#[derive(Debug)]
pub struct TransformerHyperParameters {
    pub sequence_len: usize,   // T
    pub embedding_size: usize, // D
    pub learning_rate: f64,
}

#[derive(Debug)]
pub struct Transformer {
    tape: Tape,
    checkpoint: usize,
    e: usize,
    p: usize,
    w_out: usize,
    w_q: usize,
    w_k: usize,
    w_v: usize,
    w_1: usize,
    w_2: usize,
    hyper_parameters: TransformerHyperParameters,
    adam: Adam,
}

impl Transformer {
    pub fn new(hyper_parameters: TransformerHyperParameters, vocab_size: usize) -> Self {
        // Model Parameters
        let e = Matrix::new_uniform_rng(
            vocab_size,
            hyper_parameters.embedding_size,
            -0.1,
            0.1,
            &mut rand::rng(),
        );

        let p = Matrix::new_uniform_rng(
            hyper_parameters.sequence_len,
            hyper_parameters.embedding_size,
            -0.1,
            0.1,
            &mut rand::rng(),
        );

        let d = hyper_parameters.embedding_size;

        let w_out = Transformer::w_matrix(hyper_parameters.embedding_size, vocab_size);
        let w_q = Transformer::w_matrix(d, d);
        let w_k = Transformer::w_matrix(d, d);
        let w_v = Transformer::w_matrix(d, d);
        let w_1 = Transformer::w_matrix(d, 4 * d);
        let w_2 = Transformer::w_matrix(4 * d, d);

        let mut tape = Tape::new();

        let e = tape.leaf(e);
        let p = tape.leaf(p);
        let w_out = tape.leaf(w_out);
        let w_q = tape.leaf(w_q);
        let w_k = tape.leaf(w_k);
        let w_v = tape.leaf(w_v);
        let w_1 = tape.leaf(w_1);
        let w_2 = tape.leaf(w_2);

        let checkpoint = tape.checkpoint();

        let adam = Adam::new(
            &tape,
            &[e, p, w_out, w_q, w_k, w_v, w_1, w_2],
            hyper_parameters.learning_rate,
        );

        Transformer {
            tape,
            checkpoint,
            e,
            p,
            w_out,
            w_q,
            w_k,
            w_v,
            w_1,
            w_2,
            hyper_parameters,
            adam,
        }
    }

    fn w_matrix(rows: usize, cols: usize) -> Matrix {
        let d = f64::sqrt(rows as f64);

        Matrix::new_uniform_rng(rows, cols, -1.0 / d, 1.0 / d, &mut rand::rng())
    }

    fn logits(&mut self, tokens: &[usize]) -> usize {
        assert!(tokens.len() <= self.hyper_parameters.sequence_len);

        let ns: Vec<usize> = (0..tokens.len()).collect();

        // Embedding Block
        let token_embeddings = self.tape.rows(self.e, tokens);
        let position_embeddings = self.tape.rows(self.p, &ns);
        let combined = self.tape.add(token_embeddings, position_embeddings);

        // Attention Block
        let combined_norm = self.tape.rms_norm(combined);
        let queries = self.tape.mat_mul(combined_norm, self.w_q);
        let keys = self.tape.mat_mul(combined_norm, self.w_k);
        let values = self.tape.mat_mul(combined_norm, self.w_v);
        let keys_trans = self.tape.transpose(keys);
        let scores = self.tape.mat_mul(queries, keys_trans);
        let scores_scaled = self.tape.scale(
            scores,
            1.0 / (self.hyper_parameters.embedding_size as f64).sqrt(),
        );
        let weights = self.tape.causal_softmax(scores_scaled);
        let attended = self.tape.mat_mul(weights, values);
        let attention_resid = self.tape.add(combined, attended);

        // MLP Block
        let attention_resid_norm = self.tape.rms_norm(attention_resid);
        let expanded = self.tape.mat_mul(attention_resid_norm, self.w_1);
        let activation = self.tape.tanh(expanded);
        let projected = self.tape.mat_mul(activation, self.w_2);
        let output = self.tape.add(attention_resid, projected);

        let output_norm = self.tape.rms_norm(output);
        self.tape.mat_mul(output_norm, self.w_out)
    }

    pub fn train(&mut self, batch: Vec<(&[usize], &[usize])>) -> f64 {
        let mut total: f64 = 0.0;

        let b = batch.len() as f64;

        for (tokens, targets) in batch.into_iter() {
            let logits = self.logits(tokens);
            let loss = self.tape.cross_entropy(logits, targets);

            self.tape.backward(loss);

            total += self.tape.value(loss).at(0, 0);

            self.tape.truncate(self.checkpoint);
        }

        self.adam.step(&mut self.tape, 1.0 / b);

        self.tape.reset_gradients();

        total / b
    }

    pub fn loss(&mut self, batch: &Vec<(&[usize], &[usize])>) -> f64 {
        let mut total: f64 = 0.0;

        let b = batch.len() as f64;

        for (tokens, targets) in batch.into_iter() {
            let logits = self.logits(tokens);
            let loss = self.tape.cross_entropy(logits, targets);

            total += self.tape.value(loss).at(0, 0);

            self.tape.truncate(self.checkpoint);
        }

        total / b
    }

    pub fn next_token_probs(&mut self, tokens: &[usize]) -> Vec<f64> {
        let start = tokens
            .len()
            .saturating_sub(self.hyper_parameters.sequence_len);
        let context = &tokens[start..];
        let logits = self.logits(context);
        let probs = softmax(self.tape.value(logits).row(context.len() - 1));

        self.tape.truncate(self.checkpoint);

        probs
    }
}
