use std::thread::{self, ScopedJoinHandle};

use crate::adam::Adam;
use crate::autograd::Tape;
use crate::math::softmax;
use crate::matrix::Matrix;

#[derive(Debug, Clone, Copy)]
struct Block {
    w_q: usize,
    w_k: usize,
    w_v: usize,
    w_1: usize,
    w_2: usize,
}

impl Block {
    pub fn forward(&self, tape: &mut Tape, x: usize, embedding_size: usize) -> usize {
        // Attention Block
        let combined_norm = tape.rms_norm(x);
        let queries = tape.mat_mul(combined_norm, self.w_q);
        let keys = tape.mat_mul(combined_norm, self.w_k);
        let values = tape.mat_mul(combined_norm, self.w_v);
        let keys_trans = tape.transpose(keys);
        let scores = tape.mat_mul(queries, keys_trans);
        let scores_scaled = tape.scale(scores, 1.0 / (embedding_size as f64).sqrt());
        let weights = tape.causal_softmax(scores_scaled);
        let attended = tape.mat_mul(weights, values);
        let attention_resid = tape.add(x, attended);

        // MLP Block
        let attention_resid_norm = tape.rms_norm(attention_resid);
        let expanded = tape.mat_mul(attention_resid_norm, self.w_1);
        let activation = tape.tanh(expanded);
        let projected = tape.mat_mul(activation, self.w_2);
        let output = tape.add(attention_resid, projected);

        output
    }
}

#[derive(Debug, Clone)]
pub struct TransformerHyperParameters {
    pub sequence_len: usize,   // T
    pub embedding_size: usize, // D
    pub learning_rate: f64,
    pub layers: usize,
}

#[derive(Debug, Clone, Copy)]
struct ParameterHandles {
    e: usize,
    p: usize,
    w_out: usize,
}

#[derive(Debug)]
pub struct Transformer {
    parameters: ParameterHandles,
    tape: Tape,
    checkpoint: usize,
    hyper_parameters: TransformerHyperParameters,
    adam: Adam,
    blocks: Vec<Block>,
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

        let mut tape = Tape::new();

        let mut parameter_handles: Vec<usize> = Vec::new();
        let mut blocks: Vec<Block> = Vec::new();

        let e = tape.leaf(e);
        parameter_handles.push(e);

        let p = tape.leaf(p);
        parameter_handles.push(p);

        let w_out = tape.leaf(w_out);
        parameter_handles.push(w_out);

        for _ in 0..hyper_parameters.layers {
            let w_q = Transformer::w_matrix(d, d);
            let w_k = Transformer::w_matrix(d, d);
            let w_v = Transformer::w_matrix(d, d);
            let w_1 = Transformer::w_matrix(d, 4 * d);
            let w_2 = Transformer::w_matrix(4 * d, d);

            let w_q = tape.leaf(w_q);
            parameter_handles.push(w_q);

            let w_k = tape.leaf(w_k);
            parameter_handles.push(w_k);

            let w_v = tape.leaf(w_v);
            parameter_handles.push(w_v);

            let w_1 = tape.leaf(w_1);
            parameter_handles.push(w_1);

            let w_2 = tape.leaf(w_2);
            parameter_handles.push(w_2);

            blocks.push(Block {
                w_q,
                w_k,
                w_v,
                w_1,
                w_2,
            });
        }

        let checkpoint = tape.checkpoint();

        let adam = Adam::new(&tape, &parameter_handles, hyper_parameters.learning_rate);

        Transformer {
            parameters: ParameterHandles { e, p, w_out },
            blocks,
            tape,
            checkpoint,
            hyper_parameters,
            adam,
        }
    }

    fn w_matrix(rows: usize, cols: usize) -> Matrix {
        let d = f64::sqrt(rows as f64);

        Matrix::new_uniform_rng(rows, cols, -1.0 / d, 1.0 / d, &mut rand::rng())
    }

    /// Add the appropriate blocks to the tape to construct the full Transformer;
    /// Does not depend on &mut self, so is forkable to multiple threads if the Tape is
    /// cloned by the caller.
    fn logits_fork(
        tape: &mut Tape,
        blocks: &[Block],
        parameters: ParameterHandles,
        hyper_parameters: TransformerHyperParameters,
        tokens: &[usize],
    ) -> usize {
        assert!(tokens.len() <= hyper_parameters.sequence_len);

        let ns: Vec<usize> = (0..tokens.len()).collect();

        // Embedding Block
        let token_embeddings = tape.rows(parameters.e, tokens);
        let position_embeddings = tape.rows(parameters.p, &ns);

        let mut x = tape.add(token_embeddings, position_embeddings);

        for block in blocks.iter() {
            x = block.forward(tape, x, hyper_parameters.embedding_size);
        }

        let output_norm = tape.rms_norm(x);
        tape.mat_mul(output_norm, parameters.w_out)
    }

    fn logits(&mut self, tokens: &[usize]) -> usize {
        let tape = &mut self.tape;

        Transformer::logits_fork(
            tape,
            &self.blocks,
            self.parameters.clone(),
            self.hyper_parameters.clone(),
            tokens,
        )
    }

    pub fn train(&mut self, batch: Vec<(&[usize], &[usize])>) -> f64 {
        let b = batch.len() as f64;

        let (total, batch_tapes) = thread::scope(|s| {
            let mut thread_handles: Vec<ScopedJoinHandle<(f64, Tape)>> = Vec::new();

            for (tokens, targets) in batch.into_iter() {
                let mut tape = self.tape.clone();
                let blocks = self.blocks.clone();
                let parameters = self.parameters.clone();
                let hyper_parameters = self.hyper_parameters.clone();
                let checkpoint = self.checkpoint;

                let h = s.spawn(move || {
                    let logits = Transformer::logits_fork(
                        &mut tape,
                        &blocks,
                        parameters,
                        hyper_parameters,
                        tokens,
                    );
                    let loss = tape.cross_entropy(logits, targets);

                    tape.backward(loss);

                    let loss = tape.value(loss).at(0, 0);

                    tape.truncate(checkpoint);

                    (loss, tape)
                });

                thread_handles.push(h);
            }

            let (total, batch_tapes): (Vec<f64>, Vec<Tape>) = thread_handles
                .into_iter()
                .map(|h| h.join().expect("Thread panicked"))
                .unzip();

            (total.iter().sum::<f64>(), batch_tapes)
        });

        self.tape.merge_gradients(&batch_tapes);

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
