#![allow(dead_code)]

mod autograd;
mod encoder;
mod math;
mod matrix;

use std::error::Error;
use std::fs::read_to_string;

use rand::distr::Distribution as _;
use rand::distr::weighted::WeightedIndex;

use crate::autograd::Tape;
use crate::encoder::{Encoder, Vocabulary};
use crate::math::{softmax, uniform_n};
use crate::matrix::Matrix;

#[derive(Debug)]
struct HyperParameters {
    context_length: usize,
    embedding_size: usize,
    hidden_size: usize,
    batch_size: usize,
    learning_rate: f64,
}

#[derive(Debug)]
struct Model {
    tape: Tape,
    checkpoint: usize,
    e: usize,
    w1: usize,
    w2: usize,
    hyper_parameters: HyperParameters,
}

impl Model {
    fn new(hyper_parameters: HyperParameters, vocab_size: usize) -> Self {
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

        Model {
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

fn main() -> Result<(), Box<dyn Error>> {
    let moby = read_to_string("./moby.txt")?;

    let vocab = Vocabulary::build(&moby);
    let encoder = Encoder::from_vocabulary(&vocab);

    let moby_encoded = encoder.encode(&moby);

    let (train, test) = moby_encoded.split_at((moby_encoded.len() as f64 * 0.9).floor() as usize);

    // Model Restrictions
    let vocab_size = vocab.size();

    // Model Hyperparameters
    let context_length = 3;
    let embedding_size = 10;
    let hidden_size = 64;
    let batch_size = 32;
    let learning_rate = 0.1;

    let mut model = Model::new(
        HyperParameters {
            context_length,
            embedding_size,
            hidden_size,
            batch_size,
            learning_rate,
        },
        vocab_size,
    );

    for i in 0..2500 {
        // Build batches
        let (contexts, targets): (Vec<&[usize]>, Vec<usize>) = uniform_n(
            batch_size,
            0,
            train.len() - context_length,
            &mut rand::rng(),
        )
        .into_iter()
        .map(|i| (&train[i..i + context_length], train[i + context_length]))
        .unzip();

        let contexts = contexts.concat();

        let loss = model.train(&contexts, &targets);

        if i % 100 == 0 {
            println!("{i}: {loss}");
        }
    }

    let mut doc: String = String::from("wha");

    for _ in 0..100 {
        let substr_idx = doc.char_indices().nth_back(2).unwrap().0;
        let prev_tokens = &doc[substr_idx..];
        let probs = softmax(&model.next_token_probs(&encoder.encode(prev_tokens)));
        let next_token = WeightedIndex::new(&probs).unwrap().sample(&mut rand::rng());

        doc.push_str(&encoder.decode(vec![next_token]));
    }

    println!("{doc}");

    Ok(())
}
