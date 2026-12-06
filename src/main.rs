#![allow(dead_code)]

mod autograd;
mod encoder;
mod math;
mod matrix;
mod models;

use std::error::Error;
use std::fs::read_to_string;

use rand::distr::Distribution as _;
use rand::distr::weighted::WeightedIndex;

use crate::encoder::{Encoder, Vocabulary};
use crate::math::{softmax, uniform_n};
use crate::models::mlp::{MLP, MLPHyperParameters};

fn main() -> Result<(), Box<dyn Error>> {
    let moby = read_to_string("./moby.txt")?;

    let vocab = Vocabulary::build(&moby);
    let encoder = Encoder::from_vocabulary(&vocab);

    let moby_encoded = encoder.encode(&moby);

    let (train, test) = moby_encoded.split_at((moby_encoded.len() as f64 * 0.9).floor() as usize);

    // Model Restrictions
    let vocab_size = vocab.size();

    // Model Hyperparameters
    let context_length = 6;
    let embedding_size = 10;
    let hidden_size = 128;
    let batch_size = 64;
    let learning_rate = 0.1;

    // Training Parameters
    let training_rounds = 5000;
    let sample_length = 512;

    let mut model = MLP::new(
        MLPHyperParameters {
            context_length,
            embedding_size,
            hidden_size,
            batch_size,
            learning_rate,
        },
        vocab_size,
    );

    for i in 0..training_rounds {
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

    let mut doc: String = String::from("whales");

    for _ in 0..sample_length {
        let substr_idx = doc.char_indices().nth_back(context_length - 1).unwrap().0;
        let prev_tokens = &doc[substr_idx..];
        let probs = softmax(&model.next_token_probs(&encoder.encode(prev_tokens)));
        let next_token = WeightedIndex::new(&probs).unwrap().sample(&mut rand::rng());

        doc.push_str(&encoder.decode(vec![next_token]));
    }

    println!("{doc}");

    Ok(())
}
