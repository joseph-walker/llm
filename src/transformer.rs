mod autograd;
mod encoder;
mod math;
mod matrix;
mod models;
mod adam;

use std::error::Error;
use std::fs::read_to_string;

use rand::distr::Distribution as _;
use rand::distr::weighted::WeightedIndex;

use crate::encoder::{Encoder, Vocabulary};
use crate::math::uniform_n;
use crate::models::transformer::{Transformer, TransformerHyperParameters};

fn build_batch(corpus: &[usize], seq_len: usize, batch_size: usize) -> Vec<(&[usize], &[usize])> {
    uniform_n(batch_size, 0, corpus.len() - seq_len, &mut rand::rng())
        .into_iter()
        .map(|i| (&corpus[i..i + seq_len], &corpus[i + 1..i + seq_len + 1]))
        .collect::<Vec<_>>()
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
    let sequence_len = 64;
    let embedding_size = 64;
    let learning_rate = 0.003;
    let layers = 4;

    // Training Parameters
    let batch_size = 16;
    let training_rounds = 50000;

    let mut model = Transformer::new(
        TransformerHyperParameters {
            sequence_len,
            embedding_size,
            learning_rate,
            layers
        },
        vocab_size,
    );

    let test_batch = build_batch(&test, sequence_len, 1024);

    for i in 0..training_rounds {
        // Build batches
        let batch = build_batch(&train, sequence_len, batch_size);

        model.train(batch);

        if i % 100 == 0 {
            let loss = model.loss(&test_batch);

            println!("{:>6}: {}", i, loss);
        }
    }

    let mut document = String::from("whales");

    for _ in 0..256 {
        let probs = model.next_token_probs(&encoder.encode(&document));
        let next_token = WeightedIndex::new(&probs).unwrap().sample(&mut rand::rng());

        document.push_str(&encoder.decode(vec![next_token]));
    }

    println!("{document}");

    Ok(())
}
