#![allow(dead_code)]

mod autograd;
mod math;
mod matrix;

use std::collections::{BTreeSet, HashMap};
use std::error::Error;
use std::fs::read_to_string;

use rand::Rng;
use rand::distr::weighted::WeightedIndex;
use rand::distr::{Distribution as _, Uniform};

use crate::autograd::Tape;
use crate::math::softmax;
use crate::matrix::{Matrix, VecOps as _};

type Token = char;

#[derive(Debug)]
struct Vocabulary {
    pub tokens: BTreeSet<Token>,
}

impl Vocabulary {
    fn build(corpus: &str) -> Self {
        let mut tokens: BTreeSet<Token> = BTreeSet::new();

        for c in corpus.chars().into_iter() {
            tokens.insert(c);
        }

        Vocabulary { tokens }
    }

    fn size(&self) -> usize {
        self.tokens.len()
    }
}

#[derive(Debug)]
struct Encoder {
    forward: HashMap<Token, usize>,
    backward: HashMap<usize, Token>,
}

impl Encoder {
    fn from_vocabulary(vocabulary: &Vocabulary) -> Self {
        let mut forward: HashMap<Token, usize> = HashMap::new();
        let mut backward: HashMap<usize, Token> = HashMap::new();

        for (idx, &c) in vocabulary.tokens.iter().enumerate() {
            forward.insert(c, idx);
            backward.insert(idx, c);
        }

        Encoder { forward, backward }
    }

    fn encode(&self, document: &str) -> Vec<usize> {
        document.chars().map(|c| self.encode_char(c)).collect()
    }

    fn decode(&self, document: Vec<usize>) -> String {
        document.into_iter().map(|i| self.decode_char(i)).collect()
    }

    fn encode_char(&self, char: char) -> usize {
        *self.forward.get(&char).unwrap()
    }

    fn decode_char(&self, code: usize) -> char {
        *self.backward.get(&code).unwrap()
    }
}

fn sample(probs: &[f64], rng: &mut impl Rng) -> usize {
    let dist = WeightedIndex::new(probs).unwrap();
    dist.sample(rng)
}

fn loss(encoded: &Vec<usize>, probs: &Matrix) -> f64 {
    let mut loss = 0.0;

    for w in encoded.windows(2).into_iter() {
        let a = w[0];
        let b = w[1];

        let p = probs.at(a, b);
        loss += f64::ln(p);
    }

    -loss / ((encoded.len() as f64) - 1.0)
}

fn bigram() -> Result<(), Box<dyn Error>> {
    let moby = read_to_string("./moby.txt")?;

    let vocab = Vocabulary::build(&moby);
    let encoder = Encoder::from_vocabulary(&vocab);
    let vs = vocab.size();

    let moby_encoded = encoder.encode(&moby);
    let bigrams: Vec<(usize, usize)> = moby_encoded
        .windows(2)
        .into_iter()
        .map(|w| (w[0], w[1]))
        .collect();

    // ---
    // Counting Model
    // ---
    let mut pairs: Matrix = Matrix::new_zero(vs, vs);

    for (a, b) in bigrams.iter() {
        *pairs.at_mut(*a, *b) += 1.0;
    }

    for i in 0..pairs.dim().0 {
        let row = pairs.row_mut(i);
        row.div_scalar(row.sum());
    }

    // Loss of a counting model which knows the exact distribution of character
    // bigrams from the corpus
    // ~2.475
    let perfect_loss = loss(&moby_encoded, &pairs);
    dbg!(perfect_loss);

    // ---
    // Gradient Model
    // ---
    let mut weights: Matrix = Matrix::new_zero(vs, vs);

    // One step of gradient computation:
    let batch_size = 2048;
    let learning_rate = 1.0;

    for i in 0..5000 {
        let mut gradient: Matrix = Matrix::new_zero(vs, vs);
        let mut loss = 0.0;

        let range = Uniform::new(0, bigrams.len()).unwrap();
        let batch: Vec<(usize, usize)> = range
            .sample_iter(&mut rand::rng())
            .take(batch_size)
            .map(|i| bigrams[i])
            .collect();

        for (a, b) in batch.into_iter() {
            let probs = softmax(weights.row(a));

            loss += -f64::ln(probs[b]);

            gradient.row_mut(a).add(&probs);

            *gradient.at_mut(a, b) -= 1.0;
        }

        loss /= batch_size as f64;

        if i % 100 == 0 {
            dbg!(loss);
        }

        gradient
            .div_scalar(batch_size as f64)
            .mult_scalar(learning_rate);

        // Step complete; apply gradient
        weights.sub(&gradient);
    }

    // Convert weights to probabilities
    for i in 0..weights.dim().0 {
        let wx = weights.row_mut(i);
        let sm = softmax(wx);

        for i in 0..wx.len() {
            wx[i] = sm[i];
        }
    }

    // Sample from weights
    let mut doc: Vec<usize> = Vec::new();
    let mut ch = encoder.encode_char('T');

    for _ in 0..256 {
        let next = sample(weights.row(ch), &mut rand::rng());
        doc.push(next);

        ch = next;
    }

    println!("{}", encoder.decode(doc.into_iter().collect()));

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let moby = read_to_string("./moby.txt")?;

    let vocab = Vocabulary::build(&moby);
    let encoder = Encoder::from_vocabulary(&vocab);
    let vs = vocab.size();

    let moby_encoded = encoder.encode(&moby);
    let bigrams: Vec<(usize, usize)> = moby_encoded
        .windows(2)
        .into_iter()
        .map(|w| (w[0], w[1]))
        .collect();

    let mut weights = Matrix::new_zero(vs, vs);

    let batch_size = 256;

    for i in 0..5000 {
        let mut tape = Tape::new();

        let range = Uniform::new(0, bigrams.len()).unwrap();
        let (given, expected): (Vec<usize>, Vec<usize>) = range
            .sample_iter(&mut rand::rng())
            .take(batch_size)
            .map(|i| bigrams[i])
            .unzip();

        let w = tape.leaf(weights.clone());
        let logits = tape.rows(
            w,
            &given
        );
        let loss = tape.cross_entropy(
            logits,
            &expected
        );

        tape.backward(loss);

        if i % 100 == 0 {
            println!("{}", tape.value(loss));
        }

        weights.sub(tape.gradient(w));
    }

    Ok(())
}

#[cfg(test)]
mod test {
    use crate::*;

    #[test]
    fn softmax_works() {
        let epsilon = 0.01;

        let softmaxed = softmax(&[2.0, 1.0, 0.1]);

        assert!((softmaxed[0] - 0.66).abs() < epsilon);
        assert!((softmaxed[1] - 0.24).abs() < epsilon);
        assert!((softmaxed[2] - 0.10).abs() < epsilon);
    }
}
