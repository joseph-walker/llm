use std::collections::{BTreeSet, HashMap};

type Token = char;

#[derive(Debug)]
pub struct Vocabulary {
    pub tokens: BTreeSet<Token>,
}

impl Vocabulary {
    pub fn build(corpus: &str) -> Self {
        let mut tokens: BTreeSet<Token> = BTreeSet::new();

        for c in corpus.chars().into_iter() {
            tokens.insert(c);
        }

        Vocabulary { tokens }
    }

    pub fn size(&self) -> usize {
        self.tokens.len()
    }
}

#[derive(Debug)]
pub struct Encoder {
    forward: HashMap<Token, usize>,
    backward: HashMap<usize, Token>,
}

impl Encoder {
    pub fn from_vocabulary(vocabulary: &Vocabulary) -> Self {
        let mut forward: HashMap<Token, usize> = HashMap::new();
        let mut backward: HashMap<usize, Token> = HashMap::new();

        for (idx, &c) in vocabulary.tokens.iter().enumerate() {
            forward.insert(c, idx);
            backward.insert(idx, c);
        }

        Encoder { forward, backward }
    }

    pub fn encode(&self, document: &str) -> Vec<usize> {
        document.chars().map(|c| self.encode_char(c)).collect()
    }

    pub fn decode(&self, document: Vec<usize>) -> String {
        document.into_iter().map(|i| self.decode_char(i)).collect()
    }

    pub fn encode_char(&self, char: char) -> usize {
        *self.forward.get(&char).unwrap()
    }

    pub fn decode_char(&self, code: usize) -> char {
        *self.backward.get(&code).unwrap()
    }
}
