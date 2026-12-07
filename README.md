# lLM - little Language Model

A zero-dependency implementation of a GPT, with multi-layer attention and ~200k parameters.

Assembles the model then trains on Moby Dick, sampling a number of tokens and giving them back.

Really enjoys talking about whales. Gives you a result that almost look like English if you squint.

## Running

```
# Running in release is very important, otherwise you'll wait for 3 days for it to train
cargo run --bin transformer --release
```
