# LLM From Scratch

Train a tiny language model from scratch, with the standard library only. It counts character bigrams, trains by adding counts, and samples the next character.

People look this up as `llm from scratch pytorch github` when they want source code they can run, read, and change.

## Features

- Build a character vocabulary from your text.
- Train bigram counts in one pass.
- Score a string. Training text scores higher than a shuffled mismatch.
- Sample text that stays inside the vocabulary.

## Quick start

```bash
python llm_from_scratch.py
python test_llm_from_scratch.py
```

## Example

```python
from llm_from_scratch import BigramLM
lm = BigramLM()
lm.train("ababab")
print(lm.sample("a", 4, seed=1))
```

## How it fits together

BigramLM.train() stores counts of which character follows which. sample() draws with a fixed seed. There is no PyTorch here, so you can read every step.

## Limits

This is a teaching model, not a ChatGPT-sized network. It shows the dataflow you later rebuild with tensors.

Python 3.11 or newer. The standard library is the only dependency. This repo does not contain API keys.

## License

MIT
