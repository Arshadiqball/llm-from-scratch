"""Character bigram language model from scratch."""
from __future__ import annotations
import random
from collections import defaultdict

class BigramLM:
    def __init__(self) -> None:
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.vocab: set[str] = set()
    def train(self, text: str) -> int:
        body = str(text)
        if len(body) < 2:
            raise ValueError("at least two characters required")
        for char in body:
            self.vocab.add(char)
        for left, right in zip(body, body[1:]):
            self.counts[left][right] += 1
        return len(body) - 1
    def score(self, text: str) -> float:
        body = str(text)
        if len(body) < 2:
            raise ValueError("at least two characters required")
        total = 0.0
        for left, right in zip(body, body[1:]):
            options = self.counts.get(left, {})
            denom = sum(options.values()) + len(self.vocab)
            total += (options.get(right, 0) + 1) / denom
        return total / (len(body) - 1)
    def sample(self, start: str, length: int, seed: int = 0) -> str:
        if start not in self.vocab:
            raise ValueError("start character not in vocab")
        if length < 1:
            raise ValueError("length must be positive")
        rng = random.Random(seed)
        out = start
        for _ in range(length - 1):
            options = self.counts.get(out[-1], {})
            chars = sorted(self.vocab)
            weights = [options.get(char, 0) + 1 for char in chars]
            out += rng.choices(chars, weights=weights, k=1)[0]
        return out

def main() -> None:
    model = BigramLM()
    model.train("the cat sat on the mat. the cat sat.")
    print(model.sample("t", 12, seed=2))

if __name__ == "__main__":
    main()
