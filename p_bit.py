import numpy as np


def p_bit(I, T=1.0):
    """Single p-bit: returns +1 or -1 with probability sigmoid(I/T)"""
    prob = 1.0 / (1.0 + np.exp(-I / T))
    return +1 if np.random.random() < prob else -1


if __name__ == "__main__":
    # Unbiased: 50/50
    samples = [p_bit(I=0) for _ in range(10000)]
    print(f"I=0: mean = {np.mean(samples):.3f}")  # ~0.0

    # Biased toward +1
    samples = [p_bit(I=2.0) for _ in range(10000)]
    print(f"I=2: mean = {np.mean(samples):.3f}")  # ~0.76

    # Strongly biased
    samples = [p_bit(I=5.0) for _ in range(10000)]
    print(f"I=5: mean = {np.mean(samples):.3f}")  # ~0.99
