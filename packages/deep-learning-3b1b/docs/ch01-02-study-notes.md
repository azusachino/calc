# Ch. 1–2 study notes: what a network is, and how gradient descent trains it

Slow-reading companion to 3Blue1Brown's *Deep Learning* episodes 1–2, tied to the code in
`src/deep_learning_3b1b/mlp.py` and `train.py`. Read this before touching `MLP.backward`;
that is Chapters 3–4 and deserves its own pass.

For the general math (gradients as vectors, reverse-mode autograd, residual highways), see
[`docs/gradients.md`](../../../docs/gradients.md) at the repository root.

---

## Episode 1 — what *is* a neural network?

Strip away the brain imagery and a neuron is just a number, called its **activation**.
The classic video keeps activations in (0, 1) via the sigmoid squashing function; modern
practice (and this repo's default) uses ReLU for hidden layers, which simply clamps
negatives to zero. Both are implemented: `--activation sigmoid` reproduces the classic
network, the default uses ReLU hidden layers with a sigmoid output layer.

Structure, in four moves:

├── **Layers.** Neurons are organized into layers. This network takes a flattened 28×28
│   grayscale digit (784 input activations), passes it through two hidden layers of 16,
│   and ends with 10 output activations, one per digit 0–9.
├── **Weights.** Every connection between two layers carries a weight: how strongly one
│   activation should influence the next. All 784×16 + 16×16 + 16×10 of them together
│   with the biases are the network's only adjustable parts.
├── **Biases.** Each neuron also has a bias: a threshold for how weighted input it needs
│   before its activation "lights up".
└── **One line of math.** A whole layer at once is `z = W a + b`, `a = f(z)` where `f`
    is sigmoid or ReLU. In code that is `MLP.forward`: one matrix multiply per layer.

Total knobs: (784×16 + 16) + (16×16 + 16) + (16×10 + 10) = **13,002 parameters**
(`MLP.num_parameters` prints this; `--inspect` breaks it down per layer).

So "learning" is not mystical: it means *finding settings of those 13,002 knobs* that
make the 10 output activations match the right digit for every training image.

Two observations from the video worth keeping:

- Why 16 and not some other size? Convenience and the hope that the first hidden layer
  learns small edge pieces, the second assembles them into loops and lines. Nobody
  prescribes 16; it just works.
- The famous rotated-weights demo: taking a *trained* network's weights, transposing
  them, and feeding it a rotated digit still classifies well. Evidence the network
  learned transferable features, not pixel positions.

---

## Episode 2 — gradient descent, slowly

This is the heart of the chapter, so it gets four small steps.

### Step 1: score how wrong the network is

For one training image, compare the 10 output activations `a` to the desired output `y`
(one-hot: the correct digit's neuron wants 1, the rest want 0):

    C = Σⱼ (aⱼ − yⱼ)²        (over the 10 output neurons)

Squaring does three jobs at once: big misses hurt much more than small ones, everything
stays positive, and the curve is smooth (so calculus works on it). The cost over the
whole training set is the *average* of this over all ~60,000 examples — call it `C₀`.

In code: `mse_cost` computes the batch mean of the per-example sums. Nothing else.
One subtraction, one square, two reductions.

### Step 2: see training as a landscape problem

`C₀` is a function of 13,002 inputs (all weights and biases) with one output. Imagine a
landscape over 13,002-dimensional space: every possible setting of the knobs is a point
in it, and the height at that point is how wrong the network is. Random init drops you
somewhere high on the slopes. Training means walking to a valley.

In one or two dimensions you could eyeball the downhill direction. In 13,002 you cannot
see anything. But calculus gives a compass.

### Step 3: the gradient is the compass

The gradient ∇C is the vector of all 13,002 partial derivatives — "if I nudge this one
weight up, does the cost go up or down, and how fast?" Two facts give the algorithm:

- ∇C points in the direction of *steepest increase* of cost.
- Its magnitude tells you how steep that direction is.

So the only sensible step is a small step the other way:

    w  →  w − η ∇C          (η = the learning rate)

Why a small step instead of jumping straight to the minimum? The landscape is only
locally trustworthy: the gradient describes the slope *where you are standing*. Take a
modest downhill step, recompute, repeat. That is gradient descent, and it is literally
`MLP.sgd_step`: `w -= lr * dW`, `b -= lr * db`, per layer.

The learning rate η is the one honest knob in the algorithm:

- Too small: each step barely moves; training crawls.
- Too large: you overshoot the valley floor and land higher on the other side; loss
  bounces or diverges.
- This repo defaults to lr = 1.5 for the classic sigmoid network and lr = 0.5 for ReLU,
  because the two activations give differently scaled error surfaces.

Why does downhill stepping find anything good in a 13,002-dimensional landscape full of
local minima and saddle points? Honest answer from the chapter: empirically, in high
dimensions the network consistently finds *a* sufficiently low region, and that turns out
to be enough to classify digits. Gradient descent is effective, not optimal.

### Step 4: mini-batch SGD

Averaging the cost over all 60,000 images for one gradient step is accurate but slow.
Instead, estimate ∇C from a random **mini-batch** (32 images here): noisy, but an
unbiased estimate, and you can take ~1,875 steps in the time one full-batch step would
take. The noise also jiggles you out of shallow dips — it is a feature, not a bug.

That is the inner loop of `train_mlp`: shuffle → slice into batches of 32 → forward pass
→ cost → gradients → SGD step → next batch. One epoch = all 60,000 images seen once in
batches.

### What gradient descent deliberately does not explain

It says how to *use* ∇C, not where ∇C comes from. Computing it naively — nudging each of
the 13,002 knobs and measuring the cost change — would need 13,002 forward passes per
step. Backpropagation (Chapters 3–4) is the chain-rule bookkeeping that produces the
exact same ∇C in one backward sweep. This package proves the claim: the hand-written
NumPy chain rule in `MLP.backward` is checked against PyTorch autograd in float64 and
they agree to ~1e-15 (`verify_gradients_with_torch`, printed by `--inspect`).

---

## Hands-on experiments

Run from `vendor/calc/` after `uv sync --all-packages`.

1. **Watch the parts.** Parameter breakdown, autograd cross-check, one sample digit:

       uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --inspect --synthetic

2. **Learning-rate sweep.** Same seed, three runs — watch the epoch table:

       uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --synthetic --activation sigmoid --lr 0.05 --epochs 5
       uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --synthetic --activation sigmoid --lr 1.5 --epochs 5
       uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --synthetic --activation sigmoid --lr 15 --epochs 5

   Observed (synthetic 400 images, seed 1337, 5 epochs):

   | lr | train loss 2.45 → | accuracy after 5 epochs |
   | --- | --- | --- |
   | 0.05 | 0.956 | ~10% (chance) — descends but never learns |
   | 1.5 | 0.881 | 26.75% and still climbing |
   | 15 | 0.989, stalled | pinned at 10% — steps bounce, nothing settles |

   The lr=15 row is the overshoot picture live: it does not explode on this tiny set, it
   just burns every step bouncing around the valley rim while accuracy stays at chance.
   **Why does the big lr fail?** is the check that Ch. 2 has landed.

3. **Classic vs modern activations, side by side.**

       uv run --package deep-learning-3b1b python -m deep_learning_3b1b.train --compare --synthetic --epochs 5

   The comparison also prints each variant's initial layer-1 gradient norm — observed
   relu=2.025 vs sigmoid=0.182, an ~11× gap. The vanishing gradient effect the sigmoid
   suffers (sigmoid′ ≤ 0.25 everywhere) is why the ReLU lr differs; in 5 epochs ReLU
   reached 53% accuracy against sigmoid's 26%.

4. **Trust the compass.** The `--inspect` output's "NumPy backprop vs PyTorch autograd"
   diffs should be ~1e-15. The hand-derived gradient equals the ground truth; the training
   loop is exactly Step 3's update rule applied 13,002 times per step.
