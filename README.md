# LLM from Scratch

A GPT-style language model built step by step in PyTorch, from raw text to generated text, without high-level model libraries. The goal is to understand how each piece of a large language model works by writing it myself.

## What's inside

Everything is in one notebook, `LLM.ipynb`, organised in the same order as the model's pipeline:

1. **Text data**
   - Tokenisation with GPT-2's byte-pair encoding (BPE) tokenizer (`tiktoken`)
   - A sliding-window data loader that turns text into input–target training pairs
   - Token embeddings and learned positional embeddings

2. **Attention**
   - Self-attention from first principles (queries, keys, values)
   - Causal masking, so each token only attends to earlier tokens
   - Multi-head attention with dropout

3. **The GPT model**
   - Layer normalisation and GELU activation, written as their own modules
   - Feed-forward blocks and residual (shortcut) connections
   - Stacked transformer blocks, matching the GPT-2 small configuration (124M parameters)

4. **Training and generation**
   - Training loop with cross-entropy loss and the AdamW optimiser
   - Tracking training and validation loss
   - Text generation with greedy decoding, temperature scaling and top-k sampling
   - Loading OpenAI's pretrained GPT-2 weights into the model to check the implementation

## How to run

```bash
pip install torch tiktoken matplotlib numpy
jupyter notebook LLM.ipynb
```

Run the cells from top to bottom. A GPU speeds up training but isn't required for the small examples.

## What I learned

<!-- Write 3–4 lines here in your own words, for example: -->
<!-- - Why causal masking is needed for next-token prediction -->
<!-- - How residual connections help gradients flow through deep networks -->
<!-- - How temperature and top-k change the variety of generated text -->

## References

- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024
