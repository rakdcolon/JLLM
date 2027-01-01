# JLLM

A Java implementation of a Large Language Model with BPE (Byte Pair Encoding) tokenization and Transformer architecture.

## Features

- **BPE Tokenizer**: Implements Byte Pair Encoding for efficient text tokenization
- **Transformer Model**: GPT-2 style transformer with multi-head attention, feed-forward networks, and layer normalization
- **File Input Support**: Can train on custom text files or use a default corpus
- **Training Loop**: Includes forward/backward pass with cross-entropy loss and gradient descent

## Clean build and small evaluation

Use **JDK 21** with both `javac` and `java` on your PATH. From the root of a
fresh checkout, run these commands in PowerShell or a POSIX shell.

```sh
javac -encoding UTF-8 -d build/classes src/*.java
java -cp build/classes SmallEvaluation 42
```

The compiler creates `build/classes`. Only that directory is on the runtime
classpath. No external libraries, Python setup, or dataset downloads are required.
Omitting the seed uses 42. Pass another integer to change weight initialization.

### Reference run

The reference run used Temurin 21.0.13.1+2 on Windows x64 with an AMD Ryzen 9
9950X CPU. Use these scores to check repeatability on this sample.

| Setting | Value |
| --- | --- |
| Model | 2 blocks, 4 heads, embedding width 32, feed-forward width 128, context 64 |
| Vocabulary | 256 bytes and 24 learned BPE merges |
| Trainable parameters | 45,400, including positional embeddings, both layer norms per block and the untied output projection |
| Training | Seed 42, 1,049 tokens, 2 epochs in text order, one SGD update per window using summed gradients and learning rate 0.001 |
| Validation | 231 next-token predictions, mean cross-entropy **5.21017164 nats/token**, perplexity **183.12548747** |

`SmallEvaluation` reads `sample_text.txt` as UTF-8, normalizes CRLF to LF,
trims the sample and lowercases it with `Locale.ROOT`. It holds out the last
paragraph before fitting BPE on the rest. It encodes the two parts separately
and stops if the sample is missing.

After training, the model scores the held-out paragraph without updating weights.
Each input predicts the following token using causal attention. Context resets
every 64 predictions. Each target counts once, including the final partial
window. Perplexity is the exponential of the mean loss. Compare repeated runs
on the same JDK and device at the printed precision.

### Regression checks

After the build, run the dependency-free checks for seeding, parameter counts,
causal masking and validation loss.

```sh
javac -encoding UTF-8 -cp build/classes -d build/classes test/SmallEvaluationTest.java
java -cp build/classes SmallEvaluationTest
```

## Training demo

`Main` trains for 100 epochs and prints the mean loss across all training
windows. Use `--context` to set the maximum number of input tokens per window.

### Run with the default corpus
```bash
java -cp build/classes Main
```

### Run with a custom text file
```bash
# Using a local text file
java -cp build/classes Main sample_text.txt

# Using an absolute path
java -cp build/classes Main /path/to/your/document.txt
```

### Training windows

`--context` sets the maximum number of input tokens per training step. It accepts
a positive integer and defaults to 128. You can use it with either the built-in
corpus or a file.

```bash
javac -encoding UTF-8 -d build/classes src/*.java tests/TrainingWindowsTest.java
java -cp build/classes Main --context 64 sample_text.txt
java -Xmx32m -cp build/classes TrainingWindowsTest
```

Each window starts at position zero and updates the model once. Its last target
becomes the next window's first input. Each epoch covers every adjacent pair
once and reports the mean loss across all pairs, including the partial window.
For example, the test uses 10,000 tokens and a context of 128, giving 78 full
windows and a final 15 pairs.

Attention memory grows quadratically with the window length. Tokenization still
holds the corpus and token IDs in memory, so larger files still need more heap.

## Text File Requirements

- The program accepts any UTF-8 encoded text file
- The program automatically converts text to lowercase for training
- If the file cannot be read, `Main` falls back to a default corpus

## Architecture

- `Main.java` handles file input and the training demo.
- `SmallEvaluation.java` trains and scores the seeded example.
- `NextTokenLoss.java` computes cross-entropy and its optional gradient.
- `BPETokenizer.java` learns and applies byte-pair merges.
- `TransformerModel.java` combines token and position embeddings from
  `EmbeddingLayer.java`, a stack of transformer blocks and an output projection.
- `TransformerBlock.java` combines causal attention (`MultiHeadAttention.java`),
  a feed-forward network (`FeedForwardNetwork.java`) and normalization (`LayerNorm.java`).
