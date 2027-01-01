# JLLM

A Java implementation of a Large Language Model with BPE (Byte Pair Encoding) tokenization and Transformer architecture.

## Features

- **BPE Tokenizer**: Implements Byte Pair Encoding for efficient text tokenization
- **Transformer Model**: GPT-2 style transformer with multi-head attention, feed-forward networks, and layer normalization
- **File Input Support**: Can train on custom text files or use a default corpus
- **Training Loop**: Includes forward/backward pass with cross-entropy loss and gradient descent

## Usage

### Compile the project:
```bash
javac src/*.java
```

### Run with default corpus:
```bash
java -cp src Main
```

### Run with custom text file:
```bash
java -cp src Main <path-to-text-file>
```

### Examples:
```bash
# Using a local text file
java -cp src Main sample_text.txt

# Using an absolute path
java -cp src Main /path/to/your/document.txt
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
- Larger files generally work better with the BPE tokenizer
- The program automatically converts text to lowercase for training
- If the file cannot be read, the program falls back to a default corpus

## Architecture

- **Main.java**: Entry point with training loop and file handling
- **BPETokenizer.java**: Byte Pair Encoding implementation
- **TransformerModel.java**: Main transformer model
- **TransformerBlock.java**: Individual transformer block with attention and FFN
- **MultiheadAttention.java**: Multi-head self-attention mechanism
- **FeedForwardNetwork.java**: Feed-forward network component
- **EmbeddingLayer.java**: Token and positional embeddings
- **LayerNorm.java**: Layer normalization implementation
