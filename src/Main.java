import java.util.*;
import java.io.*;
import java.nio.file.*;

public class Main {
    private static final int DEFAULT_CONTEXT = 128;

    public static void main(String[] args) {
        int context = DEFAULT_CONTEXT;
        String filePath = null;
        for (int i = 0; i < args.length; i++) {
            if (args[i].equals("--context")) {
                i++;
                try {
                    context = i < args.length ? Integer.parseInt(args[i]) : 0;
                } catch (NumberFormatException e) {
                    context = 0;
                }
                if (context < 1) {
                    System.err.println("--context requires a positive integer.");
                    System.exit(1);
                }
            } else if (filePath == null && !args[i].startsWith("--")) {
                filePath = args[i];
            } else {
                System.err.println("Usage: java Main [--context <tokens>] [<path-to-text-file>]");
                System.exit(1);
            }
        }

        String corpus;
        if (filePath != null) {
            try {
                System.out.println("Reading corpus from file: " + filePath);
                corpus = Files.readString(Paths.get(filePath));
                System.out.println("Successfully processed " + corpus.length() + " characters from file.");
            } catch (IOException e) {
                System.err.println("Error reading file: " + filePath);
                System.err.println("Error details: " + e.getMessage());
                System.err.println("Using default corpus instead.");
                corpus = getDefaultCorpus();
            }
        } else {
            System.out.println("Using default corpus for demonstration.");
            corpus = getDefaultCorpus();
        }
        
        corpus = corpus.toLowerCase(Locale.ROOT);  // normalize case
        // Train BPE tokenizer on the corpus
        int vocabSize = 280;  // target vocabulary size (includes base 256 bytes) - small number of merges for effective tokenization
        BPETokenizer tokenizer = new BPETokenizer(vocabSize);
        tokenizer.train(corpus);
        // Encode corpus text to token sequence
        List<Integer> tokenList = tokenizer.encode(corpus);
        int N = tokenList.size();
        
        // Check if we have enough tokens for training
        if (N < 2) {
            System.out.println("Error: Need at least 2 tokens for training, but got " + N);
            return;
        }
        
        System.out.println("Successfully tokenized corpus into " + N + " tokens");
        
        // Initialize Transformer model
        int embedDim = 32;
        int numHeads = 4;
        int numLayers = 2;
        int hiddenDim = 128;
        int maxSeqLen = Math.min(context, N - 1);
        System.out.println("Training with up to " + maxSeqLen + " input tokens per window.");
        TransformerModel model = new TransformerModel(vocabSize, embedDim, numHeads, numLayers, hiddenDim, maxSeqLen);

        // Training loop
        double learningRate = 0.001;  // reduced learning rate for stability
        int epochs = 100;
        for (int epoch = 1; epoch <= epochs; epoch++) {
            double loss = trainEpoch(model, tokenList, maxSeqLen, learningRate);
            if (epoch == 1 || epoch % 10 == 0 || epoch == epochs) {
                System.out.println("Epoch " + epoch + " - Loss: " + loss);
            }
        }
    }

    /** Train on each adjacent pair once and report mean loss per pair. */
    static double trainEpoch(TransformerModel model, List<Integer> tokens, int context, double learningRate) {
        int pairCount = tokens.size() - 1;
        if (pairCount < 1 || context < 1) {
            throw new IllegalArgumentException("Training requires at least two tokens and a positive context.");
        }

        double loss = 0.0;
        for (int start = 0; start < pairCount; ) {
            int length = Math.min(context, pairCount - start);
            int[] inputTokens = new int[length];
            for (int t = 0; t < length; t++) {
                inputTokens[t] = tokens.get(start + t);
            }

            double[][] logits = model.forward(inputTokens);
            double[][] gradLogits = new double[length][logits[0].length];
            for (int t = 0; t < length; t++) {
                // The last target is also the next window's first input, if any.
                int target = tokens.get(start + t + 1);
                loss += NextTokenLoss.crossEntropy(logits[t], target, gradLogits[t]);
            }
            model.backward(gradLogits);
            model.updateWeights(learningRate);
            start += length;
        }
        return loss / pairCount;
    }
    
    /**
     * Returns a default corpus for demonstration when no file is provided.
     */
    private static String getDefaultCorpus() {
        return "the cat in the hat sits on the mat. " +
               "the dog runs in the park with the ball. " +
               "a bird flies high in the blue sky above the trees. " +
               "children play games in the playground after school. " +
               "the sun shines bright on a beautiful summer day. " +
               "flowers bloom in the garden during spring season. " +
               "students read books in the quiet library room. " +
               "the ocean waves crash against the rocky shore. " +
               "mountains stand tall covered with white snow. " +
               "farmers work hard in the fields growing crops. " +
               "the moon glows softly in the dark night sky. " +
               "rain falls gently on the green grass below. " +
               "cars drive slowly through the busy city streets. " +
               "birds sing sweet songs from the tree branches. " +
               "the cat sleeps peacefully on the warm windowsill. " +
               "children laugh and play in the sunny backyard. " +
               "the river flows quietly through the valley. " +
               "snow falls silently on the winter landscape. " +
               "people walk together in the crowded market. " +
               "the wind blows leaves across the autumn ground. " +
               "fish swim freely in the clear blue water. " +
               "clouds move slowly across the vast open sky. " +
               "the fire burns warmly in the old stone fireplace. " +
               "stars twinkle brightly in the midnight darkness. " +
               "the cat chases the mouse around the house. " +
               "dogs bark loudly when strangers approach the gate. " +
               "flowers smell sweet in the morning garden air. " +
               "the train travels fast along the steel railroad tracks. " +
               "children build sandcastles on the sandy beach shore. " +
               "the lighthouse guides ships safely through the night.";
    }
}
