import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/** A small, deterministic training run followed by held-out next-token evaluation. */
public class SmallEvaluation {
    private static final Path SAMPLE = Path.of("sample_text.txt");
    private static final int VOCAB_SIZE = 280;
    private static final int EMBED_DIM = 32;
    private static final int HEADS = 4;
    private static final int LAYERS = 2;
    private static final int HIDDEN_DIM = 128;
    private static final int CONTEXT = 64;
    private static final int EPOCHS = 2;
    private static final double LEARNING_RATE = 0.001;

    public static void main(String[] args) {
        try {
            run(args);
        } catch (IOException | IllegalArgumentException e) {
            System.err.println("Small evaluation failed: " + e.getMessage());
            System.exit(1);
        }
    }

    private static void run(String[] args) throws IOException {
        if (args.length > 1) {
            throw new IllegalArgumentException("Usage: SmallEvaluation [seed]");
        }
        long seed = args.length == 0 ? 42L : Long.parseLong(args[0]);

        // Normalize checkout line endings and split before learning any BPE merges.
        String sample = Files.readString(SAMPLE).replace("\r\n", "\n").strip().toLowerCase(Locale.ROOT);
        int split = sample.lastIndexOf("\n\n");
        if (split < 0) {
            throw new IllegalArgumentException(SAMPLE + " needs at least two paragraphs");
        }
        String trainingText = sample.substring(0, split);
        BPETokenizer tokenizer = new BPETokenizer(VOCAB_SIZE);
        tokenizer.train(trainingText);
        List<Integer> train = tokenizer.encode(trainingText);
        List<Integer> validation = tokenizer.encode(sample.substring(split + 2));
        if (train.size() < 2 || validation.size() < 2) {
            throw new IllegalArgumentException("Each split needs at least two tokens");
        }

        TransformerModel model = new TransformerModel(VOCAB_SIZE, EMBED_DIM, HEADS, LAYERS, HIDDEN_DIM,
                                                       CONTEXT, seed);
        System.out.printf(Locale.ROOT, "device=CPU (%s) java=%s seed=%d parameters=%d%n",
                System.getProperty("os.arch"), System.getProperty("java.version"), seed, model.parameterCount());
        System.out.printf(Locale.ROOT, "vocab=%d embed=%d heads=%d layers=%d hidden=%d context=%d "
                + "epochs=%d learning_rate=%s train_tokens=%d%n",
                VOCAB_SIZE, EMBED_DIM, HEADS, LAYERS, HIDDEN_DIM, CONTEXT, EPOCHS, LEARNING_RATE, train.size());
        System.out.println("sample=" + SAMPLE + " (final paragraph held out), causal next-token scoring "
                + "in independent windows, mean cross-entropy (nats/token)");

        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            double loss = runPass(model, train, true);
            System.out.printf(Locale.ROOT, "epoch=%d train_loss=%.8f%n", epoch, loss);
        }
        double loss = runPass(model, validation, false);
        System.out.printf(Locale.ROOT, "validation_targets=%d validation_loss=%.8f perplexity=%.8f%n",
                validation.size() - 1, loss, Math.exp(loss));
    }

    /** Score each adjacent pair once. Only training windows update the weights. */
    static double runPass(TransformerModel model, List<Integer> tokens, boolean train) {
        double loss = 0;
        int targets = tokens.size() - 1;
        for (int start = 0; start < targets; start += CONTEXT) {
            int length = Math.min(CONTEXT, targets - start);
            int[] input = new int[length];
            for (int i = 0; i < length; i++) {
                input[i] = tokens.get(start + i);
            }
            double[][] logits = model.forward(input);
            double[][] gradient = train ? new double[length][logits[0].length] : null;
            for (int i = 0; i < length; i++) {
                int target = tokens.get(start + i + 1);
                loss += NextTokenLoss.crossEntropy(logits[i], target, train ? gradient[i] : null);
            }
            if (train) {
                model.backward(gradient);
                model.updateWeights(LEARNING_RATE);
            }
        }
        return loss / targets;
    }
}
