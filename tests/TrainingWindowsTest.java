import java.util.ArrayList;
import java.util.List;

public class TrainingWindowsTest {
    public static void main(String[] args) {
        // Alternate two disjoint ranges so all 9,999 adjacent pairs are distinct.
        List<Integer> tokens = new ArrayList<>();
        for (int a = 0; a < 50; a++) {
            for (int b = 50; b < 150; b++) {
                tokens.add(a);
                tokens.add(b);
            }
        }

        checkEpochs(tokens, 128, 79, 15);
        checkEpochs(tokens.subList(0, 9), 4, 2, 4);
        checkEpochs(tokens.subList(0, 10), 4, 3, 1);
        checkEpochs(tokens.subList(0, 6), 1, 5, 1);
        checkEpochs(tokens.subList(0, 2), 128, 1, 1);

        for (int invalid : new int[] {0, -1}) {
            try {
                Main.trainEpoch(new CheckingModel(tokens, 1), tokens, invalid, 0.001);
                throw new AssertionError("Accepted context " + invalid);
            } catch (IllegalArgumentException expected) {
                // A nonpositive context cannot advance through the corpus.
            }
        }
        System.out.println("Training window checks passed.");
    }

    private static void checkEpochs(List<Integer> tokens, int context, int windows, int tail) {
        CheckingModel model = new CheckingModel(tokens, context);
        for (int epoch = 0; epoch < 2; epoch++) {
            model.position = 0;
            model.updates = 0;
            model.loss = 0;
            double loss = Main.trainEpoch(model, tokens, context, 0.001);
            check(model.position == tokens.size() - 1, "Missing pairs");
            check(model.updates == windows, "Wrong update count");
            check(model.length == tail, "Wrong final window length");
            check(Math.abs(loss - model.loss / model.position) < 1e-10, "Wrong mean loss");
        }
    }

    // Observe the real forward and backward passes without collecting windows.
    private static class CheckingModel extends TransformerModel {
        final List<Integer> tokens;
        final int context;
        int position, length, updates;
        double loss;

        CheckingModel(List<Integer> tokens, int context) {
            super(150, 4, 1, 1, 8, context);
            this.tokens = tokens;
            this.context = context;
        }

        @Override
        public double[][] forward(int[] inputs) {
            length = inputs.length;
            check(length > 0 && length <= context, "Invalid window length " + length);
            double[][] logits = super.forward(inputs);
            for (int t = 0; t < length; t++) {
                check(inputs[t] == tokens.get(position + t), "Wrong input at " + (position + t));
                double sum = 0;
                for (double logit : logits[t]) sum += Math.exp(logit);
                loss += Math.log(sum) - logits[t][tokens.get(position + t + 1)];
            }
            return logits;
        }

        @Override
        public void backward(double[][] gradients) {
            check(gradients.length == length, "Input and target counts differ");
            for (double[] row : gradients) {
                // Only the next token has a negative softmax cross-entropy gradient.
                int target = tokens.get(position + 1);
                check(row[target] < 0, "Wrong target at " + position);
                position++;
            }
            super.backward(gradients);
        }

        @Override
        public void updateWeights(double learningRate) {
            super.updateWeights(learningRate);
            updates++;
        }
    }

    private static void check(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
