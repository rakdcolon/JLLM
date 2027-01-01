import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class SmallEvaluationTest {
    public static void main(String[] args) {
        TransformerModel model = new TransformerModel(256, 8, 2, 1, 16, 8, 42);
        // 2,112 embeddings + 568 block parameters + 2,304 output weights and biases.
        check(model.parameterCount() == 4_984, "tiny model parameter count");
        check(new TransformerModel(280, 32, 4, 2, 128, 64, 42).parameterCount() == 45_400,
                "evaluation model parameter count");

        double[][] first = model.forward(new int[]{1, 2, 3});
        double[][] changed = model.forward(new int[]{1, 2, 4});
        check(Arrays.equals(first[1], changed[1]), "a future token affected its prediction");

        List<Integer> tokens = List.of(1, 2, 3, 4, 1, 2);
        double before = SmallEvaluation.runPass(model, tokens, false);
        SmallEvaluation.runPass(model, tokens, true);
        double after = SmallEvaluation.runPass(model, tokens, false);
        check(Double.isFinite(after) && before != after, "training did not produce a new finite loss");
        check(after == SmallEvaluation.runPass(model, tokens, false), "validation changed the model");
        check(after == trainedLoss(tokens, 42), "same seed gave different losses");
        check(after != trainedLoss(tokens, 43), "seed did not affect initialization");

        checkTokenWeighting();
        System.out.println("Small evaluation checks passed");
    }

    private static double trainedLoss(List<Integer> tokens, long seed) {
        TransformerModel model = new TransformerModel(256, 8, 2, 1, 16, 8, seed);
        SmallEvaluation.runPass(model, tokens, true);
        return SmallEvaluation.runPass(model, tokens, false);
    }

    private static void checkTokenWeighting() {
        // Fixed probabilities of 1/4 and 3/4. The last window has only one target.
        TransformerModel model = new TransformerModel(2, 2, 1, 0, 4, 64, 42);
        for (double[] row : model.Wout) {
            Arrays.fill(row, 0);
        }
        model.bout[1] = Math.log(3);
        List<Integer> tokens = new ArrayList<>(Collections.nCopies(65, 0));
        tokens.add(1);
        double expected = (64 * Math.log(4) + Math.log(4.0 / 3)) / 65;
        double actual = SmallEvaluation.runPass(model, tokens, false);
        check(Math.abs(expected - actual) < 1e-12, "incorrect shifted targets or mean loss");
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
