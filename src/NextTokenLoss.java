/** Next-token cross-entropy in nats for one position. */
final class NextTokenLoss {
    private NextTokenLoss() {}

    /** Pass null for gradient when scoring without backpropagation. */
    static double crossEntropy(double[] logits, int target, double[] gradient) {
        double max = Double.NEGATIVE_INFINITY;
        for (double value : logits) {
            max = Math.max(max, value);
        }
        double sum = 0;
        for (double value : logits) {
            sum += Math.exp(value - max);
        }
        if (gradient != null) {
            for (int i = 0; i < logits.length; i++) {
                gradient[i] = Math.exp(logits[i] - max) / sum;
            }
            gradient[target] -= 1;
        }
        return Math.log(sum) - (logits[target] - max);
    }
}
