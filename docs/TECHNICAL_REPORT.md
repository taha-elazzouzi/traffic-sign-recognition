# Report outline
1. Problem, objectives, GTSRB, class imbalance.
2. Preprocessing, augmentation, track-based split.
3. Theory
   - Convolution: y(i,j,k) = sum over m,n,c of w(m,n,c,k) x(i+m,j+n,c) + b(k). Weights are shared across positions.
   - ReLU: f(x) = max(0,x). Max pooling keeps the largest value in each window.
   - Batch normalisation: (x - mean) / sqrt(var + eps), then learned scale and shift.
   - Softmax: p_i = exp(z_i) / sum_j exp(z_j). Cross-entropy: L = -log p_true.
   - Backpropagation: chain rule from the loss to each weight; dL/dz = p - onehot(y). AdamW updates the weights.
   - Transfer learning: reuse ImageNet features, replace the classifier, fine-tune with a small learning rate.
4. Models: custom CNN and MobileNetV3-Small (depthwise separable convolutions, squeeze-excite, h-swish).
5. Metrics: precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = harmonic mean; confusion matrix.
6. Results and error analysis (artifacts/evaluation).
7. Limitations and future work.
