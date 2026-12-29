### Fabric inspection • 24 × 24 grayscale
This two-convolution Keras model assigns one of five labels to each synthetic cloth patch. It was trained on 1890 patches from 45 rolls, with separate validation and test rolls. The training examples show compact dark holes and thinner broken threads. Faint oil marks can resemble normal weave.

**Compression.** On 630 unseen patches Keras reached 92.38% accuracy and INT8 reached 92.70%. The signed 8-bit model takes 13,240 bytes versus 33,496 bytes for FP32 Lite, a 60.5% reduction. Rounding intermediate values can shift close decisions.

**Operational limits.** It identified 30/31 holes (96.8%), averaged 80.6% recall across the three remaining defects and raised false alarms on 0.8% of good cloth. The host median was 0.261 ms and p99 was 0.357 ms. This small hole sample cannot establish reliability on real machinery.

**Camera change.** Accuracy on 560 untouched patches was 92.50% (-0.20 percentage points). The lowest recall change was for hole (-5.1 points). On good cloth, mean intensity changed from 129.4 to 162.5 and within-patch contrast from 16.8 to 12.8. Differences in contrast or texture could change how clearly small defects stand out. Different rolls and class proportions also affect this comparison, so camera causation remains uncertain.

**Decision.** Keep the classifier in supervised evaluation. Do not use it to stop a loom automatically or to clear damaged, blank or unfamiliar images. Collect paired images of identical cloth under both cameras and measure missed holes, false alarms and latency on the intended device before deployment.