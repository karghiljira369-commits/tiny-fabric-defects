# Task 6: Tiny Defect Model for an Edge Device

[Executed notebook](Tiny_Defect_Model.ipynb) · [Model card](edge_results/model_card.md) · [INT8 model](edge_results/fabric.tflite)

Karghil Karunakaran | Torodo AI & Machine Learning | Certificate project

Open the notebook in Google Colab and run all cells. It unpacks all four supplied synthetic inputs, trains for ten epochs and selects the lowest validation loss. The model uses two 3×3 convolutions and a five-class output. The saved run used 45 training, 12 validation and 15 test rolls without overlap. No new-camera images entered training or calibration.

| Metric | Old camera | New camera | Requirement |
|---|---:|---:|---:|
| INT8 accuracy | 92.70% | 92.50% | Descriptive |
| Holes detected | 30/31 | 22/24 | ≥95% |
| Mean recall across other defects | 80.61% | 84.71% | ≥88% |
| False alarms on good cloth | 0.78% | 3.47% | ≤4% |

The original Keras model scored 92.38%. Quantisation gained 0.32 percentage points on this test set. The two Lite exports fell from 33,496 to 13,240 bytes, within the 60 KB limit. Colab recorded 0.261 ms median and 0.357 ms p99 on one interpreter thread. Laptop and device speed remain unverified.

![New camera errors](edge_results/INT8_new_camera.png)

Two new-camera holes were labelled as oil marks. Brighter, lower-contrast images may obscure defect boundaries. A change in cloth mix is another possible explanation. Before deployment, compare paired camera views and improve broken-thread and oil-mark detection.

The notebook produces Task6-results.zip. To validate a fresh download with Python, NumPy and pandas, run `python verify.py Tiny_Defect_Model.ipynb Task6-results.zip`. The edge_results directory contains the original outputs. The script task6.py uses the data directory directly. ChatGPT assisted with code, analysis and documentation.
