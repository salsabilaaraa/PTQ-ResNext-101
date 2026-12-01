# Post-Training Quantization with ResNeXt-101 for Efficient and Optimum Ultrasound-Based Breast Cancer Classification

![Research workflow](README/research_workflow.png)

This repository contains the implementation, experiment results, and figures of the undergraduate thesis *Post-Training Quantization untuk Klasifikasi Kanker Payudara Berbasis Ultrasonografi yang Efisien secara Komputasi* (Bachelor of Information Technology, School of Computing, Telkom University) and its accompanying paper. The work compares three residual CNNs for benign/malignant breast ultrasound (US) classification, selects a balanced decision threshold with the G-Mean criterion, and applies post-training quantization (PTQ) to the best model so that it becomes smaller and faster with only a small drop in classification performance.

## Thesis Overview

| Item | Description |
| --- | --- |
| Thesis title | Post-Training Quantization for Computationally Efficient Breast Cancer Ultrasound Classification |
| Paper title | Post-Training Quantization with ResNeXt-101 for Efficient and Optimum Ultrasound-Based Breast Cancer Classification |
| Author | Salsabila Rahayu Putri (103032330153) |
| Supervisors | Dr. Aji Gautama Putrada, S.T., M.T.; Khalis Sofi, S.Kom., M.Mt. |
| Domain | Medical image classification, efficient deep learning |
| Dataset | BUSI + Mendeley breast ultrasound images, 895 images |
| Classes | Benign, Malignant |
| Candidate models | ResNet-50, ResNet-101, ResNeXt-101 (32×8d), ImageNet-pretrained |
| Threshold selection | G-Mean on out-of-fold predictions, t\* = 0.56 |
| Quantization | Dynamic INT8 and Static INT8 PTQ (PyTorch, oneDNN) |
| Main result | Static INT8 ResNeXt-101: 331.91 MB → 84.71 MB (CR 3.92×), 446.38 → 172.30 ms/image, accuracy 95.53% → 93.85%, AUC 99.09% → 98.38% |

## Chapter I: Introduction

Breast cancer is a leading cause of cancer death among women. GLOBOCAN reported 2,296,840 new cases and 666,103 deaths in 2022, so early detection is essential. Ultrasound is widely used for breast screening because it is noninvasive, radiation-free, affordable, and accessible, but its interpretation depends heavily on the operator's and radiologist's experience and is affected by speckle noise.

Convolutional neural networks (CNNs) classify breast US images with high accuracy. Previous work, however, focuses mostly on accuracy. Large CNNs need a lot of memory, computation, and inference time, which makes them hard to deploy on resource-limited devices such as portable US machines. Quantization reduces this cost by representing weights and activations with lower numerical precision, yet its use for US-based breast cancer classification is still limited.

**Research questions**

1. How do ResNet-50, ResNet-101, and ResNeXt-101 compare for US-based breast cancer classification on the combined BUSI and Mendeley dataset under 5-fold cross-validation?
2. How can the G-Mean criterion set a classification threshold that balances sensitivity and specificity for the best model?
3. How does PTQ affect the balance between classification performance and computational efficiency of the best model?

**Scope**

- Public datasets only (BUSI and Mendeley), no primary hospital data
- Binary classification (benign vs. malignant); the normal class exists only in BUSI
- Ultrasound only; no mammography, MRI, or CT
- No transformer models, because only an 8 GB GPU was available
- No clinical, web, mobile, or embedded application; the focus is classification performance and computational efficiency

## Chapter II: Literature Review

Prior studies cover the three building blocks of this work separately:

| Study | BUSI + Mendeley | ResNeXt-101 | PTQ |
| --- | :---: | :---: | :---: |
| Wan et al. — CNN vs. ML vs. AutoML on breast US | ✓ | | |
| Hossain et al. — VGG16 transfer learning on breast US | ✓ | | |
| Acosta-Jiménez et al. — ResNeXt/RegNet for diabetic retinopathy | | ✓ | |
| Toma et al. — ResNeXt on breast histopathology (BreakHis) | | ✓ | |
| Hussain et al. — quantized transfer learning for nail melanoma | | | ✓ |
| Garifulla et al. — PTQ of CNNs for breast tumor US on portable devices | | | ✓ |
| **This work** | ✓ | ✓ | ✓ |

**Research gaps**

- Studies on the combined BUSI + Mendeley dataset report accuracy (about 91%) but do not evaluate model size or inference latency.
- ResNeXt-101 performs strongly on other medical images thanks to its cardinality (parallel grouped-convolution paths), but it has not been evaluated on breast US images.
- PTQ reduces model size by about 75% for breast US CNNs, but it was evaluated on a single private dataset and on smaller architectures.

**Key concepts**

- **ResNeXt** extends ResNet with *cardinality*, the number of parallel transformation paths in each residual block (split–transform–merge with grouped convolution). ResNeXt-101 32×8d uses cardinality 32.
- **PTQ** converts a trained FP32 model to lower precision without retraining. Dynamic PTQ quantizes weights and computes activation ranges at runtime. Static PTQ also quantizes activations using ranges measured on calibration data.
- **G-Mean** is the geometric mean of sensitivity and specificity. It is high only when both are high, so it suits imbalanced data better than the default 0.5 threshold.

## Chapter III: Research Methodology

### Dataset and preprocessing

| Source | Benign | Malignant | Normal (excluded) |
| --- | ---: | ---: | ---: |
| BUSI | 437 | 210 | 133 |
| Mendeley | 100 | 150 | — |

RGB-histogram comparison of the initial 1,030 images found two identical BUSI images with different labels (`benign (433).png` and `malignant (145).png`); both were removed. After excluding the normal class, 895 images remain (536 benign, 359 malignant).

![BUSI dataset examples](README/busi_examples.png)

![Mendeley dataset examples](README/mendeley_examples.png)

All images are stored as PNG and preprocessed with a 5×5 median filter (speckle reduction) and CLAHE (clip limit 2.0, tile grid 8×8), then converted to RGB and resized to 224×224. A stratified split gives 716 TrainVal images and 179 independent test images (107 benign, 72 malignant). TrainVal is divided into stratified 5-fold CV. The test set is used only for the final evaluation.

### System architecture

![System architecture](README/system_architecture.png)

The preprocessed image passes through the CNN backbone and a classification head (BatchNorm1d → Dropout 0.5 → Linear). A sigmoid gives the malignant probability, which is compared with the optimal threshold. The FP32 model is evaluated together with its Dynamic INT8 and Static INT8 versions.

### Training configuration

| Item | Setting |
| --- | --- |
| Pretrained weights | ImageNet (torchvision); ResNet-50 25.56M, ResNet-101 44.55M, ResNeXt-101 32×8d 88.79M parameters |
| Loss | BCEWithLogitsLoss with positive-class weighting and label smoothing 0.1 |
| Augmentation (train only) | RandomAffine (rotation ±15°, translation 10%, scale 0.9–1.1, shear 5°), ColorJitter (brightness 0.1, contrast 0.2), horizontal flip p = 0.5 |
| CV training | AdamW, lr 3×10⁻⁴ with differential lr (backbone × 0.2), weight decay 3×10⁻⁴, batch 32, 30 epochs, ReduceLROnPlateau on validation AUC, best checkpoint by validation AUC |
| Model selection | Highest mean CV AUC |
| Final FP32 baseline | Best model retrained on all TrainVal data for 30 epochs (AdamW, CosineAnnealingLR) |

### Threshold optimization

The threshold is selected from the out-of-fold predictions of the five CV models, so the test set is never used. Malignant is the positive class.

$$t^* = \arg\max_t \sqrt{\frac{TP(t)}{TP(t)+FN(t)} \times \frac{TN(t)}{TN(t)+FP(t)}}$$

The same t\* is applied to the FP32 baseline and every PTQ variant.

### Post-training quantization

Each floating-point value $r$ is mapped to an 8-bit integer with scale factor $s$ and zero-point $z$:

$$Q(r) = \mathrm{round}\left(\frac{r}{s}\right) + z$$

- **Dynamic INT8:** `quantize_dynamic` on the Linear layers; activation ranges are computed at inference time, so no calibration data is needed.
- **Static INT8:** FX Graph Mode quantization of the Conv2d and Linear layers, calibrated with 300 TrainVal images. Activations use HistogramObserver (quint8, per-tensor affine); weights use PerChannelMinMaxObserver (qint8, per-channel symmetric).

Efficiency is measured with model size, compression ratio $CR = \mathrm{Size}_{FP32} / \mathrm{Size}_{INT8}$, and inference latency per image. Classification is measured with accuracy, precision, recall, F1-score, and AUC.

### Hardware and software

- Training: NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM), 16 GB RAM
- Quantization and inference: Intel Core 7 240H CPU, oneDNN backend
- Python 3.11, PyTorch 2.10, PyTorch Lightning 2.5.5, JupyterLab

## Chapter IV: Results and Discussion

### CNN architecture comparison

5-fold CV on TrainVal with threshold 0.5 (mean ± std):

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | AUC (%) |
| --- | --- | --- | --- | --- | --- |
| ResNet-101 | 89.95 ± 3.33 | 89.65 ± 3.18 | 84.69 ± 6.58 | 87.03 ± 4.64 | 95.76 ± 1.86 |
| ResNet-50 | 88.97 ± 2.77 | 85.94 ± 6.12 | 87.48 ± 6.31 | 86.42 ± 3.04 | 95.56 ± 1.66 |
| **ResNeXt-101** | 89.66 ± 1.51 | 86.79 ± 3.71 | 87.82 ± 4.24 | 87.19 ± 1.90 | **96.29 ± 1.02** |

ResNeXt-101 has the highest mean AUC, the highest recall and F1-score, and the smallest standard deviation in accuracy, recall, F1-score, and AUC, so it was selected as the FP32 baseline. ResNet-101 has the highest accuracy and precision but the lowest recall, meaning more malignant cases are missed. A paired t-test across folds found no statistically significant difference (lowest AUC p-value = 0.238, ResNet-50 vs. ResNeXt-101), a common limitation when only five folds are available.

![Training curves](README/training_curves.png)

### Threshold optimization with G-Mean

![Threshold optimization](README/threshold_gmean.png)

Sensitivity decreases and specificity increases as the threshold rises. G-Mean, Youden's J-statistic, and accuracy all peak at **t\* = 0.56**, where G-Mean = 90.57%, sensitivity = 87.11%, and specificity = 94.17%.

### Post-training quantization

Independent test set (179 images), threshold 0.56, inference on CPU:

| Variant | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | AUC (%) | Size (MB) | CR | Latency (ms/img) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline FP32 | 95.53 | 95.71 | 93.06 | 94.37 | 99.09 | 331.91 | 1.00× | 446.38 |
| Dynamic INT8 | 95.53 | 95.71 | 93.06 | 94.37 | 99.10 | 331.91 | 1.00× | 447.56 |
| **Static INT8** | 93.85 | 92.96 | 91.67 | 92.31 | 98.38 | **84.71** | **3.92×** | **172.30** |

![Model size](README/model_size.png)

![Latency](README/latency.png)

![Confusion matrices](README/confusion_matrix.png)

FP32 and Dynamic INT8 give identical predictions (104 benign and 67 malignant correct, 3 false positives, 5 false negatives). Static INT8 correctly classifies 102 benign and 66 malignant images, with 5 false positives and 6 false negatives, so total errors rise from 8 to 11 of 179.

**Discussion**

- Dynamic INT8 brings no efficiency gain because it quantizes only the Linear layer, while almost all ResNeXt-101 parameters are in convolution layers.
- Static INT8 quantizes Conv2d and Linear layers and reaches CR 3.92×, close to the theoretical 4× limit of moving from 32-bit to 8-bit. Model size drops by 74.48% and latency by 61.40%, consistent with the ~75% size reduction reported by Garifulla et al.
- The cost is a 1.68-percentage-point drop in accuracy, a 0.0071 drop in AUC, and one more false negative, which should be considered before clinical use.

## Chapter V: Conclusion and Recommendations

**Conclusions**

- ResNeXt-101 is the best of the three architectures, with mean CV AUC 0.9629 and standard deviation 0.0102.
- The G-Mean criterion gives an optimal threshold of 0.56 (G-Mean 90.57%), the best balance between sensitivity and specificity.
- Dynamic INT8 keeps the FP32 accuracy of 95.53% but does not improve efficiency. Static INT8 reduces model size by 74.48% and latency by 61.40% while keeping AUC at 0.9838, giving the best efficiency–performance trade-off on ResNeXt-101.

**Limitations and future work**

- Use clinical hospital data for external validation and a larger dataset
- Add the normal class for multi-class classification
- Compare ResNeXt-101 with transformer-based models when more compute is available
- Apply Quantization-Aware Training (QAT) to reduce the accuracy drop of Static INT8, especially for malignant lesions
- Measure latency on more hardware, including edge devices and portable US devices

## Repository Structure

```text
.
├── README.md
├── README/
│   └── figures used by this README
├── 01_training_cv_threshold.ipynb
│   └── data merge, split, 5-fold CV, paired t-test, retraining, G-Mean threshold
├── 02_quantization_and_test_evaluation.ipynb
│   └── Dynamic and Static INT8 PTQ, independent test-set evaluation
├── data.csv
│   └── list of the 895 images with labels and source
├── splits.csv
│   └── train/test split and fold assignment used in the paper
├── baseline_cv_summary.csv
│   └── CV mean ± std per model (Chapter IV table)
├── baseline_cv_ci.csv
│   └── 95% confidence intervals per model
├── baseline_ttest_summary.csv / baseline_ttest_detail.csv
│   └── paired t-test for all model pairs and metrics
├── cv_results/
│   ├── <model>_cv_folds.csv, <model>_cv_meta.json
│   └── <model>/fold_<k>/ training logs (metrics.csv, hparams.yaml)
├── single_model/
│   ├── best_threshold.json, threshold_sweep_oof.csv, threshold_curve.png
│   ├── final_train_config.json
│   └── train_log/ final retraining log
├── quantization_results/
│   └── PTQ comparison (CSV/JSON) and figures
├── training_curves/
│   └── train/validation curves, mean of 5 folds
├── eda_distribution.png, viz_preprocessing.png, viz_augmentation.png
├── requirements.txt
└── .gitignore
```

## Reproducing the Experiments

1. Download the datasets:
   - BUSI — W. Al-Dhabyani et al., *Data in Brief*, vol. 28, 2020, doi:10.1016/j.dib.2019.104863
   - Mendeley Breast Ultrasound Image — P. S. Rodrigues, Mendeley Data V1, 2018, doi:10.17632/wmy84gzngw.1
2. Place the images (PNG) one level above this repository, and remove `benign (433).png` and `malignant (145).png` from BUSI:

   ```text
   ../Dataset/Dataset_BUSI/benign/        ../Dataset/Dataset_BUSI/malignant/
   ../Dataset/Dataset_MENDELEY/benign/    ../Dataset/Dataset_MENDELEY/malignant/
   ```

3. Install the requirements and run the notebooks in order:

   ```bash
   pip install -r requirements.txt
   jupyter lab
   ```

   `01_training_cv_threshold.ipynb` trains the models and writes `single_model/best.ckpt` and `single_model/best_threshold.json`. `02_quantization_and_test_evaluation.ipynb` runs on CPU, loads that checkpoint, and produces the quantization results.

## Notes

- Model checkpoints (`*.ckpt`, `*.pth`) and dataset images are not included because of GitHub's file size limit and dataset licensing.
- Latency depends on hardware and background load. Re-running notebook 02 reproduces the classification metrics, model sizes, and compression ratio exactly, but latency varies slightly between runs.
- The "Peak Mem" values printed in notebook 02 come from Python `tracemalloc`, which does not track PyTorch's native tensor memory. They are not part of the reported results.
- The paths in `data.csv` and `splits.csv` use Windows separators.
- Figures used in this README are copied into the `README/` folder so the document renders on its own.
