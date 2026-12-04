# Thermal–visible pedestrian detection

This repository accompanies experiments on pedestrian detection from fused visible and thermal images. E3, E5, and E6 apply convolutional block attention modules (CBAM) to YOLO detectors trained on discrete wavelet transform (DWT) fused LLVIP images.

## Held-out test results

| Experiment | Detector | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| [E2](#collaborator-experiment-e2) | Dual-stream YOLO11l with P5 residual channel attention | 0.9145 | 0.8418 | 0.9072 | 0.5517 |
| [E1](#collaborator-experiment-e1) | ICA-CA, dual-stream RGB and thermal | 0.9666 | 0.9374 | 0.9728 | 0.6300 |
| [E3](results/E3) | YOLOv12s, CBAM on the P5 neck output | 0.9426 | 0.8768 | 0.9446 | 0.5935 |
| [E5](results/E5) | YOLO11s, CBAM before detection | 0.9663 | 0.8965 | 0.9630 | 0.6342 |
| [E6](results/E6) | YOLO11s, four detection scales including P2, with CBAM | 0.9607 | 0.8889 | 0.9570 | 0.6099 |

E1 recorded the highest mAP@0.50 (97.28%), and E5 recorded the highest mAP@0.50:0.95 (63.42%). E1 used the matched strict-v3 protocol. E2 used paired inputs with a different training and preprocessing pipeline. E3, E5, and E6 used DWT-fused inputs and their own evaluation scripts. These are results from the recorded runs. The matched ICAFusion baseline is the direct comparison for E1's channel-attention change. [E1 test summary](https://github.com/Shivam-Singh-Rajawat/RGB-Thermal-Surveillance/blob/658b884c1e8d511b5a11d514108fe6e8d69ad080/ICA-CA-E1/evaluation/e1_test_summary.json) · [E2 test summary](https://github.com/Shivam-Singh-Rajawat/RGB-Thermal-Surveillance/blob/658b884c1e8d511b5a11d514108fe6e8d69ad080/ICA-CA-E2/results/evaluation_50245.mgmt01/official_test.json) · [Full-precision E3, E5, and E6 metrics](results/test_summary.csv)

Each results folder contains the original training arguments with cluster paths shortened, the per-epoch training and validation metrics, training time, and selected test plots. Each experiment folder contains its reported best checkpoint under `artifacts/best.pt`. The published checkpoints retain the original model tensors and use relative paths in the saved training metadata. [Checkpoint checksums](SHA256SUMS)

## Colab notebook evaluation results

These results come from the saved outputs of the original Colab notebooks. Each row uses the best checkpoint from its notebook run.

| Notebook experiment | Split | Images | Pedestrian instances | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [YOLO11s baseline with DB4 fusion](notebooks/llvip_db4_fusion_and_yolo11_baseline.ipynb) | Validation | 1,202 | 3,336 | 0.9568 | 0.9559 | 0.9813 | 0.6682 |
| YOLO11s baseline with DB4 fusion | Held-out test | 3,463 | 8,302 | 0.9591 | 0.9042 | 0.9593 | 0.6086 |
| [YOLOv12s + CBAM with DWT fusion](notebooks/llvip_dwt_fusion_and_yolov12_cbam.ipynb) | Validation | 1,202 | 3,403 | 0.959 | 0.953 | 0.984 | 0.671 |
| YOLOv12s + CBAM with DWT fusion | Held-out test | 3,463 | 8,302 | 0.9497 | 0.8918 | 0.9560 | 0.6084 |

The YOLOv12s + CBAM validation row uses the final checkpoint validation summary at its printed precision. The same notebook also ran a COCO-format test evaluation with a limit of 100 detections per image. It reported AP@0.50 of 0.951 and AP@0.50:0.95 of 0.607.

## Collaborator experiment E1

Shivam Singh Rajawat's paired-input experiments are pinned together at collaborator commit `658b884` in the [ICA-CA submodule](experiments/ICA_CA). The E1 folder includes the matched ICAFusion baseline, evaluation reports, and the two original Git LFS checkpoints. [E1 documentation](https://github.com/Shivam-Singh-Rajawat/RGB-Thermal-Surveillance/blob/658b884c1e8d511b5a11d514108fe6e8d69ad080/ICA-CA-E1/README.md) · [Matched comparison](https://github.com/Shivam-Singh-Rajawat/RGB-Thermal-Surveillance/blob/658b884c1e8d511b5a11d514108fe6e8d69ad080/ICA-CA-E1/evaluation/comparison.csv)

From an existing clone, initialize the submodule and retrieve the E1 and ICAFusion checkpoints, about 483 MB combined.

```bash
git lfs install
git submodule update --init experiments/ICA_CA
git -C experiments/ICA_CA lfs pull
```

Run the E1 scripts from `experiments/ICA_CA/ICA-CA-E1` with the requirements in that folder.

## Collaborator experiment E2

E2 uses parallel YOLO11l backbones with cross-attention at P3, P4 and P5 and residual channel attention after P5 fusion. It recorded **90.7248% AP50** and **55.1661% AP50:95** on 3,463 official LLVIP test pairs. Its **65,747,863 parameters** represent a **45.38% reduction** from E1. E2 used different preprocessing and training, so the comparison describes the archived configurations. [E2 documentation](https://github.com/Shivam-Singh-Rajawat/RGB-Thermal-Surveillance/blob/658b884c1e8d511b5a11d514108fe6e8d69ad080/ICA-CA-E2/README.md) · [E2 official test and validation records](https://github.com/Shivam-Singh-Rajawat/RGB-Thermal-Surveillance/tree/658b884c1e8d511b5a11d514108fe6e8d69ad080/ICA-CA-E2/results)

The E2 folder includes model source, training logs, checkpoint-selection records and evaluation code. The archived report identifies the selected epoch-20 checkpoint by SHA-256. The pinned public revision and release assets contain the E1 and ICAFusion weights.

## Reproduce the experiments

The E3, E5, and E6 cluster runs used an NVIDIA H100, Python 3.9.18, PyTorch 2.8.0 with CUDA 12.8, and Ultralytics 8.4.208. The scripts select CUDA device 0 for training and test evaluation.

1. Create and activate a Python environment. To match the recorded CUDA setup, install the matching PyTorch and Torchvision builds, then install the experiment dependencies.

   ```bash
   python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
   python -m pip install -r requirements.txt
   ```

2. Obtain the registered visible and thermal pairs and annotations from the dataset authors. The [DWT Colab notebook](notebooks/llvip_dwt_fusion_and_yolov12_cbam.ipynb) records the DB4 level-2 fusion and dataset preparation workflow. Review its Drive paths when running it in your own Colab. The [YOLO11 baseline notebook](notebooks/llvip_db4_fusion_and_yolo11_baseline.ipynb) records an earlier exploratory workflow. [LLVIP dataset and citation](https://github.com/bupt-ai-cz/LLVIP)

3. Arrange the fused images and YOLO labels under `images/{train,val,test}` and `labels/{train,val,test}` inside the dataset folder. Keep the held-out test split separate. The [validation split script](E3_YOLOv12_CBAM_Neck/prepare_val.py) records the deterministic 10% training split with seed 42 and moves the selected pairs. Use it on a copy of the dataset with an empty validation split. Create `llvip_dwt.yaml` in the fused dataset folder using this layout.

   ```yaml
   path: /absolute/path/to/LLVIP_DWT_Fused
   train: images/train
   val: images/val
   test: images/test
   names:
     0: person
   ```

4. Place the Ultralytics base checkpoint `yolo12s.pt` in the E3 folder for training. Place `yolo11s.pt` in the E5 and E6 folders for training and evaluation. With Ultralytics installed, you can fetch a base checkpoint by running `python -c "from ultralytics import YOLO; YOLO('yolo12s.pt')"` or its `yolo11s.pt` equivalent from the relevant experiment folder. [Ultralytics model assets](https://github.com/ultralytics/assets/releases)

5. From the repository root, set the dataset location and run the desired script. This example evaluates E5 with its published checkpoint.

   ```bash
   export LLVIP_DATA_YAML=/absolute/path/to/LLVIP_DWT_Fused/llvip_dwt.yaml
   python E5_YOLO11s_CBAM_Detect_Results/test_e5.py
   ```

   In PowerShell, set the same variable with `$env:LLVIP_DATA_YAML = 'C:\path\to\LLVIP_DWT_Fused\llvip_dwt.yaml'`. The default location is `~/LLVIP_Research/LLVIP_DWT_Fused/llvip_dwt.yaml`.

| Experiment folder | Train | Evaluate |
| --- | --- | --- |
| [E3_YOLOv12_CBAM_Neck](E3_YOLOv12_CBAM_Neck) | `train_e3.py` | `evaluate_e3.py` |
| [E5_YOLO11s_CBAM_Detect_Results](E5_YOLO11s_CBAM_Detect_Results) | `train_e5.py` | `test_e5.py` |
| [E6_YOLO11s_CBAM_P2](E6_YOLO11s_CBAM_P2) | `train_e6.py` | `test_e6.py` |

To evaluate a newly trained checkpoint, set `BEST_CHECKPOINT` to its path under the experiment's `runs/` directory. The included PBS launchers are optional cluster entry points. Submit them from the experiment folder and set `CUDA_MODULE` or `RESEARCH_VENV` as needed for your cluster.

The LLVIP authors provide the dataset separately under their terms. The checkpoint metadata identifies Ultralytics' AGPL-3.0 licensing. [LLVIP terms](https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md), [Ultralytics licensing](https://www.ultralytics.com/license)
