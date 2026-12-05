# BWSH

![BWSH Figure 1](./Fig1.png)

PyTorch implementation of *Bit-Wise Stable Hashing with Calibrated Completion for Incomplete Cross-Modal Retrieval*. [Paper (OpenReview)](https://openreview.net/forum?id=HxVq67CX7a)

## Environment

The paper uses Python 3.8.19, PyTorch 2.0.1, and CUDA 11.7. With CUDA-enabled PyTorch and a matching torchvision installed, install the remaining packages:

```bash
python -m pip install numpy scipy pillow tqdm regex ftfy prefetch-generator
```

## Prepare the dataset

Download the original images and prepare the metadata following the [DSPH dataset instructions](https://github.com/QinLab-WFU/DSPH#processing-dataset).

| Dataset | Folder under `/home/data/CMR_Data/` | Caption file from DSPH |
| --- | --- | --- |
| MIRFlickr-25K | `MirFlickr/` | `caption.mat` |
| NUS-WIDE | `NUS/` | `caption.txt` |
| MS COCO | `COCO/` | `caption.mat` |

Place `index.mat`, `label.mat`, and the caption file in the dataset folder. Make sure the image paths in `index.mat` resolve from the repository root. If your data is elsewhere, update the three data paths in `Trainer._init_dataset` in [train/hash_train.py](train/hash_train.py).

The training scripts default to `caption.txt`. For DSPH's MIRFlickr-25K and MS COCO files, set `caption_file="caption.mat"` in the corresponding training script.

## Download the CLIP checkpoint

Download OpenAI's **ViT-B/32** checkpoint and save it as `ViT-B-32.pt` in the repository root, next to the training scripts. [Download checkpoint](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) · [OpenAI CLIP model list](https://github.com/openai/CLIP/blob/main/clip/clip.py)

## Train and evaluate

From the repository root, run the command for your dataset:

```bash
python main_flicker.py  # MIRFlickr-25K
python main_nus.py      # NUS-WIDE
python main_coco.py     # MS COCO
```

Each script evaluates both image-to-text and text-to-image retrieval. By default, it runs all nine combinations of missing rates (0.5, 0.7, 0.9) and hash lengths (16, 32, 64 bits). For a single run, set e.g. `missing_rates = [0.5]` and `output_dims = [32]` at the top of the script.

The best mean average precision (mAP) for each direction is written to `best_map.csv` in the run's `save_dir`.
