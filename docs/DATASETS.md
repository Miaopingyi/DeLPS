# Data Preparation

Use the dataset providers’ images and split files. Keep patient identifiers and restricted images out of version control.

## Base-to-novel and cross-modality

Use these case-sensitive directory keys: CHMNIST, COVID_19, DermaMNIST, KneeXray, Kvasir, LungColon (LC25000), OCTMNIST and RETINA. For each key NAME place images under `data/NAME/NAME/` and the split at `data/NAME/split_NAME.json`. Each row contains a relative path, integer label and class name. For example, a fragment of the CHMNIST format is

```json
{
  "train": [["adipose_tissue/example1.tif", 0, "adipose tissue"]],
  "test": [["adipose_tissue/example2.tif", 0, "adipose tissue"]]
}
```

Include every class and at least 16 distinct training examples per source class. The loader checks train/test path disjointness. Confirm patient-level separation in the original splits. Sorted labels are divided at ceil(C/2). Only the first half supplies support images and teacher candidates. At evaluation base and novel use separate label spaces. Cross-modality trains on all OCTMNIST classes and evaluates each of the seven other domains separately.

## Cross-site

Train on all DermaMNIST classes. Each target uses its own matched label space.

* Derm7pt uses `Derm7pt/release_v0/meta/meta.csv` and `Derm7pt/release_v0/images/`. Evaluate clinic and derm separately. Keep non-metastatic melanoma, nevi, basal cell carcinoma, vascular lesions and dermatofibroma.
* MILK10k uses `MILK10k/MILK10k_Training_GroundTruth.csv`, `MILK10k/MILK10k_Training_Metadata.csv` and `MILK10k/MILK10k_Training_Input/<lesion_id>/<isic_id>.jpg`. Select dermoscopic images with AKIEC, BCC, BKL, DF, NV, MEL or VASC labels.
* PH2 uses `PH2/PH2_dataset.xlsx` and `PH2/trainx/<image_name>.bmp`. Merge common and atypical nevi. Keep melanoma separate.

## Teacher descriptions

Provide a UTF-8 JSON file keyed by training class name, with underscores replaced by spaces. Each value is a list of at least 30 distinct English descriptions. CLIP ranks descriptions by mean similarity to same-class support images and selects the top 30. Training reads the descriptions locally.

To convert a Python file containing a literal `BIOMEDCOOP_TEMPLATES` dictionary, run

```bash
mkdir -p private
python scripts/export_candidates.py /path/to/prompt_templates.py private/candidates.json
```
