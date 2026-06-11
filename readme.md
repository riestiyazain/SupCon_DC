# SupCon_DC: Contrastive Learning and Classification

Image and video processing pipelines often encounter distortions due to varying environments and operational conditions. SupCon_DC introduces a novel Supervised Contrastive (SupCon) framework that creates contrastive views for the encoder, enabling effective learning of the distortion manifold with limited labeled data. The framework is designed for few-shot training and is evaluated in cross-dataset settings.

![Contrastive views](assets/views.jpg)

![Two-phase framework](assets/two_stage.jpg)

## Reproducing results
We have compiled the materials needed to reproduce the result reported in the paper such as frames for video datasets (VSQuaD, LVQ, and PVD4RCV), KADID10k 1 JoD images, as well as weights for SupCon for each few-shot configuration across various datasets. The materials are available in Zenodo: https://doi.org/10.5281/zenodo.20594569 

For example to obtain accuracy in Figure 5, the baseline accuracy for 3shot is obtained with:
```bash 
python3 train_classifier_head_stratified.py \
     --csv_dir dataset/csv_kfold_splits_5common_distortion/kadid10k/csv_kfold_3shot \
     --n_split 10 \
     --output_dir OUTPUT_PATH \
     --root_dir PATH_TO_kadid10k/images \
```
The accuracy with SupCon weights (best_model.pth available in Zenodo named kadid10k_5classes_3shot.zip) is obtained with:

```bash 
python3 train_classifier_head_stratified.py \
     --csv_dir dataset/csv_kfold_splits_5common_distortion/kadid10k/csv_kfold_3shot \
     --n_split 10 \
     --model_path PATH_TO_best_model.pth \ 
     --output_dir OUTPUT_PATH \
     --root_dir PATH_TO_kadid10k/images \
     --load_contrastive \
     --freeze_backbone
```

## Dataset 
 We provide pre-generated stratified k-fold splits for both SupCon and classifier training in the `dataset/csv_kfold_splits_*/` directories. Please adjust the path if you wish to use the provided folds. Otherwise, you can create your own using `create_stratified_csv.py`. Note that for VSQuaD, there are only 3 video scenes that contains all the distortion classes, therefore the splits availabe only for 1shot and 2shots (which we considered full shots).

for KADID10k: https://database.mmsp-kn.de/kadid-10k-database.html
for TID2013: https://www.ponomarenko.info/tid2013.htm
for CSIQ: https://s2.smu.edu/~eclarson/csiq.html
for LVQ: https://github.com/zakopz/LVQ_Database
for VSQuaD: https://www.l2ti.univ-paris13.fr/VSQuad/VSQAD2022_final_version/
for PVD4RCV: https://www-l2ti.univ-paris13.fr/Databases/PVD4RCV/ 


## Training Contrastive Model
We have provided the hyperparameters used to obtain result in the paper in `configs/contrastive/` folder. 
```bash
python3 train_contrastive_stratified.py \
    --config configs/contrastive/exp_kadid_stratified.yaml \
    --output_dir PATH_FOR_OUTPUT \
    --n_splits NUMBER_OF_FOLDS \
    --csv_dir PATH_TO_DATASET_FOLDS_CSV_DIR \
    --n_shots NUMBER_OF_SHOTS_FOR_SupCon
```

## Training Classifier Head
to train the baseline for classifier:
```bash
python3 train_classifier_head_stratified.py \
    --csv_dir PATH_TO_DATASET_FOLDS_CSV_DIR \
    --n_split NUMBER_OF_FOLDS \
    --model_name ResNet \
    --output_dir PATH_FOR_OUTPUT
```

## Loading Contrastive Weights
To train classifier with SupCon weights loaded, use flag `--freeze_backbone` and `load_contrastive`
```bash
python3 train_classifier_head_stratified.py \
    --csv_dir PATH_TO_DATASET_FOLDS_CSV_DIR \
    --n_split NUMBER_OF_FOLDS \
    --model_name ResNet \
    --output_dir PATH_FOR_OUTPUT \
    --model_path PATH_TO_BEST_SUPCON_MODEL_PTH \
    --load_contrastive \
    --freeze_backbone
```

## Plotting SupCon Embeddings
![UMAP example on paper appendix](assets/embeddings.jpg) 
To visualize the embeddings of SupCon, as in the appendix for cross dataset evaluation KADID10k - TID2013:
```bash
python3 eval.py \
    --model_name ResNet \
    --model_path PATH_TO_BEST_SUPCON_MODEL_PTH\
    --output_path PATH_FOR_OUTPUT \
    --eval_csv dataset/csv_kfold_splits_5common_distortion/TID2013/csv_all.csv \
    --custom_labels "Additive Gaussian noise" "Gaussian blur" "jpeg compression" "jpeg2000 compression" "Contrast change"
```

## 1 JoD evaluation
Please download HDRVDP v3 https://hdrvdp.sourceforge.net/wiki/#What_is_new_in_HDR-VDP-3 and KADID10k MATLAB code for distorted image generation https://database.mmsp-kn.de/kadid-10k-database.html . The grid search to (in MATLAB .m) to find distortion parameters to obtain 1 JoD is available in `dataset/KADID10k_1JoD/`

