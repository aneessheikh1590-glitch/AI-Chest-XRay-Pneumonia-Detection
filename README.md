# AI-Based Chest X-Ray Analysis and Pneumonia Detection Using Deep Learning and Explainable AI

> Educational and research use only. Not a medical device or a diagnosis.

**Live Demo:**  https://ai-chest-xray-pneumonia-detection.streamlit.app/

## Problem and objectives
Classify chest X-rays as `NORMAL` or `PNEUMONIA`, evaluate honestly on unseen test data, explain predictions with Grad-CAM and provide a Streamlit app.

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), Kermany et al. (2018). Pediatric X-rays. Raw data is not included in this repository.

- The original `test` folder is kept untouched.
- `train` and `val` are pooled and re-split (seed 42, about 86/14).
- Pool images that exactly match a test image (MD5) are removed.
- Near-duplicate candidates (difference hash) are kept on the same side within the pool.
- Filename keys are used as a conservative grouping proxy. **This is not verified patient-level separation.**

## Model and preprocessing
`224x224x3 -> Rescaling to [-1, 1] -> MobileNetV2 (ImageNet) -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(1, sigmoid)`

Images are converted to RGB and resized. Training-only augmentation uses small rotation, zoom and shift, with no horizontal flip.

Training: binary cross-entropy, class weights from training data, EarlyStopping and ModelCheckpoint. Phase A trains the head (Adam 1e-3). Phase B fine-tunes the last 30 base layers (Adam 1e-5) with BatchNormalization frozen.

## Results
**Pending execution.** Fill in from `results/metrics.json` after running the notebook.

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| Pending | Pending | Pending | Pending |

After the run, add the plots from `results/` (confusion matrix, training curves, Grad-CAM samples).

## Explainable AI
Grad-CAM uses gradients of the predicted class logit with respect to the `out_relu` feature maps. It shows what influenced the model, not where disease is.

## How to run
**Train (Google Colab):** upload `notebooks/chest_xray_pneumonia.ipynb`, select a T4 GPU and choose Run all. Unzip the downloaded `project_outputs.zip` into this repository.

**App (Windows):** use the Python version printed by the notebook.
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**Deploy:** commit the model and pinned `requirements.txt`, then create an app on [Streamlit Community Cloud](https://share.streamlit.io) with `app.py` as the main file and the same Python version.

## Troubleshooting
- *Model file not found:* put `pneumonia_mobilenetv2.keras` in `model/`.
- *Model fails to load:* TensorFlow/Keras versions differ from training. Use the pinned `requirements.txt`.
- *No layer `out_relu`:* build the model with `build_model` in `utils.py`.
- *Out of memory in Colab:* restart the runtime and lower the batch size in `make_dataset`.

## Limitations
- Data is from children at one hospital and may not generalize to adults or other hospitals.
- Patient separation cannot be verified from filenames.
- Image size and markers may act as shortcuts.
- Grad-CAM is coarse, confidence is uncalibrated and the app cannot reject non-X-ray images.

## Author
**Muhammad Anees**, AI & Data Science student
[GitHub](https://github.com/aneessheikh1590-glitch) | [LinkedIn](https://www.linkedin.com/in/anees-sheikh-8646b9366/) | aneessheikh1590@gmail.com
