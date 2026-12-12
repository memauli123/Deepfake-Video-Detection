# Complete Project Viva Guide — DeepGuard AI

> **Evidence note.** This guide describes the tracked repository `DeepGuard-Integration`, branch `integration/deepguard-fusion`, commit `9dbdfd0`. The surrounding workspace also has an uncommitted duplicate tree; the nested Git checkout with the GitHub remote is treated as authoritative. That checkout has 58 tracked files, including 37 Python and 15 Markdown files. Dataset videos/manifests/crops, model checkpoints, evaluation JSON, histories, and predictions are absent. Project-reported numbers are labeled as such rather than represented as freshly verified.

## 1. Introduction

DeepGuard AI is a research prototype that predicts whether a face-containing video is REAL or FAKE. It samples up to ten frames, finds and aligns faces with RetinaFace, extracts spatial and frequency features from the same face crops, and models their order with a bidirectional LSTM. The integrated result is one video-level score and threshold-based class. A Streamlit dashboard accepts an MP4/MOV/AVI upload and displays the prediction and aligned crops.

**Spatial evidence** is appearance within one crop. **Frequency evidence** is a spectrum transform of that crop. **Temporal evidence** is how per-frame features change in sequence. The spatial branch produces 512 values/frame, the frequency branch 128 values/frame, and the combined 640 values/frame enter the temporal model.

Deepfakes are audiovisual media synthesized or manipulated with generative methods. Detection can help flag suspicious media, but it cannot prove authenticity. Models may fail on unseen generators, identities, compression, lighting, camera angles, or poor face detections. The current app score is not calibrated as a real-world probability.

### 30-second introduction

“DeepGuard AI is a research prototype for real/fake face-video classification. It samples frames, detects and aligns faces with RetinaFace, and analyzes the same crops with a spatial ResNet-18 and an FFT-based CNN. Those 512- and 128-dimensional features are combined per frame and processed over time by a bidirectional LSTM. A Streamlit dashboard displays the video-level score. Results are pilot-scale; generalization, explainability, and continual learning remain future work.”

### 1-minute introduction

“Deepfakes can mislead viewers, and a detector trained on one benchmark may not work on other manipulations or compression. Our prototype samples up to ten video frames, aligns a 224 by 224 face crop using RetinaFace five-point landmarks, and reuses that exact crop across two feature branches. ImageNet-normalized RGB enters ResNet-18 for 512 spatial features; unnormalized RGB in [0,1] enters a centered log-magnitude FFT and CNN for 128 frequency features. The concatenated 640 features are passed in frame order to a mask-aware two-layer bidirectional LSTM. A small classifier produces a video-level REAL/FAKE score that the dashboard displays. The repository reports pilot metrics, but the artifacts needed to independently recompute them are not stored in Git.”

### 3-minute technical explanation

“The video manifest stores path, label, manipulation, source group, and split. The full-manifest builder infers source groups from filename patterns, and the pilot generator keeps each inferred group in one split while sampling a balanced subset. Because the mapping is inferred, it must still be checked against the source metadata before we claim leakage has been ruled out.

“Preprocessing samples up to ten uniformly spaced source frames. RetinaFace detects a face and five landmarks at a default confidence threshold of 0.90. We order the eyes and mouth corners by screen x-coordinate, estimate a partial affine transform, align to a fixed template, convert BGR to RGB, and save a JPEG-95 crop with its original frame index. Failed frames are recorded; there is no fallback to an uncropped frame.

“The shared loader gives both branches views of the same decoded pixels: raw RGB floats in [0,1] for FFT and ImageNet-normalized RGB for ResNet. ResNet-18 gives 512 features; FFT plus CNN gives 128. Concatenation forms 640 values per valid frame. A two-layer bidirectional LSTM with hidden size 256 in each direction processes the ordered sequence. Lengths and a True-for-padding mask prevent padding from affecting recurrence. A 512→128→2 MLP classifies the video.

“The spatial trainer averages valid frame logits per video. The fusion trainer jointly trains frequency, temporal, and classifier modules, freezing the spatial backbone by default. Checkpoint selection uses validation loss, then the selected checkpoint is evaluated on the held-out test split. The README reports 63.33% fusion accuracy at threshold 0.50, but metrics files and predictions are absent from this checkout, so we describe them as reported pilot results. Validation threshold selection, matched ablations, and unseen-manipulation tests remain to be completed.”

### 5-minute presentation script

“Good morning. Our project is DeepGuard AI, a deepfake video detection research prototype. A deepfake is audiovisual content synthesized or manipulated with generative methods. Our challenge is that a detector may learn dataset-specific cues and fail when the generator, compression, lighting, person, or camera changes.

“We investigate spatial, frequency, and temporal evidence together. The project materials describe FaceForensics++ C23 and a 2,000-video balanced pilot, with 1,000 real and 1,000 fake videos. The split is meant to be source-group-aware. The source IDs are inferred from filenames, so we still need to verify those relationships against metadata before making a strong leakage claim.

“OpenCV decodes each video and the code samples up to ten evenly spaced frame indices. RetinaFace detects the face and five landmarks; a partial affine transform aligns the eyes, nose, and mouth corners to a 224 by 224 template. The resulting RGB JPEG crop is saved once with frame metadata. This is important because both spatial and frequency features must correspond to the same face and frame.

“The spatial path normalizes RGB with ImageNet mean and standard deviation and uses pretrained ResNet-18 to produce 512 features. The frequency path retains raw RGB values in [0,1], computes a centered 2-D FFT magnitude, applies log compression, and uses a CNN to produce 128 values. We concatenate those to 640 values per valid frame. The ordered sequence enters a two-layer bidirectional LSTM. Packed lengths and masks handle missing detections and variable sequence sizes. A 512-to-128-to-2 classifier gives video logits.

“We have a spatial baseline trainer and a full-fusion trainer. The full fusion checkpoint is selected by validation loss, and the test set is intended to remain untouched for final evaluation. The README reports spatial accuracy of 63.67% and fusion accuracy of 63.33% at threshold 0.50. Fusion recall and F1 are higher, but precision and accuracy are slightly lower, and ROC-AUC is almost unchanged. We therefore do not claim a definitive overall improvement. The repository does not include the metrics JSON, history, predictions, or checkpoint needed to independently audit these values.

“The Streamlit dashboard processes an uploaded video through the same face alignment and model path, displays the fake score and threshold label, and shows aligned crops. It is a prototype. Explainability and continual-learning pages are placeholders. A held-out manipulation evaluation, validation-only threshold selection, and matched branch ablations are not yet available. Our next work is to preserve the run artifacts, validate source groups, select and freeze a threshold using validation data, and run the ablations before making stronger claims.”

## 2. Problem, objectives, and scope

**Problem:** determine whether a face video is original or manipulated while reducing reliance on only one kind of clue. Related source videos must not be split across train and test because that could let the model see related content during training.

**Objectives:** create a shared crop cache; extract spatial and frequency features; model ordered frame features; fuse them for video classification; evaluate honestly; provide an upload demo. Project roadmaps also propose explainability, unseen-manipulation generalization, and continual adaptation. Those are not implemented in the checked-out code.

| Objective/status | Evidence |
|---|---|
| Spatial transfer learning | ResNet-18 model and spatial trainer exist |
| Frequency features | FFT and CNN modules exist; no standalone frequency trainer |
| Temporal modeling | BiLSTM exists and is part of fusion; no temporal-only trainer |
| Fusion/classification | Concatenate 512+128, recurrent layer, video MLP |
| Source-aware split | Code groups inferred source IDs; identity mapping still requires review |
| Explainability | Placeholder text only; no attribution implementation |
| Continual learning | Placeholder text only; no adaptation implementation |
| Unseen manipulation | No held-out-manipulation experiment in tracked files |

An earlier objective mentions cross-attention; the implementation uses concatenation plus BiLSTM. Describe the code that exists, not the earlier proposal.

## 3. Architecture overview

The sequence is: metadata CSV → full source-group manifest → balanced pilot → uniform frame samples → RetinaFace five-point alignment → shared RGB face crops → two image views → ResNet 512-D and FFT-CNN 128-D → concatenate to 640-D/frame → packed BiLSTM → 2 video logits → softmax fake score → threshold decision.

See [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) for detailed Mermaid diagrams, tensor shapes, branch access, and training/inference dependencies. Dataset/cache and all model weights are external artifacts, not Git assets.

## 4. Repository structure and important files

The authoritative checkout is <code>DeepGuard-Integration</code>, on <code>integration/deepguard-fusion</code> at commit <code>9dbdfd0</code>. The repository contains 58 tracked files; it does not contain the dataset, manifest, crops, checkpoints, saved training histories, or prediction/evaluation JSON.

~~~text
DeepGuard-Integration/
├── .env.example, .gitignore, .streamlit/config.toml
├── CONTRIBUTING.md, README.md, app.py, pyproject.toml, requirements.txt
├── configs/{README.md,config.json}   data/README.md   notebooks/README.md
├── docs/{phase1_data_pipeline,roadmap,shared_pilot_dataset,spatial_training}.md
├── scripts/{README.md,build_manifest.py,create_pilot_manifest.py,package_csvs.py}
├── src/deepfake_detection/{config.py,inference.py,train_spatial.py,train_fusion.py}
├── src/deepfake_detection/data/{dataset,face_dataset,frequency_dataset,landmarks,manifest,prepare_faces,shared_dataset,video_loader}.py
├── src/deepfake_detection/models/{spatial_cnn,frequency,frequency_cnn,temporal,fusion}.py
├── src/deepfake_detection/{README.md,data/README.md,models/README.md,evaluation/README.md,explainability/README.md}
└── tests/{conftest.py,test_branch_shared_integration.py,test_config.py,test_config_dataset.py,
    test_create_pilot_manifest.py,test_dataset.py,test_face_landmarks.py,test_frequency.py,
    test_frequency_cnn.py,test_inference.py,test_shared_dataset.py,test_spatial_cnn.py,test_video_loader.py}
~~~

### File guide

| File(s) | Function in project / important members |
|---|---|
| <code>README.md</code> | Most current install/status/results guide; metrics are reported but their raw JSON is absent. |
| <code>app.py</code> | Streamlit UI, local checkpoint setting, cached model, upload flow and static evaluation page. |
| <code>inference.py</code> | <code>build_fusion_model</code>, strict <code>load_fusion_model</code>, aligned upload crops, views, score and threshold. |
| <code>scripts/build_manifest.py</code> | Reads master metadata CSV, infers <code>source_components</code> with UnionFind, assigns group splits. |
| <code>scripts/create_pilot_manifest.py</code> | Validates input, preserves or rebuilds group splits, samples classes/categories, writes CSV + summary JSON. |
| <code>scripts/package_csvs.py</code> | Packages exactly ten named CSVs, preserves relative paths, excludes videos; it does not download dataset videos. |
| <code>data/prepare_faces.py</code> | <code>sample_indices</code>, <code>make_detector</code>, <code>align_face</code>, crop/index/metadata generation. |
| <code>data/manifest.py</code> | Required columns, label/path/group-split validation, ImageNet constants. |
| <code>data/shared_dataset.py</code> | Authoritative crop loader and variable-length batch collator; IDs, labels, splits and frame order. |
| <code>data/landmarks.py</code> | Orders eye and mouth points by image x-coordinate. |
| <code>data/frequency_dataset.py</code> | Shared crop adapter returning FFT spectra. |
| <code>data/face_dataset.py</code> | Legacy fixed-frame spatial adapter; can repeat the final crop when a video is short. Current trainers use variable-length shared loader. |
| <code>data/video_loader.py</code>, <code>data/dataset.py</code> | Legacy raw-frame route; no face alignment and not used by current fusion trainers. |
| <code>models/spatial_cnn.py</code> | ResNet-18, 512-D embedding, frame binary head, freezing/fine-tuning API. |
| <code>models/frequency.py</code>, <code>frequency_cnn.py</code> | FFT representation and 128-D CNN feature projection. |
| <code>models/temporal.py</code> | Packed, mask-aware bidirectional LSTM. |
| <code>models/fusion.py</code> | Branch invocation, 512+128 concat, temporal model, 2-class video head. |
| <code>train_spatial.py</code>, <code>train_fusion.py</code> | Training, validation-loss checkpoint selection, test metrics, JSON histories. |
| <code>config.py</code>, <code>configs/config.json</code> | Generic JSON loader/config; current training scripts set CLI defaults directly and do not read this config. |
| <code>.env.example</code>, <code>.gitignore</code>, <code>pyproject.toml</code>, <code>requirements.txt</code> | Local checkpoint setting, excluded artifacts, package/dependencies. |
| <code>docs/phase1_data_pipeline.md</code> | Current data contract, implementation paths, and reproducibility gaps. |
| <code>docs/shared_pilot_dataset.md</code> | Cache schema, Kaggle usage, shared branch inputs, and training guidance. |
| <code>docs/spatial_training.md</code> | Spatial commands and training guidance. |
| <code>docs/roadmap.md</code> | Project proposals, not proof of implementation. |
| <code>CONTRIBUTING.md</code> | Branching, shared interface, and artifact rules. |
| <code>tests/conftest.py</code> | Synthetic video and manifest fixtures. |
| <code>tests/test_create_pilot_manifest.py</code> | Synthetic source isolation, seed, class/category balance and outputs. |
| <code>tests/test_shared_dataset.py</code> | Shared crop identity, RGB views, order and metadata consistency. |
| <code>tests/test_branch_shared_integration.py</code> | Synthetic shape/mask/end-to-end branch contracts. |
| <code>tests/test_spatial_cnn.py</code> | ResNet shapes, freeze/unfreeze and invalid inputs. |
| <code>tests/test_frequency.py</code> | FFT shape, finite and nonnegative values. |
| <code>tests/test_inference.py</code> | Strict checkpoint contract, inference preprocessing, ordering, no-face behavior and threshold. |
| <code>tests/test_face_landmarks.py</code> | Image-coordinate landmark ordering. |
| <code>tests/test_config*.py</code>, <code>test_dataset.py</code>, <code>test_video_loader.py</code> | Legacy config/raw-video contracts. |
| <code>tests/test_frequency_cnn.py</code> | Empty file; no test defined. |
| Package/module READMEs | Several describe an initial planned state and are stale; actual source supersedes them. |
| <code>tests/README.md</code> | Says no tests exist, but the tree has 29 test functions; this README is stale. |

The application uses <code>app.py → inference.py → prepare_faces helpers → fusion.py</code>. Training uses <code>SharedFaceCropDataset → train_spatial.py</code> or <code>train_fusion.py</code>. Legacy raw-video loader files are not the final upload/training path.

## 5. Dataset and manifest

Project docs report a full FF-C23 inventory of 7,000 MP4s: 1,000 originals and 1,000 in each fake category (DeepFakeDetection, Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures), plus ten metadata CSVs. They report C23 compression and a 17.92 GB package. These source files are not tracked, so this audit did not independently count them.

The intended pilot is 2,000 videos: 1,000 REAL, 1,000 FAKE. The README reports a 1,400/300/300 train/validation/test split before crop exclusions. Exact class and category counts per split can vary because whole source groups stay together. The pilot generator seeds selection, checks labels, required columns, duplicate paths/IDs and category semantics, and writes a summary JSON.

**Leakage example:** if an original source and its manipulated derivative appear in different splits, a model could exploit familiar identity/scene content. Group splitting keeps rows sharing a source ID together. However, code only proves no crossing for the IDs it was given; build_manifest derives IDs from filenames. The mapping itself needs validation against the actual metadata.

The code handles missing faces by recording failed crops, then excludes videos with no successful face crop. The actual excluded counts are unavailable because the crop index is not in this checkout. A separate manipulation-held-out test is not implemented.

## 6. Frame extraction and sampling

A video is an ordered sequence of still images. FPS is frames per second. A frame index is its integer position; timestamp is estimated by 1000 × frame_index / FPS. `sample_indices` uses integer linspace from the first through final frame, taking at most ten unique sorted indices. If a video has fewer than ten frames, it uses all available indices without duplicating. This reduces compute and covers the clip broadly but can miss short-lived artifacts.

On decoding failure the frame is marked unreadable. On failed face detection it is a gap in valid crop indices. Valid crops remain in ascending source-frame order so the LSTM sees their correct temporal order.

## 7. RetinaFace and alignment

RetinaFace is used for face detection with five landmarks: two eyes, nose, and two mouth corners. The default detector confidence threshold is 0.90; it is different from the fake-class decision threshold. Detections missing any landmark are discarded. The highest-confidence candidate is selected; face area breaks ties.

`order_landmarks_by_image_side` sorts the two eyes and mouth corners by x-coordinate. `align_face` estimates a partial affine transform using OpenCV LMedS and maps points to the 224×224 template: eyes around (75,95),(149,95), nose (112,136), mouth around (79,177),(145,177). Warp border pixels are reflected and BGR is converted to RGB. No-face, low resolution, occlusion, profile pose, blur, or thresholding can cause failure. No face is not treated as REAL.

## 8. Crop preprocessing and tensors

An image of 224×224×3 contains height, width, and RGB channels. PyTorch uses channel-first shape (3,224,224). A batch of B frames is (B,3,224,224); a video batch is (B,T,3,224,224). The crop cache stores RGB JPEG-95 files; at load time pixels become float32 and divide by 255 to get [0,1]. The spatial view uses ImageNet mean (0.485,0.456,0.406) and std (0.229,0.224,0.225), channel-wise: (x-mean)/std. The raw view stays [0,1] for FFT.

The shared loader returns identical IDs, labels, source groups, splits, frame indices and timestamps alongside both views. Crop paths are relative, so the whole folder can be attached to a different Kaggle notebook. Training and inference both perform JPEG-95 decode and 224 resize to reduce preprocessing mismatch.

The shared collator right-pads sequences and marks padding True; lengths record valid counts. Videos with zero valid crops are excluded. A legacy FaceCropVideoDataset can repeat the last valid crop to make a fixed length, but the modern trainers use dynamic lengths and masks instead.

## 9. Spatial CNN

The spatial branch is Torchvision ResNet-18. Standard stages downsample the 224×224 input and increase channels through 64, 128, 256, 512. Global average pooling gives 512 numbers. The stock final ImageNet fully-connected layer is replaced by identity, and a new binary linear head maps 512→2. `extract_features` returns 512-D per frame; `forward` returns frame logits.

ResNet’s residual connection adds a block input to the learned transformed output, helping optimization. Transfer learning starts from ImageNet weights. Backbone stages are frozen by default while the spatial head trains. Optional layer4 fine-tuning updates the last stage. In training mode, frozen BatchNorm stages stay in eval mode.

## 10. Temporal model

`TemporalLSTM` consumes (B,T,640), with hidden size 256, two layers, bidirectional true, and dropout 0.2 between layers. Each direction has its own hidden vector; the last-layer forward/backward states concatenate to 512. Packed sequences exclude padded time positions. The model returns both sequence outputs and one video vector. It does not use raw video, audio, optical flow, or frame pixels directly.

Only the integrated fusion trainer trains this temporal module. There is no independent temporal-only trainer or temporal-only result in the repository.

## 11. Fusion and classification

For valid frames, the model extracts spatial N×512 and frequency N×128 vectors, concatenates to N×640, restores (B,T,640), applies the BiLSTM with lengths/mask, then an MLP 512→128→2 with ReLU and dropout 0.3. This is feature concatenation followed by recurrence, not cross-attention. Softmax class 1 is the fake score. The dashboard label is FAKE when score ≥ threshold, else REAL.

The fusion model uses the spatial encoder’s feature method, not its binary head. The frequency projection is 128-D features, not a standalone binary classifier. Frequency and temporal branches are trained jointly in fusion, while the spatial backbone is frozen by default. Standalone frequency-only and spatial+frequency runs are not supplied by current trainers.

## 12. Training and evaluation

Spatial trainer defaults: 10 epochs, batch 8, 10 requested frames, LR 1e-3, seed 42. Fusion defaults: 8 epochs, batch 2, LR 1e-4, seed 42. Both set Python/NumPy/PyTorch seeds and CUDA seed if available, use weighted cross-entropy and AdamW, validate each epoch, select best validation loss, use patience 3, restore best weights, then evaluate test. Commands can override defaults. The generic `configs/config.json` says epochs10/batch8/LR1e-4 but current trainers do not load it; actual CLI/checkpoint metadata takes precedence.

One epoch is one training-set pass. A batch is a group of videos. Forward propagation creates logits; cross-entropy scores correct labels; backpropagation computes gradients; AdamW updates trainable weights. Validation selects checkpoints and must not be used to update weights. Test should remain untouched for final reporting.

Formulas with FAKE positive: accuracy=(TP+TN)/N; precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2PR/(P+R); FPR=FP/(FP+TN). ROC-AUC is the area under the TPR-versus-FPR curve over thresholds. AUC describes ranking, not threshold choice.

## 13. Current reported results

The README reports spatial-only: accuracy 63.67%, precision 65.19%, recall 58.67%, F1 61.75%, ROC-AUC 0.6815. It reports full SFT fusion: accuracy 63.33%, precision 60.31%, recall 78.00%, F1 68.02%, ROC-AUC 0.68436, at threshold 0.50. The fusion confusion matrix, actual rows / predicted columns REAL,FAKE, is [[73,77],[33,117]] for 300 balanced videos. This corresponds to TN=73, FP=77, FN=33, TP=117.

Interpretation: fusion recall increases by about 19.33 percentage points and F1 by 6.27, while accuracy decreases by 0.34 points and precision by 4.88; AUC changes only 0.00286. This trade-off does not prove fusion is better overall. Metrics JSON, checkpoints, predictions, and histories are absent from Git, so these are README-reported numbers, not independently recalculated here. Training history cannot be used to assess overfit because history JSON is not present. Validation-only threshold selection remains pending; never tune on the test set.

## 14. Dashboard and inference

Run with `streamlit run app.py`. The app reads `DEEPFAKE_CHECKPOINT` from `.env` or environment, caches model by checkpoint path/device/mtime, accepts MP4/MOV/AVI up to 500 MB, and chooses CUDA if available else CPU. It saves upload temporarily, samples ten frames, applies shared RetinaFace/alignment code, creates JPEG-95 then raw and normalized views, runs eval/inference mode, checks logits are (1,2), returns fake softmax score, applies slider threshold and removes the temporary file. No face or unreadable media yields an error.

The Evaluation page shows hard-coded README metrics; it does not evaluate new labeled videos. Explainability and Continual Learning pages are placeholders. The displayed fake score is not calibrated probability. The checkpoint is loaded strictly with `pretrained_spatial=False` so trained weights are not replaced by new ImageNet initialization. Only trusted checkpoint files should be loaded.

## 15. Limitations and future scope

- One compressed benchmark and small pilot; no cross-dataset test.
- Source IDs inferred from names, not fully validated against all original-source relations.
- No verified artifacts in Git for checkpoint/results/history/predictions.
- Reported false positives: 77 of 150 real videos at .50 threshold.
- No validation threshold sweep, matched ablations, or manipulation-held-out experiment verified here.
- Face-detection failures, pose, blur, low resolution, compression, lighting, demographic coverage, and runtime need analysis.
- No calibration, audio analysis, image upload path, explanation method, or continual adaptation implementation.

Realistic next steps: verify source IDs; archive configs, checkpoints, predictions, histories and manifests; tune threshold using validation only; freeze threshold; run matched spatial/frequency/spatial+frequency/full-fusion ablations with identical split; evaluate test once; analyze errors; then test held-out manipulations and explainability as distinct future stages.

## 16. Essential ML and math review

AI is the broad goal of machine behavior; ML learns patterns from examples; deep learning uses multi-layer neural networks. A parameter is learned weight/bias; hyperparameter is a setting like learning rate. Overfitting means training improves while validation worsens; underfitting means the model cannot fit training patterns. Regularization includes weight decay and dropout. Cross-validation uses repeated folds; this project uses one fixed split.

An artificial neuron computes z=w·x+b then activation a=f(z). Forward propagation computes predictions. A loss compares logits to labels. Backpropagation uses the chain rule to compute gradients. Gradient descent/AdamW updates weights; learning rate sets update scale. Batch = examples grouped together; iteration = one update; epoch = one pass.

Cross-entropy for correct class c is -log(softmax(logits)[c]); PyTorch CrossEntropyLoss receives logits, so do not softmax first. Sigmoid σ(x)=1/(1+e^-x) maps one logit to [0,1], but this model uses two logits and softmax. Softmax pᵢ=eᶻⁱ/Σⱼeᶻʲ. ReLU=max(0,x). MSE is squared-error loss and is not used by these classifiers.

A vector is one-dimensional; matrix is two-dimensional; tensor generalizes to N dimensions. For example, (B,T,C,H,W) means videos, sampled frames, channels, height, width. RGB has three channels. A CNN uses shared local kernels to create feature maps; pooling reduces spatial dimensions. ResNet residual connections add skip paths. LSTM uses gates to regulate sequence memory. GRU, VGG, MobileNet, Transformer and attention are not used here. RetinaFace detects face locations/landmarks; it does not identify a person. Face recognition and segmentation are not implemented.

ImageNet channel normalization is (pixel/255 - mean)/std. The FFT module computes 2-D FFT on H,W, shifts zero frequency, and uses log(1+absolute magnitude). It is a transform, not a learned neural layer. A convolution output dimension is floor((input+2p-d(k-1)-1)/s+1), where p=padding, d=dilation, k=kernel and s=stride.

## 17. Technical decisions to defend

1. **Python/PyTorch:** ecosystem has the libraries used by this implementation and automatic differentiation.
2. **ResNet-18 instead of ResNet-50:** smaller pilot compute and a 512-D feature interface; no comparative run proves it is best.
3. **RetinaFace/five landmarks:** simultaneous face detection and alignment points; no detector benchmark comparison was run.
4. **224×224 RGB:** matches shared contract and pretrained backbone input convention.
5. **Pretrained weights:** gives a starting visual representation; freezing reduces overfit/compute, layer4 can be compared later.
6. **Confidence threshold .90:** detector filtering parameter, distinct from fake threshold .50.
7. **Ten sampled frames:** balances coverage and cost; not every frame is read.
8. **Face crops:** focus model on the face; failed detections are reported rather than replaced by full frames.
9. **Fusion:** combines complementary signals as an experiment, not a proven gain.
10. **Video-level metrics:** match the one-prediction-per-video app output.
11. **Accuracy is not enough:** report precision/recall/F1/AUC/confusion matrix to expose errors.
12. **Checkpoint:** preserves selected trained parameters and metadata; app strictly loads trusted weights.
13. **Unseen manipulations:** cannot be claimed without manipulation-held-out evaluation.
14. **Images/audio:** image upload and audio deepfake detection are not implemented by this video-only RGB app.

## 18. Presentation preparation

Use this order: introduction; problem; motivation; objectives; existing approaches; proposed versus implemented system; dataset and source-group caveat; preprocessing; branch architecture; training protocol; metrics and trade-offs; limitations; next steps; conclusion. The diagrams and exact shapes are in `PROJECT_ARCHITECTURE.md`; quick recall values are in `VIVA_QUICK_REVISION.md`.

**Individual contribution must be filled in by you.** The current repository alone does not prove who wrote which files. Say: “I contributed [specific code/experiment], implemented [function/file], and verified it with [test/run]. The evidence is [commit/Kaggle artifact]. My teammate contributed [verified task].” Do not invent responsibilities.

Possible reflection answers:
- “The hardest part was keeping crop identity/frame order and source splits consistent across branches.”
- “I learned that reproducible preprocessing and data splitting matter as much as model layers.”
- “Our contribution is an integrated shared-crop prototype, not a claim of new state of the art.”
- “We know the pipeline executes through the dashboard and the README reports pilot metrics; stronger evidence requires archived run files and independent reproduction.”
- “The model can help flag videos for review, but current performance is insufficient for consequential decisions.”

## 19. Viva bank

Each question includes a speaking answer, extra technical detail, and a follow-up with answer. There are 200 questions in 20 groups.

### Group 1 — Basic project questions (1–10)

1. **What does your project do?** **Speak:** It classifies a face video as real or fake. **Detail:** It combines spatial, FFT-frequency and temporal evidence. **Follow-up:** Is it production-ready? **Answer:** No; it is a research prototype with modest pilot results.
2. **What is a deepfake?** **Speak:** It is audio or video content synthesized or altered with generative techniques. **Detail:** This project targets face-video manipulation. **Follow-up:** Does it detect fake audio? **Answer:** No, the input is RGB video frames only.
3. **Why is deepfake detection needed?** **Speak:** Manipulated media can mislead viewers and damage trust. **Detail:** Detection can help triage media, but cannot prove authenticity. **Follow-up:** Should a score decide truth? **Answer:** No, it should be one signal for review.
4. **What is the project objective?** **Speak:** Combine spatial, frequency and temporal features for video-level classification. **Detail:** The code implements a ResNet, FFT-CNN and BiLSTM fusion pipeline. **Follow-up:** Is explainability included? **Answer:** It is planned, not implemented.
5. **What does the user upload?** **Speak:** An MP4, MOV or AVI video. **Detail:** The UI has a 500 MB limit and samples up to ten frames. **Follow-up:** Can it accept a still image? **Answer:** No image upload path is implemented.
6. **What does the system return?** **Speak:** A fake-class score and a REAL/FAKE label. **Detail:** The label compares softmax class 1 with a configurable threshold. **Follow-up:** Is that score calibrated? **Answer:** No calibration method is implemented.
7. **What makes the approach multi-branch?** **Speak:** It uses different representations of the same face crops. **Detail:** ResNet gives 512 features and FFT-CNN 128 per frame, followed by temporal modeling. **Follow-up:** Are crops different per branch? **Answer:** They should be the same crop.
8. **What is the current project phase?** **Speak:** The code covers feature extraction through fusion and classification. **Detail:** Generalization, explainability and continual learning remain future work. **Follow-up:** Is all research complete? **Answer:** No, several validation experiments remain.
9. **What is the main limitation?** **Speak:** The reported performance is moderate and the evaluation artifacts are not in Git. **Detail:** The README reports 63.33% fusion accuracy at threshold 0.50. **Follow-up:** Can you reproduce it now? **Answer:** Not from this checkout alone.
10. **What is the central technical idea?** **Speak:** Combine appearance, spectrum, and frame sequence evidence. **Detail:** Per-frame features concatenate to 640 dimensions before the BiLSTM. **Follow-up:** Is the idea proven superior? **Answer:** No, the pilot comparison shows trade-offs.

### Group 2 — Architecture questions (11–20)

11. **Describe the pipeline in one sentence.** **Speak:** Video frames are sampled, faces aligned, features extracted, fused over time, and classified. **Detail:** Shared crops keep branch inputs corresponding. **Follow-up:** Where is the output produced? **Answer:** The final two-logit MLP.
12. **Why have a shared crop cache?** **Speak:** It ensures both image branches see the same face and frame. **Detail:** It also avoids repeating the slow detector for each branch. **Follow-up:** What identifies a crop? **Answer:** Video ID plus source frame index.
13. **What are the main tensor dimensions?** **Speak:** 512 spatial plus 128 frequency equals 640 per frame. **Detail:** The temporal batch is (B,T,640). **Follow-up:** What are B and T? **Answer:** Videos in the batch and valid time steps.
14. **Where does fusion occur?** **Speak:** After branch feature extraction, by concatenating along the feature dimension. **Detail:** The BiLSTM then models the concatenated sequence. **Follow-up:** Is it cross-attention? **Answer:** No.
15. **What are the classifier outputs?** **Speak:** Two logits for REAL and FAKE. **Detail:** Softmax class index 1 becomes the fake score. **Follow-up:** What is a logit? **Answer:** An unnormalized class score.
16. **What prevents padding from affecting the temporal model?** **Speak:** Valid lengths and a padding mask are passed to packed sequences. **Detail:** True marks right-padded positions. **Follow-up:** Can valid frames be scattered? **Answer:** No, valid frames must be left-aligned.
17. **Which path is used by Streamlit?** **Speak:** app.py calls inference.py, which reuses face preprocessing and the fusion model. **Detail:** It does not read the training crop cache. **Follow-up:** Does inference need the manifest? **Answer:** No.
18. **What is a checkpoint?** **Speak:** A saved set of trained weights and metadata. **Detail:** The app reconstructs architecture and loads the state dict strictly. **Follow-up:** Are weights in Git? **Answer:** No, checkpoints are intentionally external.
19. **Does the model process audio?** **Speak:** No, it processes RGB face crops only. **Detail:** There is no audio feature extractor or audio input in code. **Follow-up:** Could audio be added? **Answer:** Yes, as a separate future branch and evaluation.
20. **What parts are placeholders?** **Speak:** Explainability and continual-learning pages. **Detail:** They show informational messages but do not run algorithms. **Follow-up:** Is evaluation page dynamic? **Answer:** No, its reported values are hard-coded.

### Group 3 — Dataset questions (21–30)

21. **Which dataset is used?** **Speak:** FaceForensics++ C23 from Kaggle, according to the project documentation. **Detail:** The README describes a 2,000-video pilot. **Follow-up:** Are videos in Git? **Answer:** No.
22. **What are the label values?** **Speak:** Zero is real and one is fake. **Detail:** This is validated in manifest/model training code. **Follow-up:** Which is the positive class in metrics? **Answer:** Fake, label one.
23. **What fake categories are named?** **Speak:** DeepFakeDetection, Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures. **Detail:** Original is the real folder. **Follow-up:** Is each category held out? **Answer:** Not in a verified generalization test.
24. **What pilot size is reported?** **Speak:** 2,000 total, targeted as 1,000 real and 1,000 fake. **Detail:** This is in README, not an included pilot manifest. **Follow-up:** Is that exact after crop failures? **Answer:** No, counts may shrink.
25. **What split proportions are intended?** **Speak:** Approximately 70% train, 15% validation, 15% test. **Detail:** README states 1,400/300/300 before failed-crop exclusions. **Follow-up:** Are exact counts guaranteed? **Answer:** Group constraints can alter them.
26. **Why split by source group?** **Speak:** It reduces the chance that related originals and fakes cross splits. **Detail:** The source group is inferred from names. **Follow-up:** Is leakage ruled out? **Answer:** Only if those source IDs are correct.
27. **What is data leakage?** **Speak:** Information from evaluation data improperly influences training or model choices. **Detail:** Related source videos across splits can inflate performance. **Follow-up:** Does source grouping solve all leakage? **Answer:** It helps but does not prove identity mapping correctness.
28. **What does the manifest contain?** **Speak:** Paths, labels, manipulation, source IDs and splits. **Detail:** Video IDs and metadata may also be present. **Follow-up:** Why store split there? **Answer:** All branches reuse one assignment.
29. **What happens to videos with no face crops?** **Speak:** The shared dataset excludes them and counts exclusions. **Detail:** Failed frames remain status rows. **Follow-up:** Are they classified as real? **Answer:** No.
30. **Can you verify the Kaggle counts here?** **Speak:** The repository documentation reports them, but the media and manifest are absent. **Detail:** So this audit did not recount files. **Follow-up:** What should you preserve? **Answer:** Manifest, crop index, metadata JSON and count summary.

### Group 4 — Python and implementation questions (31–40)

31. **Why use Python?** **Speak:** It has mature libraries for deep learning and computer vision. **Detail:** This repository uses PyTorch, OpenCV, NumPy, PIL, and Streamlit. **Follow-up:** Is Python the model? **Answer:** No, it is the implementation language.
32. **What is PyTorch used for?** **Speak:** Tensors, neural layers, autograd, optimizers, and checkpoint loading. **Detail:** The model code subclasses nn.Module. **Follow-up:** What is autograd? **Answer:** Automatic gradient calculation.
33. **What is OpenCV used for?** **Speak:** Video decoding, frame seeking, color conversion, transforms, and JPEG writing. **Detail:** OpenCV loads BGR by default. **Follow-up:** What conversion is needed? **Answer:** BGR to RGB.
34. **What does a Dataset class do?** **Speak:** It defines the number of examples and how to load one sample. **Detail:** SharedFaceCropDataset returns one video sequence. **Follow-up:** What batches samples? **Answer:** DataLoader and the custom collator.
35. **Why have a collate function?** **Speak:** Videos have different numbers of valid crops. **Detail:** It pads frames and returns lengths/masks. **Follow-up:** What is padded with -1? **Answer:** Missing frame indices and timestamps.
36. **What does eval mode change?** **Speak:** It makes layers such as dropout and batch normalization behave for inference. **Detail:** The inference loader calls model.eval(). **Follow-up:** Does it disable gradients? **Answer:** inference_mode does that too.
37. **What is strict state-dict loading?** **Speak:** Every expected parameter key and shape must match the checkpoint. **Detail:** It helps reject incompatible architecture weights. **Follow-up:** Does strict load prove accuracy? **Answer:** No.
38. **Why use JSON metadata?** **Speak:** To record run settings, counts, and validation/test summaries in a readable format. **Detail:** Trainers write metrics/history JSON to output directories. **Follow-up:** Are those files in this checkout? **Answer:** No.
39. **What are command-line arguments for?** **Speak:** They let users set manifest, output directory, epochs, batch, learning rate, and options. **Detail:** CLI values override defaults. **Follow-up:** Does config.json override them? **Answer:** No, current trainers do not load it.
40. **What is a synthetic test fixture?** **Speak:** Artificial small data used to check code contracts. **Detail:** Tests generate toy images/manifests rather than loading FF-C23. **Follow-up:** Does that test generalization? **Answer:** No.

### Group 5 — Machine-learning fundamentals (41–50)

41. **What is supervised learning?** **Speak:** Learning from examples that have labels. **Detail:** Video labels are REAL or FAKE. **Follow-up:** What is the target? **Answer:** The true class label.
42. **What is a parameter?** **Speak:** A value learned by optimization, such as a weight or bias. **Detail:** Model state contains parameters. **Follow-up:** Name a hyperparameter. **Answer:** Learning rate.
43. **What is a loss function?** **Speak:** A number that measures prediction error against labels. **Detail:** The trainers use weighted cross-entropy. **Follow-up:** Lower training loss guarantees better test performance? **Answer:** No.
44. **What is gradient descent?** **Speak:** Updating parameters in the direction that reduces loss. **Detail:** Gradients estimate how loss changes with each parameter. **Follow-up:** What controls step size? **Answer:** Learning rate.
45. **What is an epoch?** **Speak:** One pass through the training examples. **Detail:** Training runs several epochs and validates after each. **Follow-up:** Is an epoch one update? **Answer:** No, a batch iteration is one update.
46. **What is overfitting?** **Speak:** The model fits training data but performs worse on new data. **Detail:** Compare training and validation curves. **Follow-up:** Are curves included in Git? **Answer:** No.
47. **What is underfitting?** **Speak:** The model cannot learn the training patterns well enough. **Detail:** Both training and validation losses may remain high. **Follow-up:** Can epoch 8 alone diagnose it? **Answer:** No.
48. **What is regularization?** **Speak:** Methods that discourage overly complex fitting. **Detail:** AdamW weight decay and dropout are examples. **Follow-up:** Where is dropout used? **Answer:** In the final fusion classifier and LSTM between layers.
49. **What is a validation set?** **Speak:** Data used to compare models or epochs during development. **Detail:** The best checkpoint is selected by validation loss. **Follow-up:** Should threshold tuning use test? **Answer:** No, use validation only.
50. **What is generalization?** **Speak:** Performance on examples that differ from training data. **Detail:** A source-group test is not automatically an unseen-manipulation test. **Follow-up:** Has unseen-method generalization been proven? **Answer:** No.

### Group 6 — Neural-network fundamentals (51–60)

51. **What is a neural network?** **Speak:** A stack of parameterized operations that learns patterns from data. **Detail:** Layers transform tensors. **Follow-up:** What changes during training? **Answer:** Trainable parameters.
52. **What is an activation?** **Speak:** A function that adds nonlinear behavior. **Detail:** ReLU is used in the fusion head. **Follow-up:** Why nonlinear? **Answer:** To represent more complex mappings.
53. **What is a logit?** **Speak:** An unnormalized class score produced by a model. **Detail:** Two logits represent REAL and FAKE. **Follow-up:** When do they become probabilities? **Answer:** After softmax.
54. **What is softmax?** **Speak:** A function that converts logits into probabilities summing to one. **Detail:** Inference reads the FAKE class score. **Follow-up:** Does it calibrate confidence? **Answer:** No.
55. **What is backpropagation?** **Speak:** A method to compute how each parameter affected the loss. **Detail:** Gradients flow from output toward earlier layers. **Follow-up:** What applies the gradients? **Answer:** The optimizer.
56. **What is a batch?** **Speak:** A group of examples processed together. **Detail:** The trainer batches videos; their frame sequences are padded. **Follow-up:** Why not one video at a time? **Answer:** Batches improve efficiency.
57. **What is dropout?** **Speak:** A training-time method that randomly masks activations. **Detail:** It can reduce co-adaptation. **Follow-up:** Is it active in evaluation mode? **Answer:** No.
58. **What is weight decay?** **Speak:** A penalty that discourages large weights. **Detail:** The trainers use AdamW. **Follow-up:** Is it the same as dropout? **Answer:** No, they act differently.
59. **What is a pretrained model?** **Speak:** A model initialized from earlier training on another dataset. **Detail:** Spatial ResNet-18 defaults to ImageNet weights. **Follow-up:** Is inference initialized with ImageNet? **Answer:** No, it loads the trained checkpoint with pretrained=False.
60. **Why save a checkpoint?** **Speak:** To preserve learned parameters and run metadata. **Detail:** A state dictionary can restore a trained model. **Follow-up:** Are checkpoints tracked here? **Answer:** No.

### Group 7 — CNN and ResNet (61–70)

61. **What is a convolution?** **Speak:** A learned filter slides across an image to detect local patterns. **Detail:** Early filters often respond to simple visual structures. **Follow-up:** What is its kernel? **Answer:** The filter's small spatial window.
62. **What is a feature map?** **Speak:** The output grid produced by a convolutional filter. **Detail:** Many channels represent different learned responses. **Follow-up:** Does the spatial branch return a map? **Answer:** It pools ResNet output and returns a 512-value vector.
63. **What is pooling?** **Speak:** A way to reduce spatial dimensions. **Detail:** The frequency CNN uses max pooling then adaptive average pooling. **Follow-up:** Why adaptive? **Answer:** It produces a fixed-size output.
64. **What is ResNet?** **Speak:** A convolutional network with residual skip connections. **Detail:** ResNet-18 has 18 weighted layers by convention. **Follow-up:** Why skip connections? **Answer:** They help information and gradients pass through depth.
65. **What does the spatial ResNet output?** **Speak:** A 512-dimensional representation for each face frame. **Detail:** The original final classifier is replaced by Identity for feature extraction. **Follow-up:** Where are baseline logits made? **Answer:** A linear 512-to-2 head.
66. **Why freeze a backbone?** **Speak:** To keep pretrained features fixed while training a smaller head. **Detail:** It reduces trainable parameters and can stabilize small-data training. **Follow-up:** Can it be fine-tuned? **Answer:** Yes, later layers such as layer4 can be enabled.
67. **What is a residual block?** **Speak:** A block that adds its input to a transformed version. **Detail:** This is the core skip-connection idea. **Follow-up:** Does it guarantee good performance? **Answer:** No.
68. **What does ImageNet normalization do?** **Speak:** It scales RGB channels using ImageNet means and standard deviations. **Detail:** Spatial crops use means .485/.456/.406 and stds .229/.224/.225. **Follow-up:** Does frequency use these values? **Answer:** It uses unnormalized RGB in [0,1].
69. **What is transfer learning?** **Speak:** Reusing representations learned on one task for a related task. **Detail:** ImageNet initialization is used for spatial encoding. **Follow-up:** Is the final deepfake head pretrained? **Answer:** No, it is task-specific.
70. **What can a CNN learn from faces?** **Speak:** Local texture, edges, shapes, and higher-level visual patterns. **Detail:** The project does not prove which signals drive its decisions. **Follow-up:** What could inspect that? **Answer:** Explainability methods, a future stage.

### Group 8 — Computer vision basics (71–80)

71. **What is RGB?** **Speak:** Three image channels for red, green, and blue. **Detail:** Face crops are stored as RGB JPEGs. **Follow-up:** What channel order does OpenCV often use? **Answer:** BGR.
72. **What is image resizing?** **Speak:** Changing an image's pixel dimensions. **Detail:** Crops are warped to 224 by 224. **Follow-up:** Why fixed size? **Answer:** CNN batches require a consistent shape.
73. **What is alignment?** **Speak:** Transforming a face so key landmarks occupy consistent positions. **Detail:** Five detected points guide an affine warp. **Follow-up:** Is alignment the same as detection? **Answer:** No.
74. **What is an affine transform?** **Speak:** A geometric mapping that can rotate, scale, shear, and translate. **Detail:** It maps detected landmarks toward a template. **Follow-up:** Does it preserve all geometry? **Answer:** No, perspective and nonrigid changes are not modeled.
75. **What is a bounding box?** **Speak:** Coordinates around a detected object. **Detail:** RetinaFace detections include face regions and landmarks. **Follow-up:** Which face is chosen? **Answer:** Highest confidence, with area as a tie-break.
76. **What is interpolation?** **Speak:** Estimating pixel values when an image is resampled. **Detail:** The alignment warp resizes and transforms pixels. **Follow-up:** Can resampling alter frequency content? **Answer:** Yes.
77. **What is a video frame?** **Speak:** One still image from a video at a particular time. **Detail:** Frames are sampled uniformly by index. **Follow-up:** Are all source frames used? **Answer:** No, a limited set is sampled.
78. **What is a timestamp?** **Speak:** A time position associated with a frame. **Detail:** Crop metadata stores frame timestamps when available. **Follow-up:** What if unavailable? **Answer:** The frame index still preserves order.
79. **Why use JPEG?** **Speak:** It is a compact image format supported by common tools. **Detail:** The crop pipeline writes quality-95 JPEGs. **Follow-up:** Is JPEG lossless? **Answer:** No.
80. **What does unreadable video mean?** **Speak:** The decoder could not produce usable frames. **Detail:** The crop index records unreadable status separately. **Follow-up:** Is it safely treated as a face? **Answer:** No, it is excluded from valid crop processing.

### Group 9 — RetinaFace and face preprocessing (81–90)

81. **What is RetinaFace?** **Speak:** A face detector that can also predict facial landmarks. **Detail:** The crop pipeline uses a confidence threshold of .90. **Follow-up:** Is it the classifier? **Answer:** No.
82. **Why detect faces?** **Speak:** To focus analysis on facial evidence rather than the whole scene. **Detail:** A single shared crop feeds the branches. **Follow-up:** Does this remove all background? **Answer:** The aligned face crop focuses on the face but may retain surrounding pixels.
83. **Which landmarks are used?** **Speak:** Two eyes, nose, and two mouth corners. **Detail:** They are ordered left-to-right by image x-coordinate. **Follow-up:** What maps them? **Answer:** An affine transform toward a five-point template.
84. **How are multiple detections handled?** **Speak:** Select the highest-confidence face, using area to break a tie. **Detail:** This is deterministic for a given set of detections. **Follow-up:** Does it track identity across frames? **Answer:** No.
85. **What is the shared-crop rule?** **Speak:** Detect and align once, then reuse those exact crops for spatial and frequency inputs. **Detail:** This keeps frame correspondence consistent. **Follow-up:** Why not detect separately? **Answer:** Different boxes would make branch features refer to different pixels.
86. **What does no_face mean?** **Speak:** No crop was produced for a sampled frame. **Detail:** Such frames are omitted; a video with no valid crops is excluded and counted. **Follow-up:** Are fabricated crops added? **Answer:** No.
87. **How are frames sampled?** **Speak:** The pipeline selects up to ten evenly spaced frame indices. **Detail:** It uses linspace, unique sorted indices. **Follow-up:** How many for a short video? **Answer:** Every available frame up to the target count.
88. **What is the crop index?** **Speak:** A table mapping video IDs and frame indices to crop files and status. **Detail:** It carries timestamps, paths, and source split metadata. **Follow-up:** What ensures order? **Answer:** Sorting by frame index.
89. **Can the crop cache be reused?** **Speak:** Yes, if the shared dataset and index are preserved and paths remain valid. **Detail:** Metadata records a source-manifest hash. **Follow-up:** Is Kaggle working storage permanent? **Answer:** No, copy outputs to a durable Kaggle dataset or download them.
90. **What preprocessing caveat matters?** **Speak:** Detector misses and alignment errors can affect model inputs. **Detail:** The no-face count and crop quality should be reported. **Follow-up:** Is detection perfect? **Answer:** No.

### Group 10 — Spatial branch (91–100)

91. **What is the spatial branch?** **Speak:** A ResNet-18 that extracts visual features from aligned face frames. **Detail:** It returns 512 features per valid frame. **Follow-up:** Does it use temporal order? **Answer:** The baseline averages frame logits and has no sequence model.
92. **What is spatial-only classification?** **Speak:** Classifying a video using only its ResNet face features. **Detail:** The baseline head maps 512 features to two logits. **Follow-up:** Why keep it? **Answer:** It is a comparison baseline.
93. **How are frame predictions combined spatially?** **Speak:** The trainer averages valid frame logits for each video. **Detail:** The average is taken before video-level loss and metrics. **Follow-up:** Is this majority vote? **Answer:** No.
94. **What does frozen mean here?** **Speak:** Backbone weights do not receive optimizer updates. **Detail:** By default, the head trains while ResNet remains frozen. **Follow-up:** Can BatchNorm still update? **Answer:** Frozen backbone is kept in eval mode.
95. **What is layer4 fine-tuning?** **Speak:** Unfreezing the last ResNet stage while keeping earlier stages fixed. **Detail:** It allows higher-level features to adapt. **Follow-up:** Has that experiment been verified? **Answer:** No saved run is present in this checkout.
96. **What is a spatial baseline's limitation?** **Speak:** It treats sampled frames independently and averages their evidence. **Detail:** It cannot model motion or sequence order. **Follow-up:** Which branch addresses sequence? **Answer:** The temporal BiLSTM.
97. **Why output a 512-vector?** **Speak:** It is ResNet-18's pooled feature dimension and the agreed spatial interface. **Detail:** It combines with 128 frequency values. **Follow-up:** Combined width? **Answer:** 640.
98. **What would spatial input look like?** **Speak:** A batch of normalized RGB face images shaped B by 3 by 224 by 224. **Detail:** The video loader flattens frames for CNN processing then reshapes. **Follow-up:** What does B mean? **Answer:** Number of videos in the batch before flattening, depending on loader path.
99. **Can face quality affect spatial features?** **Speak:** Yes, blur, pose, alignment, and missed detections change the image evidence. **Detail:** This is why crop inspection is part of validation. **Follow-up:** Is quality-aware weighting implemented? **Answer:** No.
100. **What has the spatial run achieved?** **Speak:** The README reports 63.67% test accuracy and 61.75% F1 on 300 videos. **Detail:** It reports AUC .6815. **Follow-up:** Can I reproduce it from this checkout? **Answer:** No checkpoint and run outputs are tracked here.

### Group 11 — Frequency branch (101–110)

101. **What is frequency analysis?** **Speak:** Examining how image intensity varies at different spatial frequencies. **Detail:** Fine textures contribute higher-frequency structure. **Follow-up:** Does it prove a fake? **Answer:** No.
102. **What is an FFT?** **Speak:** A fast algorithm for computing the discrete Fourier transform. **Detail:** The pipeline applies it across image height and width. **Follow-up:** Is it applied across time? **Answer:** No.
103. **What is fftshift?** **Speak:** Reordering the spectrum so low frequencies appear near the center. **Detail:** It is applied to the two spatial dimensions. **Follow-up:** Does it change magnitude values? **Answer:** It reorders them.
104. **Why take log1p magnitude?** **Speak:** To compress a wide range of spectrum magnitudes. **Detail:** The implementation computes log(1 + absolute FFT). **Follow-up:** What does the FFT output? **Answer:** Complex coefficients.
105. **What input does frequency use?** **Speak:** The same RGB face crop, as floating point values in [0,1]. **Detail:** It does not use ImageNet normalization before FFT. **Follow-up:** Why? **Answer:** Mean subtraction and channel scaling would alter frequency values.
106. **What feature size does FrequencyCNN return?** **Speak:** 128 values per frame. **Detail:** Convolutional maps are globally pooled and projected. **Follow-up:** Does that output classify? **Answer:** No, it is a feature vector for fusion.
107. **Does frequency use different face crops?** **Speak:** No, the design reuses the shared crop cache. **Detail:** The branch transforms RGB pixels to spectrum representation. **Follow-up:** What does that ensure? **Answer:** Spatial and frequency inputs correspond to the same frame.
108. **What is a limitation of FFT features?** **Speak:** They can respond to resizing, compression, and acquisition differences as well as manipulation. **Detail:** Controlled preprocessing and ablations are needed. **Follow-up:** Does FFT encode frame motion? **Answer:** No.
109. **Is frequency-only performance reported?** **Speak:** No verified frequency-only run is included in the current checkout. **Detail:** The feature extractor is used inside full fusion. **Follow-up:** What experiment would answer it? **Answer:** Train a frequency-only classifier on the same split.
110. **What does a spectrum represent?** **Speak:** The strength and phase of spatial patterns at different frequencies. **Detail:** This implementation uses magnitude, discarding phase. **Follow-up:** Why magnitude? **Answer:** It gives a compact signal representation, though phase may contain useful information.

### Group 12 — Temporal branch (111–120)

111. **What is the temporal branch?** **Speak:** A bidirectional LSTM that processes ordered per-frame fused features. **Detail:** Each time step has 640 values. **Follow-up:** How many output values per time step? **Answer:** 512.
112. **What is an LSTM?** **Speak:** A recurrent network with gates that control retained and updated state. **Detail:** It models dependencies across a sequence. **Follow-up:** Why gates? **Answer:** To manage information over time.
113. **What does bidirectional mean?** **Speak:** The sequence is processed both forward and backward. **Detail:** The two hidden directions are concatenated. **Follow-up:** Is this real-time causal? **Answer:** No, backward processing uses future frames in the clip.
114. **Why preserve frame order?** **Speak:** Temporal models need to know which feature came before another. **Detail:** Samples are sorted by frame index. **Follow-up:** What if shuffled? **Answer:** Sequence meaning is corrupted.
115. **What is padding?** **Speak:** Adding placeholder positions so variable-length sequences fit in one batch tensor. **Detail:** The collator pads on the right. **Follow-up:** Are pads treated as real frames? **Answer:** No.
116. **What does a padding mask mean?** **Speak:** It marks which time positions are invalid padding. **Detail:** True indicates a padded position for the shared collator. **Follow-up:** How does LSTM avoid pads? **Answer:** Packed sequences use valid lengths.
117. **Why use packed sequences?** **Speak:** They let the recurrent model process only valid time steps. **Detail:** Sequence lengths are passed to pack_padded_sequence. **Follow-up:** What should length count? **Answer:** Valid face crops, not padded positions.
118. **What happens if a video has no face crops?** **Speak:** It is excluded from model batches and counted in run summaries. **Detail:** The loader avoids passing a zero-length sequence into the LSTM. **Follow-up:** Does it get a fake score? **Answer:** No prediction is produced by training/evaluation loaders.
119. **What is the temporal video representation?** **Speak:** A 512-dimensional vector from the final valid sequence state. **Detail:** The bidirectional final states are combined. **Follow-up:** What classifies it? **Answer:** The final MLP head.
120. **Is temporal-only ablation available?** **Speak:** No separate temporal-only trainer or result is verified. **Detail:** Current temporal processing is part of full fusion. **Follow-up:** How to test it? **Answer:** Train a temporal classifier with a defined per-frame feature source and matched data.

### Group 13 — Feature fusion (121–130)

121. **What is feature fusion?** **Speak:** Combining representations from different analysis branches. **Detail:** Spatial 512 plus frequency 128 gives 640 values per frame. **Follow-up:** Does this guarantee improvement? **Answer:** No.
122. **What is concatenation?** **Speak:** Joining feature vectors along their feature dimension. **Detail:** For each frame, the implementation concatenates spatial and frequency outputs. **Follow-up:** Result width? **Answer:** 640.
123. **Where does temporal processing happen?** **Speak:** After per-frame spatial-frequency concatenation. **Detail:** The BiLSTM consumes the ordered 640-dimensional sequence. **Follow-up:** Does it fuse raw images? **Answer:** No, it fuses learned features.
124. **What is late fusion?** **Speak:** Combining branch decisions or representations after branches have extracted features. **Detail:** This architecture fuses feature vectors before its classifier. **Follow-up:** Is it score averaging? **Answer:** No.
125. **What is an ablation?** **Speak:** Removing or changing one component to measure its contribution. **Detail:** Planned comparisons include spatial, frequency, spatial-frequency, and full fusion. **Follow-up:** Must splits match? **Answer:** Yes.
126. **Why use identical splits for branches?** **Speak:** So differences in results reflect model components rather than different videos. **Detail:** The shared manifest assigns one split per video/source group. **Follow-up:** Should branches resample? **Answer:** No.
127. **What if one branch is missing?** **Speak:** A matched ablation should intentionally remove that input and document its architecture. **Detail:** Do not silently substitute fake features. **Follow-up:** Can full fusion accept missing modalities today? **Answer:** No verified missing-modality path.
128. **What is the full fusion classifier?** **Speak:** A 512-to-128-to-2 MLP after temporal encoding. **Detail:** It uses ReLU and dropout .3. **Follow-up:** What do two outputs mean? **Answer:** REAL and FAKE logits.
129. **Why could fusion lower accuracy but raise recall?** **Speak:** It may shift decisions toward predicting more fakes, catching more positives while adding false alarms. **Detail:** Threshold and score distributions affect this trade-off. **Follow-up:** What should be reported? **Answer:** A full metric set and confusion matrix.
130. **Is the fusion result proof of branch contribution?** **Speak:** No, a matched set of ablations is needed. **Detail:** Spatial baseline versus full fusion alone does not isolate frequency and temporal effects. **Follow-up:** Which staged comparison helps? **Answer:** Spatial, frequency, spatial-frequency, then full fusion.

### Group 14 — Training and reproducibility (131–140)

131. **What is cross-entropy?** **Speak:** A loss that penalizes probability assigned away from the true class. **Detail:** The trainers use weighted cross-entropy. **Follow-up:** Input to cross-entropy? **Answer:** Logits and class labels.
132. **Why class weights?** **Speak:** To compensate for unequal class counts. **Detail:** The pilot aims for balanced classes, but code still supports weighting. **Follow-up:** Are weights a cure for leakage? **Answer:** No.
133. **What is AdamW?** **Speak:** An adaptive gradient optimizer with decoupled weight decay. **Detail:** It is used in the training scripts. **Follow-up:** Does it choose the model architecture? **Answer:** No.
134. **What is early stopping?** **Speak:** Ending training when validation progress stalls. **Detail:** The trainers use patience of three epochs. **Follow-up:** Which split controls it? **Answer:** Validation.
135. **How is a best checkpoint selected?** **Speak:** By validation loss in the current trainers. **Detail:** The best state is restored before final test evaluation. **Follow-up:** Can test select the epoch? **Answer:** No.
136. **What is a random seed?** **Speak:** A starting value for pseudorandom operations. **Detail:** Scripts seed Python, NumPy, and PyTorch where available. **Follow-up:** Does one seed guarantee bit-for-bit GPU reproducibility? **Answer:** Not always.
137. **What is a reproducible run?** **Speak:** One whose data, split, code, settings, and outputs are recorded well enough to repeat. **Detail:** Checkpoint and metrics should accompany configuration and manifest identity. **Follow-up:** Are all artifacts in this checkout? **Answer:** No.
138. **What is data leakage?** **Speak:** Information from evaluation data influencing training or model selection. **Detail:** Related source videos crossing splits is one risk. **Follow-up:** What prevents that? **Answer:** Source-group-level assignment.
139. **Why not commit the videos?** **Speak:** The dataset is large and subject to access and storage constraints. **Detail:** Keep data external and version manifests and instructions. **Follow-up:** Should trained weights be committed? **Answer:** Only if project policy, storage, and licensing allow; current checkout omits them.
140. **Why use a separate output directory?** **Speak:** To preserve original data and keep run artifacts organized. **Detail:** Trainers write checkpoints and JSON outputs there. **Follow-up:** Is output directory the same as repo? **Answer:** It can be external.

### Group 15 — Metrics and threshold (141–150)

141. **What is accuracy?** **Speak:** The fraction of all examples classified correctly. **Detail:** It can hide class-specific errors. **Follow-up:** Formula? **Answer:** (TP+TN)/(TP+TN+FP+FN).
142. **What is precision?** **Speak:** Among predicted fakes, the fraction that are actually fake. **Detail:** It reflects false-positive cost. **Follow-up:** Formula? **Answer:** TP/(TP+FP).
143. **What is recall?** **Speak:** Among actual fakes, the fraction detected as fake. **Detail:** It is also called sensitivity. **Follow-up:** Formula? **Answer:** TP/(TP+FN).
144. **What is F1?** **Speak:** The harmonic mean of precision and recall. **Detail:** It balances both but depends on the selected threshold. **Follow-up:** Formula? **Answer:** 2PR/(P+R).
145. **What is ROC-AUC?** **Speak:** A summary of how well scores rank positive above negative across thresholds. **Detail:** It does not select a deployment threshold. **Follow-up:** Is it independent of class balance in all practical senses? **Answer:** The ROC definition is prevalence-insensitive, but estimates and use context still matter.
146. **What is a confusion matrix?** **Speak:** A table of true and predicted class counts. **Detail:** For fusion, README reports TN73, FP77, FN33, TP117 at .50. **Follow-up:** Which error is false alarm? **Answer:** FP.
147. **What is a classification threshold?** **Speak:** The score cutoff used to turn a probability into a class. **Detail:** Default is fake score >= .50. **Follow-up:** Which side is fake? **Answer:** Equal to or above cutoff.
148. **Why tune threshold on validation?** **Speak:** To choose an operating point without contaminating the final test estimate. **Detail:** Freeze it before one final test evaluation. **Follow-up:** Can the same validation data also be used for training? **Answer:** It should not update weights.
149. **What is calibration?** **Speak:** Agreement between predicted probabilities and observed frequencies. **Detail:** Softmax output is not automatically calibrated. **Follow-up:** Is calibration verified here? **Answer:** No.
150. **What is a threshold sweep?** **Speak:** Computing metrics across multiple cutoffs on validation scores. **Detail:** Save per-video scores and choose by a predeclared objective. **Follow-up:** Is that script run? **Answer:** It was implemented but not yet run, per current audit.

### Group 16 — Reported results (151–160)

151. **What fusion accuracy is reported?** **Speak:** 63.33% on the 300-video held-out test split. **Detail:** This is reported in the current project README and prior evaluation summary. **Follow-up:** Is the raw metrics file tracked? **Answer:** No.
152. **What fusion precision is reported?** **Speak:** 60.31%. **Detail:** At threshold .50, the README confusion matrix has 117 true positives and 77 false positives. **Follow-up:** Why not higher? **Answer:** Many real videos were flagged fake.
153. **What fusion recall is reported?** **Speak:** 78.00%. **Detail:** It detects 117 of 150 fake test videos in the reported matrix. **Follow-up:** How many fake videos missed? **Answer:** 33.
154. **What fusion F1 is reported?** **Speak:** 68.02%. **Detail:** It combines precision and recall at threshold .50. **Follow-up:** Can another threshold change it? **Answer:** Yes.
155. **What fusion AUC is reported?** **Speak:** 0.68436. **Detail:** It summarizes ranking across thresholds. **Follow-up:** Does it set a cutoff? **Answer:** No.
156. **How does fusion compare to spatial accuracy?** **Speak:** Reported accuracy is slightly lower: 63.33% versus 63.67%. **Detail:** Difference is about 0.34 percentage points. **Follow-up:** Is that a large established difference? **Answer:** Not from one small test alone.
157. **How does fusion compare on recall?** **Speak:** Reported recall rises from 58.67% spatial to 78.00% fusion. **Detail:** The fusion model catches more fakes at the chosen cutoff. **Follow-up:** What is the trade-off? **Answer:** Lower precision and more false positives.
158. **What do the test counts mean?** **Speak:** The reported fusion set has 150 real and 150 fake videos. **Detail:** README confusion matrix totals 300. **Follow-up:** Is the full 7000 dataset the test set? **Answer:** No.
159. **Can the result be independently verified from Git?** **Speak:** Not fully; the model and raw prediction artifacts are absent. **Detail:** The numbers are documented but cannot be recomputed in this checkout. **Follow-up:** What would improve auditability? **Answer:** Preserve checkpoint, prediction CSV, metrics JSON, config, and manifest hash.
160. **What should be said about these results?** **Speak:** They are preliminary pilot results showing a recall-precision trade-off. **Detail:** Avoid claiming definitive superiority. **Follow-up:** What next? **Answer:** Matched ablations, validation threshold selection, then frozen-threshold test evaluation.

### Group 17 — Application and inference (161–170)

161. **What is Streamlit?** **Speak:** A Python framework for building interactive data applications. **Detail:** The project app provides upload and prediction pages. **Follow-up:** How is it launched? **Answer:** With streamlit run app.py.
162. **What upload types are supported?** **Speak:** MP4, MOV, and AVI videos in the app. **Detail:** The interface also accepts image files for aligned face-image prediction. **Follow-up:** What is the app limit? **Answer:** The current UI sets a 500 MB cap.
163. **What happens after upload?** **Speak:** The app samples frames, detects and aligns faces, then predicts from the configured checkpoint. **Detail:** It presents crop previews and a fake score. **Follow-up:** Are uploads training data? **Answer:** No.
164. **How is a video score calculated?** **Speak:** Inference averages valid frame logits according to the shared inference pipeline, then applies softmax. **Detail:** The class-1 score is compared with threshold. **Follow-up:** Why match training aggregation? **Answer:** To keep evaluation and deployment behavior consistent.
165. **What is inference mode?** **Speak:** A model evaluation path that avoids gradient computation. **Detail:** It saves memory and prevents training updates. **Follow-up:** Does eval mode alone disable gradients? **Answer:** No, inference_mode does.
166. **Why must checkpoint paths be configured?** **Speak:** The application needs the trained weights to produce the trained model's predictions. **Detail:** A placeholder path causes a checkpoint-not-found error. **Follow-up:** Should a checkpoint be in Git? **Answer:** Not currently; provide it separately or use configured storage.
167. **Why use pretrained=False when loading a checkpoint?** **Speak:** To avoid initializing with unrelated ImageNet weights before loading trained weights. **Detail:** The checkpoint should fully provide model state. **Follow-up:** What if keys mismatch? **Answer:** Strict loading should fail visibly.
168. **What does the fake score mean?** **Speak:** It is the model's softmax score for the fake class. **Detail:** It is not a guaranteed probability of truth unless calibrated. **Follow-up:** Should users treat it as proof? **Answer:** No.
169. **What does the dashboard not yet do?** **Speak:** It does not provide validated explanations or continual learning. **Detail:** Those pages are placeholders. **Follow-up:** Are those Phase 1 requirements? **Answer:** No, they are future stages.
170. **How should the demo be described?** **Speak:** As a prototype that runs a trained pilot classifier on uploaded media. **Detail:** Explain the small test set and operating threshold. **Follow-up:** Is it production forensic evidence? **Answer:** No.

### Group 18 — Code implementation (171–180)

171. **Where is the model code?** **Speak:** Under src/deepfake_detection/models. **Detail:** It contains spatial, frequency, temporal, and fusion model components. **Follow-up:** Where are CLI scripts? **Answer:** In scripts.
172. **Where is face preparation implemented?** **Speak:** In src/deepfake_detection/data/prepare_faces.py. **Detail:** It reads manifest video paths and creates the shared cache. **Follow-up:** What does it write? **Answer:** Crops, crop index, and dataset metadata.
173. **Where are shared loaders?** **Speak:** In the data module's shared face-crop dataset and collator. **Detail:** These preserve split and frame metadata. **Follow-up:** Do old loaders still exist? **Answer:** Yes, but they are legacy raw-video paths.
174. **What does the pilot manifest script do?** **Speak:** It creates a deterministic smaller manifest with group-aware splits and validation. **Detail:** It writes a separate summary JSON. **Follow-up:** Does it modify the full manifest? **Answer:** No.
175. **What does the fusion trainer consume?** **Speak:** The shared crop dataset, manifest, crop index, and optional spatial checkpoint. **Detail:** It trains the frequency, temporal, and classifier components with the spatial branch setup. **Follow-up:** Does it access original videos? **Answer:** The modern training path consumes crops.
176. **What does the inference module share with training?** **Speak:** The same face detector and alignment conventions and model aggregation logic. **Detail:** This reduces train/deploy preprocessing drift. **Follow-up:** Should that be tested with samples? **Answer:** Yes.
177. **What is the role of configuration?** **Speak:** Configuration records defaults, but the CLI scripts may define their own active defaults. **Detail:** Current config.json is not loaded by training scripts. **Follow-up:** Which settings govern a run? **Answer:** Inspect the command and checkpoint metadata.
178. **Why document source paths?** **Speak:** So a reviewer can trace design decisions and reproduce commands. **Detail:** The architecture guide points to implementation modules. **Follow-up:** Is code path documentation proof it runs? **Answer:** No, runtime testing is separate.
179. **What is a unit test?** **Speak:** A small check of one function or component contract. **Detail:** Synthetic tests can check dimensions and metadata. **Follow-up:** Does a shape test validate model accuracy? **Answer:** No.
180. **What project artifacts are absent?** **Speak:** Checkpoints, dataset manifests, crop cache, and raw evaluation outputs are not in the current checkout. **Detail:** README reports results but supporting artifacts are external. **Follow-up:** Can the repository alone reproduce them? **Answer:** Not without the data and saved run artifacts.

### Group 19 — Design decisions and limitations (181–190)

181. **Why process frames individually in spatial and frequency branches?** **Speak:** It keeps branch interfaces simple and produces one representation per frame. **Detail:** Temporal modeling happens afterward. **Follow-up:** Does this capture motion directly? **Answer:** No.
182. **Why share one manifest?** **Speak:** It fixes video identity, label, source group, and split across all branches. **Detail:** That enables fair ablations. **Follow-up:** What if branches have separate manifests? **Answer:** Their comparisons may be confounded.
183. **Why source-aware splitting?** **Speak:** Related manipulated and original videos should not leak across partitions. **Detail:** The generator groups related sources before assigning splits. **Follow-up:** Does code guarantee source IDs are correct? **Answer:** No, source mapping still needs verification.
184. **Why not call the split leakage-free yet?** **Speak:** The source-group algorithm is present, but identity relationships and generator inputs require external verification. **Detail:** Group separation proves only separation of assigned IDs. **Follow-up:** What would validate identities? **Answer:** Audit filename mappings against metadata and known source pairs.
185. **Why 2,000 videos?** **Speak:** It is a manageable pilot for faster development and demonstration. **Detail:** It targets 1000 real and 1000 fake. **Follow-up:** Is it the final benchmark? **Answer:** No.
186. **What is a class imbalance?** **Speak:** Unequal counts between classes. **Detail:** Full FF-C23 has six fake videos for each real video overall. **Follow-up:** How does the pilot address it? **Answer:** It targets balanced real and fake counts.
187. **What is a key data limitation?** **Speak:** Dataset availability and source-group correctness cannot be verified from this checkout. **Detail:** No full videos or crop cache are tracked. **Follow-up:** How to keep data? **Answer:** Store externally with stable manifests and hashes.
188. **What is a key evaluation limitation?** **Speak:** One 300-video pilot test set gives uncertain estimates. **Detail:** The result is not evidence of broad real-world performance. **Follow-up:** What is needed? **Answer:** Larger representative evaluation and repeated runs.
189. **What is a key modeling limitation?** **Speak:** The fusion architecture is simple feature concatenation plus BiLSTM and may not be optimal. **Detail:** Missing-modality behavior and quality weighting are not verified. **Follow-up:** Should we change architecture now? **Answer:** First run controlled matched experiments.
190. **What is a key repository limitation?** **Speak:** Results are not fully reproducible from tracked artifacts. **Detail:** Model files and predictions are external. **Follow-up:** How can that improve? **Answer:** Archive safe-to-share checkpoints, metrics, configs, and predictions with hashes.

### Group 20 — Advanced and tricky questions (191–200)

191. **Can a high fake score prove a video is manipulated?** **Speak:** No, it is a model output, not forensic proof. **Detail:** Errors and distribution shifts are possible. **Follow-up:** How should it be presented? **Answer:** As a decision-support estimate with limitations.
192. **Why might the model learn compression artifacts?** **Speak:** Compression changes spatial and frequency patterns correlated with labels. **Detail:** Dataset shortcuts can look predictive in a narrow sample. **Follow-up:** How to test this? **Answer:** Controlled compression and cross-condition evaluations.
193. **Could train-test leakage remain despite group-safe splits?** **Speak:** Yes, if group IDs miss real relationships or near-duplicate frames cross splits. **Detail:** Grouping needs independent audit. **Follow-up:** What else can check duplicates? **Answer:** Hashes or perceptual similarity analysis.
194. **Why is validation not a final score?** **Speak:** It informs model selection and threshold choices. **Detail:** Repeated decisions can overfit validation. **Follow-up:** What is reserved for final reporting? **Answer:** A test set evaluated once with frozen choices.
195. **What should be frozen before test evaluation?** **Speak:** Model checkpoint, threshold, preprocessing, aggregation, and metric definitions. **Detail:** Keep an experiment record. **Follow-up:** Can test errors lead to tuning? **Answer:** That creates a new exploratory cycle and needs a new untouched test set.
196. **Why may accuracy and F1 disagree?** **Speak:** They weight errors differently and F1 ignores true negatives. **Detail:** Class balance and threshold influence each metric. **Follow-up:** Which is the only correct metric? **Answer:** None; choose metrics based on project goals.
197. **What conclusion follows from current fusion results?** **Speak:** Fusion has higher reported recall and F1 but slightly lower accuracy and precision than spatial baseline. **Detail:** AUC is nearly unchanged. **Follow-up:** Is it a definitive win? **Answer:** No.
198. **What is the next scientifically useful experiment?** **Speak:** Matched ablations using one split and frozen protocol. **Detail:** Then select a threshold on validation and evaluate test once. **Follow-up:** Why matched? **Answer:** To isolate which branch contributes.
199. **What does “completed Phase 1” mean?** **Speak:** Reproducible data preparation, all planned branch comparisons, final validation choices, held-out evaluation, and a functioning demo. **Detail:** Missing artifacts or unrun experiments should be listed. **Follow-up:** Is all that complete now? **Answer:** No, several experiments and verification steps remain.
200. **What is the project's honest current status?** **Speak:** A prototype has spatial and full-fusion training code, reported pilot results, and a Streamlit demo. **Detail:** Artifacts are absent from this checkout and independent ablations and validation threshold selection remain. **Follow-up:** What is the next step? **Answer:** Run validation-only threshold selection, then controlled ablations without touching the test set.
