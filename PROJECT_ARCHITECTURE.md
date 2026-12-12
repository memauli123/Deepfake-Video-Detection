# Project Architecture — DeepGuard AI

This document describes the code in the checked-out repository <code>DeepGuard-Integration</code>, branch <code>integration/deepguard-fusion</code>, commit <code>9dbdfd0</code>. It distinguishes the implementation that exists from work that is only planned or claimed in text.

## Verified implementation at a glance

| Area | What the source implements | Important boundary |
|---|---|---|
| Dataset | A source-group-aware full-manifest builder, deterministic 2,000-video pilot selector, and common crop-index loader | Source IDs are inferred from names; the dataset/manifest/crops are not in the tracked checkout |
| Face preparation | Uniform frame sampling, RetinaFace five-landmark detection, face alignment, 224 × 224 RGB JPEG cache | Crops are prepared once and shared; videos with zero successful crops are excluded from model datasets |
| Spatial | ImageNet-pretrained ResNet-18 feature encoder producing 512 features/frame plus a binary frame head | Backbone is frozen by default; optionally unfreezes layer4 |
| Frequency | Centered log-magnitude 2-D FFT and CNN projection to 128 features/frame | No standalone frequency training/evaluation script exists; it is trained within fusion |
| Temporal | Two-layer bidirectional LSTM over 640-D frame features with packed sequence lengths | No standalone temporal-only trainer exists |
| Fusion | Concatenate spatial/frequency vectors per frame, then BiLSTM and MLP produce one video logit pair | This is feature concatenation plus recurrence, not cross-attention |
| Training | Spatial baseline and full fusion trainers; validation-loss checkpoint selection and final test evaluation | Run histories, metric JSON files, and checkpoints are external and absent from Git |
| Inference | Strict fusion checkpoint loading; consistent crop preprocessing; softmax fake score and threshold decision | Score is not calibrated probability; threshold is currently 0.50 and validation-only selection is pending |
| UI | Streamlit dashboard with video upload, crop display, score, threshold, and static evaluation page | Explainability and continual-learning pages are informational placeholders |

## Overall data flow

~~~mermaid
flowchart TD
    A[FF-C23 source videos and metadata] --> B[scripts/build_manifest.py: infer source groups and 70/15/15 split]
    B --> C[scripts/create_pilot_manifest.py: seeded group-safe balanced 2000-video pilot]
    C --> D[video_manifest.csv and summary JSON]
    D --> E[prepare_faces.py: uniform frame sample]
    E --> F[RetinaFace 5 landmarks; choose face; align to 224x224]
    F --> G[shared_pilot_dataset/crops/<video_id>/<frame_index>.jpg]
    F --> H[crop_index.csv: IDs, labels, source, split, frame index/time, status]
    G --> I[SharedFaceCropDataset: ordered decoded RGB tensors]
    H --> I
    I --> J[RGB in [0,1] for FFT]
    I --> K[ImageNet-normalized RGB for ResNet-18]
    K --> L[Spatial ResNet-18: 512/frame]
    J --> M[FFT log-magnitude + FrequencyCNN: 128/frame]
    L --> N[Concatenate 640 features/frame]
    M --> N
    N --> O[2-layer bidirectional LSTM with packed lengths]
    O --> P[MLP 512→128→2]
    P --> Q[video-level REAL/FAKE logits]
    Q --> R[softmax fake score; threshold decision]
    S[Streamlit upload] --> E2[Same frame sampling and face preprocessing]
    E2 --> K
    E2 --> J
    R --> T[Dashboard result and aligned crops]
~~~

The diagram shows the implementation path. It does not imply that the source-group mapping has been independently proven correct or that the reported metrics can be reproduced from files currently in Git.

## Dataset and preprocessing pipeline

### 1. Full manifest construction

<code>scripts/build_manifest.py</code> reads one master metadata CSV from a ZIP. It requires expected counts for seven folders and checks path uniqueness and label/folder agreement. Labels become <code>0=REAL</code> and <code>1=FAKE</code>; the folder name becomes the manipulation category.

Its <code>UnionFind</code> class builds connected source groups from filename conventions:

- Five standard FF++ manipulation folders use two numeric IDs in the video stem. The two IDs are joined as one component, and original rows are associated with the component containing their numeric ID.
- DeepFakeDetection uses an actor/scene naming pattern. Target and source actor-scene nodes are joined. The experiment suffix is parsed but is not part of the grouping key.

The split assignment is a seeded greedy heuristic. Within each family, it places whole components into train, validation, or test while minimizing squared normalized deviation from 70/15/15 row-count targets. No component is intentionally split across those splits. This enforces group isolation for the IDs it inferred; it cannot prove the inference captures every true relationship.

### 2. Pilot selection

<code>scripts/create_pilot_manifest.py</code> reads the full CSV and validates required fields, label semantics, duplicates, and manipulation/REAL consistency. It first tries to preserve a pre-existing split if each source group has one valid split, every split has both labels, and proportions fall within its tolerance. Otherwise, it assigns entire groups with a seeded greedy objective that considers total size, class counts, and fake manipulation categories.

It then samples videos within the already-assigned groups. Real videos are allocated approximately by split ratios; fake videos are targeted as evenly as capacities allow across the categories present. The default target is 1,000 REAL and 1,000 FAKE, with 70/15/15 splits. Exact counts can be constrained by group separation and group capacity. The script reports the actual counts and rejects source-group crossover or duplicate video paths. It writes a separate CSV and companion summary JSON; it guards against overwriting the input manifest.

The six fake categories used by the full-manifest builder are <code>DeepFakeDetection</code>, <code>Deepfakes</code>, <code>Face2Face</code>, <code>FaceShifter</code>, <code>FaceSwap</code>, and <code>NeuralTextures</code>. <code>original</code> is the REAL category.

### 3. Frame sampling, face detection, and crop caching

<code>prepare_faces.py</code> samples at most ten frames per video by applying integer <code>linspace(0, frame_count - 1, count)</code>, then sorts/deduplicates the frame indices. If a video has fewer frames than requested, it uses its available frame indices instead of duplicating them.

For each frame, RetinaFace is called with the configured confidence threshold (default 0.90). Detections without all five landmarks are ignored. <code>order_landmarks_by_image_side</code> sorts the two eye points and two mouth corners by image x-coordinate, avoiding ambiguity from anatomical left/right labels. The detector chooses highest confidence, breaking ties by face-box area. <code>align_face</code> estimates a partial affine/similarity transform with LMedS and maps five points to a fixed 224 × 224 template; pixels outside the source are reflected. The BGR frame is converted to RGB.

Successful aligned crops are stored once as JPEG quality 95 under <code>crops/&lt;video_id&gt;/&lt;frame_index&gt;.jpg</code>. The manifest records video-level labels and splits. The crop index records per-frame ID/path, frame index, timestamp, crop path, status, detector, threshold, dimensions, color space, and encoding. Failed frames are marked <code>no_face</code> or <code>unreadable</code>; the code never substitutes the uncropped full frame. The source manifest hash and processing counts are written to <code>dataset_metadata.json</code>.

### 4. Shared loader and branch views

<code>SharedFaceCropDataset</code> validates the video manifest and split, verifies source groups do not cross splits, checks crop metadata against the authoritative video manifest, rejects duplicate valid frame indices, resolves crop paths relative to the dataset folder, and sorts frames in ascending source index. Videos with no successful crop are omitted and counted.

Each on-disk RGB JPEG becomes a float tensor with shape <code>(T, 3, 224, 224)</code>. The loader returns two views from those same pixels:

- <code>rgb_frames</code>: float RGB in [0,1], for FFT.
- <code>spatial_frames</code>: channel-wise ImageNet normalized values, for ResNet-18. Means are [0.485, 0.456, 0.406]; standard deviations are [0.229, 0.224, 0.225].

<code>collate_shared_videos</code> batches videos with different valid-crop counts. It right-pads to the longest sequence in that batch, returns original valid lengths, and sets <code>padding_mask=True</code> for padding positions. It also pads frame indices and timestamps with -1. The fusion model indexes only valid frames before branch processing, then the BiLSTM packs true lengths.

## Model architecture and tensor contracts

| Component | Input | Operation | Output |
|---|---|---|---|
| Spatial encoder | <code>(B,T,3,224,224)</code> normalized RGB; flatten valid frames to <code>(N,3,224,224)</code> | Torchvision ResNet-18 without final ImageNet FC; global average pooled feature | <code>(N,512)</code>; reshape to per-frame semantics |
| Spatial-only head | <code>(N,512)</code> | Linear 512→2 | Frame logits <code>(N,2)</code>; trainer averages valid-frame logits per video |
| FFT transform | <code>(N,3,H,W)</code> raw RGB in [0,1] | 2-D FFT over H,W; shift zero-frequency center; log(1+absolute magnitude) | <code>(N,3,H,W)</code> nonnegative spectra |
| Frequency CNN | <code>(N,3,224,224)</code> spectrum | Conv 3→32, pool; Conv 32→64, pool; Conv 64→128; adaptive average pool; linear projection | <code>(N,128)</code> |
| Frame fusion | Valid spatial and frequency features | Concatenate along feature axis | <code>(B,T,640)</code>, with 512+128=640 |
| TemporalLSTM | Padded <code>(B,T,640)</code>, lengths/mask | 2-layer, bidirectional LSTM, hidden size 256 per direction; packed sequences | Per-frame sequence output and per-video vector <code>(B,512)</code> |
| Video classifier | <code>(B,512)</code> | Linear 512→128, ReLU, dropout 0.3, linear 128→2 | Video logits <code>(B,2)</code> |
| Decision | Fake-class softmax score | Compare score with threshold; >= threshold means FAKE | Label plus displayed fake score |

In ResNet-18 at 224 × 224, the conventional Torchvision path downsamples through a 7 × 7 stride-2 stem and max-pool, then four residual stages with channels 64, 128, 256, and 512. Global average pooling leaves 512 values. Here the stock final fully connected layer is replaced by identity to expose the embedding, and a new 2-class linear head is attached for spatial-only classification.

The integrated fusion path uses the ResNet feature extractor, not the spatial-only 2-class head. The frequency module’s final linear layer is a 128-D feature projection, not a standalone REAL/FAKE head. There is no cross-attention module in the current source.

### Temporal masking

A boolean <code>padding_mask</code> follows the PyTorch convention used here: <code>True</code> means padding. Valid frames must occupy the left side of the sequence and padding must be on the right. The temporal class derives lengths from the mask when needed, checks that explicit lengths and mask agree, packs the sequence with <code>pack_padded_sequence</code>, and unpacks to the original max length. Padded sequence outputs are zero. The video embedding concatenates the final-layer forward and backward hidden state. Every video must have at least one successful crop; a video with none is excluded before batching.

## Training and evaluation flow

### Spatial baseline

<code>train_spatial.py</code> creates shared-crop datasets for all three splits, verifies both classes survive crop filtering, uses a weighted cross-entropy loss for the spatial binary head, and AdamW for parameters with <code>requires_grad</code>. Defaults are 10 epochs, batch size 8, learning rate 1e-3, seed 42, and frozen pretrained ResNet stages. <code>--fine-tune-layer4</code> enables the last ResNet stage; <code>--no-pretrained</code> disables ImageNet initialization. The docs example overrides batch size to 4.

For each video, valid frames are classified independently. The trainer averages valid-frame logits, then computes one video-level loss and metrics. It validates every epoch, selects lowest validation loss, early-stops after three stale validation epochs, reloads the best checkpoint, and evaluates the test split. It saves checkpoint, metrics JSON, and history JSON to the chosen external output directory.

### Full fusion

<code>train_fusion.py</code> uses the same crop dataset/manifest, weighted cross-entropy, and AdamW. Defaults are 8 epochs, batch size 2, learning rate 1e-4, seed 42; it optionally initializes the ResNet backbone from the spatial checkpoint and optionally fine-tunes layer4. By default all spatial backbone stages are frozen, while the frequency CNN, temporal LSTM, and final video classifier train jointly. The best epoch is selected using validation loss; early stopping patience is three; the best checkpoint is then evaluated on the held-out test split.

The checkpoint stores model type/state dict, class order, feature dimensions, temporal settings, normalization note, trainable stages, seed, dataset path, spatial initialization reference, best epoch, and validation metrics. Training histories and metrics JSON are external artifacts. They are not currently tracked in the checkout.

### Metric definitions

For the FAKE class as positive: precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R); accuracy = (TP+TN)/(TP+TN+FP+FN). ROC-AUC is the area under the true-positive-rate versus false-positive-rate curve across possible thresholds. It measures ranking discrimination and does not select a decision threshold by itself. The code uses threshold 0.50 when computing binary metrics; the dashboard has a threshold slider. Validation-only threshold selection is still pending according to the README.

The README reports full-fusion held-out metrics at 0.50: accuracy 63.33%, precision 60.31%, recall 78.00%, F1 68.02%, ROC-AUC 0.68436, and confusion matrix [[73,77],[33,117]] in actual REAL/FAKE row order and predicted REAL/FAKE column order. It reports spatial-only values of 63.67%, 65.19%, 58.67%, 61.75%, and 0.6815 respectively. The README says 300 test videos, balanced 150 per class. These values are reported but not independently auditable from this checkout: prediction files, evaluation JSON, history JSON, and checkpoints are absent. Treat them as project-reported pilot numbers, not artifacts freshly recomputed here.

## Inference and Streamlit interaction

1. <code>app.py</code> reads <code>DEEPFAKE_CHECKPOINT</code> from a local ignored <code>.env</code> file or environment variable.
2. The user chooses Video Detection, uploads MP4/MOV/AVI (server limit 500 MB), and chooses a face threshold and fake-decision threshold.
3. The uploaded video is saved temporarily. <code>read_aligned_video_crops</code> samples 10 ordered frames, runs the same RetinaFace/alignment code, and errors if no frames or no successful faces are found.
4. <code>prepare_crop_views</code> mimics JPEG-95 encoding/decoding, resizes to 224 × 224, forms raw RGB and ImageNet-normalized copies.
5. <code>predict_fake_score</code> forms a batch with B=1, runs evaluation/inference mode, checks output shape (1,2), and returns softmax class-1 score.
6. <code>classify_fake_score</code> compares that score to the selected threshold. The app shows label, score, threshold, device, and successful aligned crops with source frame indices.
7. The score is not calibrated as a real-world probability. The demo is a prototype and its reported pilot accuracy is modest.

<code>load_fusion_model</code> instantiates the architecture with <code>pretrained_spatial=False</code>, then loads the trusted checkpoint state dict strictly. This avoids overwriting trained weights with a fresh ImageNet download. Checkpoints are loaded from a trusted project path, not from an uploaded video.

## Repository dependency map

~~~mermaid
flowchart LR
    M[scripts/build_manifest.py] --> P[scripts/create_pilot_manifest.py]
    P --> F[data/prepare_faces.py]
    F --> SD[data/shared_dataset.py]
    SD --> TS[train_spatial.py]
    SD --> TF[train_fusion.py]
    SD --> SC[models/spatial_cnn.py]
    SD --> FC[data/frequency_dataset.py]
    FC --> FFT[models/frequency.py]
    FFT --> FNN[models/frequency_cnn.py]
    SC --> FU[models/fusion.py]
    FNN --> FU
    TL[models/temporal.py] --> FU
    FU --> TF
    FU --> INF[inference.py]
    F --> INF
    INF --> APP[app.py]
    APP --> UI[Streamlit dashboard]
    T[tests] -. synthetic contract checks .-> SD
    T -. model/inference checks .-> SC
    T -.-> FU
~~~

## Current stage status

| Status | Components |
|---|---|
| Implemented in code | pilot manifest generation; source-group checks; shared face preparation/cache; shared loader; spatial ResNet; FFT transform; frequency CNN; mask-aware BiLSTM; SFT fusion; spatial/fusion training scripts; strict inference loader; Streamlit upload/evaluation pages |
| Present only as prototype or incomplete evaluation | branch-level extractors have synthetic shape tests; only spatial baseline and full fusion have training scripts; no frequency-only, spatial+frequency, or temporal-only trainer/ablation runner; no validation-only threshold report or saved predictions in Git |
| Not implemented | Integrated Gradients/Grad-CAM explanation output; continual adaptation/knowledge distillation; actual unseen-manipulation or cross-dataset generalization experiment; real-time/production service guarantees |
| Needs verification | inferred source IDs against original metadata; actual Kaggle counts and split/crop exclusions from saved artifacts; training histories and checkpoint provenance; repeated/matched ablations; threshold selected from validation only; demo behavior on diverse real/fake videos |

## Known documentation/config mismatches

The checked-in <code>README.md</code> is the most current overview but its metric statements have no tracked metric JSON beside them. Several older README files still say the project is planned or has no models/tests. <code>docs/shared_pilot_dataset.md</code> contains stale paragraphs claiming frequency/temporal are not integrated and no real training occurred, despite later sections, code, and the root README describing fusion training/results. <code>tests/README.md</code> also says there are no tests although 29 test functions exist. <code>configs/config.json</code> is a generic legacy config (10 epochs, batch 8, LR 1e-4) and is not read by the two modern trainers; each trainer defines CLI defaults directly. Use actual command-line arguments and checkpoint metadata for a specific run.
