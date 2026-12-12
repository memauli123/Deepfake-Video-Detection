# DeepGuard AI — Viva Quick Revision

Repository reviewed: <code>DeepGuard-Integration</code>, branch <code>integration/deepguard-fusion</code>, commit <code>9dbdfd0</code>. This sheet summarizes code-confirmed facts and marks reported results whose source artifacts are not in Git.

## Project in 30 seconds

DeepGuard AI is a research prototype that takes a short video, samples up to ten frames, detects and aligns faces with RetinaFace, and analyzes each shared face crop through spatial and frequency feature extractors. It concatenates 512 ResNet-18 features with 128 FFT-CNN features per frame, processes the ordered 640-D sequence with a two-layer bidirectional LSTM, and outputs one video-level REAL/FAKE score. The Streamlit app displays the score and threshold-based label. The current system is not production-ready and does not yet implement explainability, continual learning, or unseen-manipulation evaluation.

## One-line architecture

~~~text
Video → 10 uniformly sampled frames → RetinaFace 5-point alignment → same 224×224 RGB crops
   ├─ ImageNet normalized → ResNet-18 → 512/frame ─┐
   └─ RGB [0,1] → FFT log-magnitude → CNN → 128/frame ─┴→ concatenate 640/frame
      → packed 2-layer BiLSTM → MLP → two video logits → softmax fake score → threshold
~~~

## Facts to memorize

| Item | Verified value/meaning |
|---|---|
| Labels | 0 REAL, 1 FAKE |
| Full FF-C23 inventory | Reported 7,000 videos: 1,000 real; six fake folders × 1,000 each. Not stored in this Git checkout. |
| Pilot | README reports 2,000 total: 1,000 real and 1,000 fake |
| Reported split | 1,400 train / 300 validation / 300 test before crop exclusions |
| Leakage guard | Split on source groups; grouping is inferred from filename patterns and needs source-metadata review |
| Frame sampling | At most 10 uniformly spaced indices; fewer frames means sample the available frames |
| Face detector | RetinaFace with five landmarks; default confidence threshold 0.90 |
| Crop | 224 × 224 aligned RGB; JPEG quality 95; stored as RGB uint8, no normalization on disk |
| Spatial view | ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| Frequency view | Same crop, decoded RGB floats in [0,1] before FFT |
| Spatial encoder | Torchvision ResNet-18; 512 features/frame; baseline binary head 512→2 |
| Frequency transform | FFT2 over image axes → shift zero frequency to center → log(1+|spectrum|) |
| Frequency CNN | Conv channels 3→32→64→128, pooling, global adaptive pooling, 128-D projection |
| Temporal model | 2-layer bidirectional LSTM; input 640; hidden size 256/direction; output video vector 512 |
| Fusion classifier | 512→128, ReLU, dropout 0.3, 128→2 |
| Fusion training defaults | 8 epochs, batch 2, learning rate 1e-4, seed 42; best validation loss; patience 3 |
| Spatial trainer defaults | 10 epochs, batch 8, learning rate 1e-3, seed 42; frozen backbone unless layer4 flag |
| Inference | Uses evaluation mode and no-grad inference; checkpoint state loaded strictly without downloading pretrained ImageNet weights |
| Current UI threshold | 0.50 default. Fake score is not calibrated probability. Validation-only threshold selection is pending. |

## Reported evaluation — treat as unverified artifacts

The current README reports the following at threshold 0.50 on a balanced 300-video pilot test split (150 REAL, 150 FAKE):

| Metric | Spatial ResNet-18 | Full SFT fusion |
|---|---:|---:|
| Accuracy | 63.67% | 63.33% |
| Precision | 65.19% | 60.31% |
| Recall | 58.67% | 78.00% |
| F1-score | 61.75% | 68.02% |
| ROC-AUC | 0.6815 | 0.68436 |

Fusion confusion matrix, rows actual REAL/FAKE and columns predicted REAL/FAKE: [[73, 77], [33, 117]]. That means TN=73, FP=77, FN=33, TP=117. The metrics/history/prediction files and checkpoints are not in the tracked checkout, so these numbers are repository-reported and cannot be independently recomputed here. Fusion has higher recall and F1, but slightly lower accuracy and precision; AUC is nearly unchanged. This is not proof that fusion is better overall.

### Formulas (FAKE is the positive class)

- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP): among predicted fakes, how many are fake?
- Recall = TP / (TP + FN): among actual fakes, how many did the model find?
- F1 = 2 × Precision × Recall / (Precision + Recall)
- False-positive rate = FP / (FP + TN)
- ROC-AUC = area under the ROC curve across thresholds; it does not choose a threshold.
- Convolution output size (per spatial axis): floor((input + 2×padding − dilation×(kernel−1) − 1)/stride + 1).
- ImageNet normalization per channel: (pixel/255 − mean[channel]) / std[channel].

## What exists vs. what does not

**Implemented:** shared face-cache pipeline, pilot manifest code, spatial model/trainer, FFT and frequency CNN modules, BiLSTM, SFT fusion model/trainer, strict fusion inference, Streamlit upload and static evaluation pages, 29 test functions in the tracked tests.

**Not implemented or not verified:** standalone frequency-only and temporal-only training/evaluation, matched spatial+frequency ablation, validation threshold sweep output, saved evaluation histories/predictions/checkpoints in Git, unseen-manipulation/cross-dataset generalization test, Integrated Gradients/Grad-CAM, continual learning, production calibration.

## Important files

- <code>scripts/build_manifest.py</code>: full metadata CSV to source-grouped manifest; inferred grouping.
- <code>scripts/create_pilot_manifest.py</code>: group-safe pilot sampling, summary JSON.
- <code>src/deepfake_detection/data/prepare_faces.py</code>: frame sampling, RetinaFace detection/alignment, crop cache.
- <code>src/deepfake_detection/data/shared_dataset.py</code>: authoritative common crop loader/collator.
- <code>src/deepfake_detection/models/spatial_cnn.py</code>: ResNet-18 spatial encoder.
- <code>src/deepfake_detection/models/frequency.py</code>, <code>frequency_cnn.py</code>: FFT and frequency features.
- <code>src/deepfake_detection/models/temporal.py</code>: mask-aware BiLSTM.
- <code>src/deepfake_detection/models/fusion.py</code>: 640-D frame fusion and video classifier.
- <code>src/deepfake_detection/train_spatial.py</code>, <code>train_fusion.py</code>: model fitting and evaluation.
- <code>src/deepfake_detection/inference.py</code>, <code>app.py</code>: upload-time inference and UI.
- <code>tests/</code>: synthetic data, shapes, masking, manifest, preprocessing, inference contracts.

## 50 likely viva questions with short speaking answers

1. **What does the project do?** It classifies a face-containing video as REAL or FAKE using spatial, frequency, and temporal evidence.
2. **What is the input and output?** Input is an MP4/MOV/AVI video; output is a video-level fake score and a threshold-based label.
3. **What is a deepfake?** A media item where a person's face or speech has been synthesized or manipulated with generative methods.
4. **Why detect deepfakes?** To help flag manipulated media that could mislead viewers; a model score still needs human/contextual review.
5. **What are the three feature branches?** ResNet spatial appearance, FFT frequency patterns, and a BiLSTM over ordered frame features.
6. **Does the model use cross-attention?** No. The code concatenates spatial and frequency vectors, then uses a BiLSTM and MLP.
7. **Which dataset is described?** FaceForensics++ C23 from Kaggle; the repository reports a balanced 2,000-video pilot.
8. **What do labels 0 and 1 mean?** 0 means REAL/original and 1 means FAKE/manipulated.
9. **How is the split made?** Whole source groups are assigned to train, validation, or test, approximately 70/15/15.
10. **Is the source split proven leakage-free?** No. The code isolates inferred source IDs, but the filename-based source mapping still needs verification.
11. **Why use a manifest?** It keeps paths, labels, source groups, manipulation categories, and splits in one reproducible table.
12. **Why use a pilot?** A smaller balanced subset reduces compute and allows an end-to-end workflow check.
13. **How many frames are sampled?** Up to ten uniformly spaced frames; short videos contribute fewer distinct frames.
14. **What does FPS mean?** Frames per second, the video playback rate; it helps map frame indices to timestamps.
15. **Why not process every frame?** It costs more compute and often adds redundant frames; uniform sampling is a practical compromise.
16. **What does RetinaFace do?** It detects faces and returns facial landmarks used to align a face crop.
17. **Which five landmarks are used?** Two eye points, the nose, and two mouth corners.
18. **What is face alignment?** A geometric transform that places detected landmarks near consistent target coordinates.
19. **What is the 0.90 threshold?** A detector confidence cutoff, not the classifier's fake-decision threshold.
20. **What happens when a face is missing?** The frame is recorded as failed; videos with no successful crops are excluded rather than guessed from full frames.
21. **What does 224×224×3 mean?** Height 224 pixels, width 224 pixels, and three RGB color channels.
22. **What is a tensor?** A multidimensional numeric array used by PyTorch to hold pixels, features, and model weights.
23. **Why keep raw and normalized views?** FFT gets raw [0,1] RGB; ResNet gets the same RGB crop normalized for ImageNet-pretrained weights.
24. **What is normalization?** Rescaling values to a useful distribution; here each RGB channel is centered and scaled by ImageNet mean/std.
25. **What is a CNN?** A neural network that learns local image patterns with shared convolution filters.
26. **What is a kernel?** A small learned weight matrix that moves across an image to produce a feature map.
27. **What is a feature map?** The activation grid indicating where a learned visual pattern appears.
28. **What is ReLU?** The activation max(0,x), which adds nonlinearity and keeps positive responses.
29. **Why ResNet-18?** It is a compact residual CNN with pretrained weights and a 512-D pooled feature for each frame.
30. **What is a residual connection?** A shortcut that adds a block's input to its transformed output, helping train deeper networks.
31. **What does transfer learning mean?** Reusing weights learned on another dataset, then adapting the model to the new task.
32. **What is frozen in the spatial baseline?** The ResNet backbone is frozen by default; the new binary head trains. Optional layer4 fine-tuning is supported.
33. **What does the spatial model output?** A 512-D feature per frame, or two class logits per frame through its baseline head.
34. **What is an FFT?** A fast algorithm for expressing a signal as a combination of spatial frequencies.
35. **What is the project's FFT representation?** Centered log magnitude: log(1+absolute value of the 2-D FFT), per RGB channel.
36. **Does FFT itself learn weights?** No. FFT is a fixed transform; the following convolutional frequency network is learned.
37. **What is the frequency feature size?** 128 values per frame from the FrequencyCNN projection.
38. **What is temporal information?** The order and changes in frame features across a video.
39. **Which temporal model is implemented?** A two-layer bidirectional LSTM with hidden size 256 per direction.
40. **Why use lengths and a padding mask?** Videos have different numbers of valid face crops; lengths prevent padded frames from influencing recurrence.
41. **What does True mean in the padding mask?** It marks a padded time step; valid crops must come first and padding follow them.
42. **How many features enter the BiLSTM per frame?** 640: 512 spatial plus 128 frequency.
43. **How is the final prediction made?** The temporal video vector passes through 512→128→2 layers, then softmax gives class scores.
44. **What is a logit?** An unnormalized class score; softmax converts logits into values that sum to one.
45. **What optimizer is in the fusion trainer?** AdamW, with a default learning rate of 1e-4.
46. **What is an epoch?** One full pass over the training dataset.
47. **How is the best checkpoint selected?** Lowest validation loss; test metrics are computed after restoring that checkpoint.
48. **What is precision?** TP/(TP+FP), the share of predicted fakes that are actually fake.
49. **What is recall?** TP/(TP+FN), the share of actual fakes that are detected.
50. **Can we claim unseen-manipulation generalization?** Not yet. The repository lacks a held-out manipulation experiment; its current split is source-group-based, not manipulation-held-out.
