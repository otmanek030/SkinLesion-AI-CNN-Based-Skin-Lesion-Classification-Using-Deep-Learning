---
title: SkinLesion AI
subtitle: CNN-based skin lesion classification using deep learning
kind: Academic mini-project report
date: December 2026
students:
supervisor:
programme:
institution:
---

## Abstract

Skin cancer is first assessed by eye, and a smartphone photograph is the easiest image to obtain outside a clinic. This mini-project studies how well convolutional neural networks (CNNs) classify such photographs when only a small public dataset is available. Two models assign one clinical image to one of the six lesion categories of PAD-UFES-20 (2,298 images, 1,373 patients): a custom CNN trained from scratch, which serves as the baseline, and MobileNetV2, pretrained on ImageNet and then fine-tuned. The data were split by patient, so no patient or lesion is shared between the training, validation and test sets.

On 358 test images from 197 patients, MobileNetV2 reached an accuracy of 0.665 and a macro F1-score of 0.583, against 0.534 and 0.385 for the custom CNN. Transfer learning was better on every class. It was still not good enough on two of the three cancers: MobileNetV2 recognised only 3 of 7 melanomas and 9 of 35 squamous cell carcinomas, and the custom CNN recognised 1 and 0. The dataset is small and imbalanced, and the evaluation rests on a single split, which limits what can be concluded.

**Keywords:** skin lesion classification, convolutional neural network, transfer learning, MobileNetV2, PAD-UFES-20, class imbalance, data leakage.

> **Educational prototype, not a diagnostic tool.** The models described in this report were trained for a student project on a small public dataset. In the test set, the better model missed more than half of the melanomas and about three quarters of the squamous cell carcinomas. Its predictions must not be used to diagnose, treat or rule out any condition. Anyone who is worried about a skin lesion should see a dermatologist.

[[contents]]

## 1. Introduction

Skin cancer is a frequent disease. For 2024, the International Agency for Research on Cancer estimates 337,969 new cases of melanoma and 58,398 deaths worldwide [1], and 1,138,314 new cases and 58,721 deaths for non-melanoma skin cancer [2]. Diagnosis starts with the eye: a clinician first examines the lesion, and dermoscopy, a biopsy and a histopathological examination may follow [3].

Because this first step is visual, it is a natural candidate for image classification. Convolutional neural networks learn visual features directly from labelled images. In 2017, Esteva et al. trained a CNN on 129,450 clinical images and reported performance on par with 21 board-certified dermatologists on two binary tasks [3]. That result rests on a very large collection. A student project works under other conditions: a few thousand images, taken with ordinary smartphones. Melanoma is the rarest class among them, although it causes about as many deaths as non-melanoma skin cancer from far fewer cases.

This report presents a complete project under these conditions, from the choice of the dataset to a small web application. Two models are compared: a custom CNN trained from scratch and MobileNetV2 adapted by transfer learning. The evaluation protocol and the errors receive as much attention as the scores, because a good average can hide a failure on exactly the classes that matter most.

Sections 2 and 3 define the problem and the objectives, and Section 4 reviews related work. Sections 5 to 8 describe the dataset, the method, the two architectures and the experiments. Section 9 gives the results and Section 10 presents the web application. Sections 11 to 13 discuss the results, state the limitations and conclude.

## 2. Problem statement

The task is the classification of a single image into six classes. Given one RGB photograph of a skin lesion, the model returns a probability for each PAD-UFES-20 category: actinic keratosis (ACK), basal cell carcinoma (BCC), melanoma (MEL), melanocytic nevus (NEV), squamous cell carcinoma (SCC) and seborrheic keratosis (SEK). BCC, MEL and SCC are skin cancers; the other three are not [4], although actinic keratosis is a recognised precursor of SCC [5]. The category with the highest probability is the prediction.

Three properties of the data make this task difficult.

1. **Few images and strong imbalance.** The dataset holds 845 images of BCC but only 52 of melanoma, a ratio of about 16 to 1. A model can reach a fair accuracy while ignoring the rare classes.
2. **Images that are not independent.** Many patients contributed several images. If images of one patient reach both the training and the test set, the test score is too optimistic. This is a known form of data leakage [6].
3. **Uncontrolled acquisition.** The photographs come from different smartphones and vary in resolution, size and lighting [4].

The project addresses three research questions.

- **RQ1.** On this small dataset, does transfer learning from ImageNet give better results than a CNN trained from scratch?
- **RQ2.** How well is each category recognised, especially the three malignant ones?
- **RQ3.** What limits the performance, and what would be needed to go beyond a prototype?

## 3. Objectives

The general objective is to design, train and evaluate a CNN-based system that classifies smartphone photographs of skin lesions, and to document both its performance and its limits. The specific objectives are:

1. select one public dataset whose source, licence and content are verified;
2. build a reproducible preprocessing pipeline and a split without patient-level or lesion-level leakage;
3. design and train a custom CNN as a baseline;
4. adapt and fine-tune MobileNetV2, and compare it with the baseline on the same test images;
5. evaluate both models with accuracy, precision, recall, macro F1-score, per-class metrics and confusion matrices;
6. analyse the effect of class imbalance and state the limitations;
7. make the models usable in a small web application that shows a clear medical disclaimer.

Combining several datasets, using clinical patient data as model input, segmenting lesions and validating the system clinically are outside the scope of this project.

## 4. Related work

### 4.1 CNNs for skin lesion images

Esteva et al. [3] started from a network pretrained on general object recognition and fine-tuned it on 129,450 clinical images covering 2,032 diseases. The same idea, transfer learning, is used in this project at a much smaller scale. Public datasets make the topic accessible to small teams. HAM10000 [7] contains 10,015 dermoscopic images in seven classes, collected in Vienna and in Queensland. Dermoscopic images are taken through a dedicated optical instrument, so a model trained on them cannot be assumed to work on ordinary photographs. Performance can also drop for other reasons: Daneshjou et al. [8] tested dermatology models on a set of images with diverse skin tones and found that they performed substantially worse on dark skin and on uncommon diseases.

### 4.2 Smartphone images and patient data

Pacheco and Krohling [9] are the closest reference for this project. They collected 1,612 smartphone images in the same six categories and compared six CNN architectures with five-fold cross-validation. With images only, the balanced accuracy lay between 0.628 and 0.663, with an average of 0.650. Adding clinical features of the patient raised the average to 0.718. Ou et al. [10] used the full PAD-UFES-20 dataset, also with five-fold cross-validation. Their image-only baseline reached an accuracy of 0.616 and a balanced accuracy of 0.651, and their model that fuses images with patient data reached 0.768 and 0.775. They note that SCC is often mistaken for BCC.

Krohling et al. [11] simplified the task to cancer against non-cancer for a smartphone application. Using images and clinical information, they report a balanced accuracy of 85% and a recall of 96%. A systematic review by Höhn et al. [12] covers eleven studies that combine patient data with CNNs; all of them report some improvement over images alone.

### 4.3 Transfer learning and MobileNetV2

Transfer learning reuses the weights of a network trained on a large dataset and adapts them to a new task. MobileNetV2 [13] is a compact CNN designed for mobile devices. It is built from inverted residual blocks: thin layers are linked by shortcut connections, and inexpensive depthwise convolutions do the filtering in between. Its small size suits both a small dataset and an application that must run without a GPU. The Keras guide [14] recommends training the new classification layers first while the pretrained base is frozen, then fine-tuning with a low learning rate while the batch normalisation layers stay in inference mode. This project follows that procedure.

### 4.4 Class imbalance and data leakage

Buda et al. [15] showed that class imbalance harms CNN classifiers and that oversampling the rare classes was the most effective remedy in nearly all the cases they tested. Kapoor and Narayanan [6] surveyed data leakage in studies that use machine learning. They found it in 17 fields, affecting 294 papers, and list training and test samples taken from the same people among its forms.

### 4.5 Position of this project

Table 1 summarises the studies closest to this work. This project does not propose a new method. Its contribution is a controlled comparison of training from scratch and transfer learning, with a split by patient and an explicit analysis of the failures.

**Table 1.** Related studies and this project. The values are not directly comparable, because the images, the classes and the evaluation protocols differ. Those of Pacheco and Krohling are averages over six CNNs.

| Study | Images | Task | Input | Balanced accuracy |
|---|---|---|---|---|
| Pacheco and Krohling [9] | 1,612 smartphone | Six classes | Image | 0.650 |
| Pacheco and Krohling [9] | 1,612 smartphone | Six classes | Image and patient data | 0.718 |
| Ou et al. [10] | PAD-UFES-20 | Six classes | Image | 0.651 |
| Ou et al. [10] | PAD-UFES-20 | Six classes | Image and patient data | 0.775 |
| Krohling et al. [11] | Based on PAD-UFES-20 | Cancer or not | Image and patient data | 0.85 |
| This project | PAD-UFES-20 | Six classes | Image | 0.574 (MobileNetV2) |

## 5. Dataset

### 5.1 Choice of the dataset

Three public datasets were compared before any code was written (Table 2). PAD-UFES-20 was selected for four reasons. Its smartphone photographs match what a user of the application would upload. It provides a patient identifier, which allows the strictest split. Its licence is the most permissive of the three. Its size remains manageable for a student project.

**Table 2.** Public datasets considered for the project.

| | PAD-UFES-20 [4, 16] | HAM10000 [7] | ISIC 2019, training set [17] |
|---|---|---|---|
| Images | 2,298 | 10,015 | 25,331 |
| Image type | Smartphone photographs | Dermoscopic images | Dermoscopic images |
| Classes | 6 | 7 | 8 |
| Identifiers | Patient and lesion | Lesion | Lesion |
| Licence | CC BY 4.0 | CC BY-NC [17] | CC BY-NC |

The datasets were not combined. The images are acquired differently, and the labels do not match: for example, ISIC 2019 places seborrheic keratosis in a broader class of benign keratoses [17], while PAD-UFES-20 treats it as a class of its own.

### 5.2 Source, licence and content

PAD-UFES-20 is published on Mendeley Data (DOI [10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1), version 1, 7 July 2020) under the Creative Commons Attribution 4.0 licence (CC BY 4.0) [16]. A peer-reviewed data paper describes it [4]. The images were collected in 2018 and 2019 by the Dermatological and Surgical Assistance Program (PAD) of the Federal University of Espírito Santo (UFES) in Brazil, with various smartphones. The authors report the approval of the university's ethics committee and the consent of the patients.

According to the data paper, the dataset contains 2,298 images of 1,641 lesions from 1,373 patients. Bowen's disease, which is SCC in situ, is grouped with SCC. A metadata file gives the patient, lesion and image identifiers, the diagnosis, whether it was confirmed by biopsy, and clinical features such as age and body region. This project uses only the identifiers and the diagnosis.

### 5.3 Class distribution

Table 3 and Figure 1 show a strong imbalance. BCC and ACK together make up 68.5% of the images, and melanoma only 2.3%. The quality of the labels also differs between classes. All images of the three cancers are confirmed by biopsy, but most ACK, NEV and SEK labels rest on the clinical consensus of dermatologists [4].

**Table 3.** Content of PAD-UFES-20 [4].

| Code | Category | Type | Images | Share | Confirmed by biopsy |
|---|---|---|---:|---:|---:|
| BCC | Basal cell carcinoma | Malignant | 845 | 36.8% | 100% |
| ACK | Actinic keratosis | Not malignant | 730 | 31.8% | 24.4% |
| NEV | Melanocytic nevus | Not malignant | 244 | 10.6% | 24.6% |
| SEK | Seborrheic keratosis | Not malignant | 235 | 10.2% | 6.4% |
| SCC | Squamous cell carcinoma | Malignant | 192 | 8.4% | 100% |
| MEL | Melanoma | Malignant | 52 | 2.3% | 100% |
| **Total** | | | **2,298** | **100%** | **58.4%** |

![Horizontal bar chart of the number of images per class: BCC 845, ACK 730, NEV 244, SEK 235, SCC 192, MEL 52](figures/class_distribution.svg)

**Figure 1.** Number of images per class in the copy of PAD-UFES-20 used in this project.

Figure 2 shows two photographs of each class. In these examples, BCC, SCC and ACK are reddish or scaly, while melanoma, nevus and seborrheic keratosis are brown or black. A cancer can therefore look much like a lesion that is not malignant. Lighting and distance also vary, and some photographs contain pen marks.

![Twelve photographs of skin lesions, two for each of the classes BCC, SCC, MEL, ACK, NEV and SEK](figures/sample_images.svg)

**Figure 2.** Two photographs of each class. Images from PAD-UFES-20 (copy in the ISIC Archive [18], Federal University of Espírito Santo, CC BY), resized.

### 5.4 Verification of the downloaded copy

The download script compares each file with the SHA-256 hash published by Mendeley Data. The pipeline then compares the content with the data paper. In the run reported here, everything matched: 2,298 images, 1,373 patients, 1,641 lesion identifiers and the six class counts.

This check revealed a detail that matters for the split. Lesion identifiers are reused across patients: there are 1,641 distinct identifiers but 1,891 distinct pairs of patient and lesion. The copy of the dataset in the ISIC Archive also counts 1,891 lesions [18]. The pair is therefore used to identify a lesion everywhere in this project. A patient has 1.7 images on average and 10 at most, and 829 of the 1,373 patients have a single image.

## 6. Methodology

### 6.1 Overview

Figure 3 shows the processing pipeline. The training set is used to fit the models, the validation set to select them, and the test set only to measure the final performance.

![Flow chart: dataset, verification, preprocessing and patient-level split, then training, validation and test sets leading to training, model selection and final evaluation, and the saved model used by the web prototype](figures/pipeline.svg)

**Figure 3.** Processing pipeline, from the dataset to the web prototype.

### 6.2 Image preprocessing

A single function prepares every image, both for training and in the web application. It performs four steps:

1. apply the EXIF orientation tag, because phone pictures are often stored rotated;
2. convert the image to RGB;
3. pad it to a square with black borders, so that the lesion is not stretched;
4. resize it to 224 × 224 pixels with bicubic interpolation.

Pixel values are normalised inside each model, by a rescaling layer: to [0, 1] for the custom CNN and to [−1, 1] for MobileNetV2, the range its pretrained weights expect. The normalisation is saved with the model, so training and inference cannot use different scales. No hair removal, colour correction or cropping was applied.

### 6.3 Leakage-safe split

The data are split by patient and not by image. All images of a patient go to the same subset, so the test set measures performance on new patients. The split uses the `StratifiedGroupKFold` method of scikit-learn [19], which keeps groups intact and preserves the class proportions as far as this constraint allows. One fold out of seven forms the test set. One fold out of six of the remaining data forms the validation set. The random seed is fixed at 42. Table 4 gives the result, which corresponds to 71%, 13% and 16% of the images.

The code stops with an error if a patient or a lesion appears in two subsets. The check was repeated on the saved split files for this report: the subsets share no patient, no lesion and no image. The stratification is only approximate, because whole patients are moved. SCC represents 5.2% of the validation images but 9.8% of the test images. The test set contains only 7 melanoma images, which come from 5 patients.

**Table 4.** Patient-level split and weight of each class in the training loss (Section 6.5).

| | Training | Validation | Test | Total | Loss weight |
|---|---:|---:|---:|---:|---:|
| ACK | 530 | 100 | 100 | 730 | 0.78 |
| BCC | 584 | 117 | 144 | 845 | 0.74 |
| MEL | 36 | 9 | 7 | 52 | 2.98 |
| NEV | 167 | 38 | 39 | 244 | 1.39 |
| SCC | 141 | 16 | 35 | 192 | 1.51 |
| SEK | 174 | 28 | 33 | 235 | 1.36 |
| **Images** | **1,632** | **308** | **358** | **2,298** | |
| Patients | 978 | 198 | 197 | 1,373 | |
| Lesions | 1,336 | 269 | 286 | 1,891 | |

### 6.4 Data augmentation

Random transformations are applied to the training images only, and they change at every epoch:

- horizontal and vertical flips, and rotations of up to 36° in either direction, because a lesion has no natural orientation;
- zoom of up to 10% and translation of up to 5%, because the framing varies between photographs;
- brightness and contrast changes of up to 10%, because the lighting varies.

The hue is never changed, because colour carries diagnostic information. Validation and test images are not augmented. Figure 4 shows the effect on one photograph.

![One prepared photograph of a nevus, followed by five versions that are rotated, flipped, zoomed, shifted and changed in brightness](figures/augmentation_example.svg)

**Figure 4.** One prepared photograph and five random versions made by the training code. The black areas lie outside the original picture. Image from PAD-UFES-20 [18], CC BY, modified.

### 6.5 Class imbalance

Class weights make errors on rare classes more costly during training. The weight of class c is proportional to √(N / (K · n<sub>c</sub>)), where N is the number of training images, K = 6 the number of classes and n<sub>c</sub> the number of training images of class c. The weights are then scaled so that their average over the training images is 1 (last column of Table 4). Without the square root, a melanoma image would weigh about 16 times as much as a BCC image; with it, the ratio is about 4. The full weighting was used in the first run, which trained poorly (Section 8.2).

### 6.6 Training procedure

Both models minimise the weighted categorical cross-entropy with the Adam optimiser [20] and batches of 32 images. After each epoch, the macro F1-score is measured on the validation set. It controls three mechanisms: the learning rate is halved after 5 epochs without improvement, training stops after 15 epochs without improvement, and the weights with the best score are the ones that are saved.

### 6.7 Evaluation metrics

Table 5 defines the metrics. For one class, TP, FP and FN are the numbers of true positives, false positives and false negatives. The macro F1-score is the main metric, because it counts melanoma as much as BCC.

**Table 5.** Evaluation metrics.

| Metric | Definition | Question it answers |
|---|---|---|
| Accuracy | Correct predictions / all predictions | How often is the model right? |
| Precision | TP / (TP + FP) | When the model names this class, is it right? |
| Recall | TP / (TP + FN) | How many images of this class are found? |
| F1-score | 2 · precision · recall / (precision + recall) | Balance between precision and recall |
| Macro F1 | Mean of the six F1-scores | Quality when all classes count equally |
| Weighted F1 | Mean of the F1-scores, weighted by class size | Quality when all images count equally |
| Balanced accuracy | Mean of the six recalls | Average chance of finding each class |

Several classes have few test images, so each recall is given with a 95% Wilson interval, which is recommended for small samples [21]. For the overall metrics, 95% intervals come from 2,000 bootstrap resamples of the 197 test patients. Resampling patients instead of images takes into account that images of one patient are related. These intervals reflect the choice of the test patients, not the variation between training runs.

## 7. Model architectures

### 7.1 Custom CNN

The baseline is a classical CNN with four convolutional blocks (Figure 5 and Table 6). A convolution slides small learned filters over the image and records where each pattern appears. Each block applies two 3 × 3 convolutions, each followed by batch normalisation [22], which stabilises training, and a ReLU activation, which replaces negative values with zero. The block ends with a 2 × 2 max pooling, which keeps the strongest response in each small square. The spatial size is halved and the number of channels doubled from one block to the next, so deeper blocks see a larger part of the image and combine simple patterns into complex ones.

Global average pooling then keeps a single average value per channel. It replaces the usual flattening step and keeps the number of parameters low, which matters with only 1,632 training images. A dense layer combines these values, and the softmax layer turns the six outputs into probabilities that sum to 1. Two techniques limit overfitting: dropout [23], which switches off random units during training, and an L2 penalty on the weights.

![Diagram of the custom CNN: input 224 by 224 by 3, four convolutional blocks with 32, 64, 128 and 256 channels, global average pooling, a dense layer of 128 units and a softmax layer of 6 units](figures/custom_cnn_architecture.svg)

**Figure 5.** Architecture of the custom CNN. The sizes are those at the output of each stage; the drawing is not to scale.

**Table 6.** Layers of the custom CNN.

| Stage | Content | Output size | Parameters |
|---|---|---|---:|
| Input | Rescaling to [0, 1] | 224 × 224 × 3 | 0 |
| Block 1 | 2 convolutions, 32 filters | 112 × 112 × 32 | 10,336 |
| Block 2 | 2 convolutions, 64 filters | 56 × 56 × 64 | 55,808 |
| Block 3 | 2 convolutions, 128 filters | 28 × 28 × 128 | 222,208 |
| Block 4 | 2 convolutions, 256 filters | 14 × 14 × 256 | 886,784 |
| Pooling | Global average pooling, dropout 0.30 | 256 | 0 |
| Dense | 128 units, ReLU, dropout 0.15 | 128 | 32,896 |
| Output | 6 units, softmax | 6 | 774 |
| **Total** | | | **1,208,806** |

### 7.2 MobileNetV2 with transfer learning

The second model keeps the convolutional base of MobileNetV2 [13] with its ImageNet weights and replaces the original classifier with a new head: global average pooling, dropout and a softmax layer with six outputs. The complete model has 2,265,670 parameters. Training takes place in two stages (Figure 6).

![Diagram of MobileNetV2 transfer learning: base layers 0 to 99 stay frozen, base layers 100 to 153 are fine-tuned in stage 2, and the new classification head is trained in both stages](figures/mobilenetv2_architecture.svg)

**Figure 6.** MobileNetV2, with the parts trained in each stage. The batch normalisation layers of the base stay frozen.

In stage 1 the base is frozen, and only the 7,686 parameters of the new head are trained. This prevents the large initial errors of the head from destroying the pretrained features [14]. In stage 2 the layers of the base from index 100 onwards are unfrozen, except for the batch normalisation layers, and trained with a learning rate ten times lower. The number of trainable parameters rises to 1,847,302.

## 8. Experiments

### 8.1 Environment

The models were trained on 22 December 2026 on Google Colab with one GPU, using Python 3.13.18, TensorFlow 2.22.0 and Keras 3.15.1. The code is commit `ab4f848` of the project repository. The model of the GPU was not recorded.

### 8.2 Earlier runs

The final configuration is the result of a revision. In the first complete run, the models were selected on the validation loss, with stronger class weights. The custom CNN stopped after 9 epochs, the weights of its very first epoch were kept, and the resulting model predicted BCC for every test image. The selection criterion was the most likely cause. The training loss is weighted but the validation loss is not, so the validation loss penalises a model that starts to predict the rare classes. The procedure was then changed to select on the validation macro F1, with softer class weights, lighter augmentation, longer training and a higher learning rate for fine-tuning. These settings changed together, so their individual effects are not known.

All results in this report come from the last run made with the revised procedure. The test results of earlier runs were already known at that point, so the test set is no longer strictly unseen. Section 12 returns to this limitation.

### 8.3 Final configuration

Table 7 gives the settings of both models in the final run and the course of the training. The batch size, the stopping rule and the selection criterion are the same for both (Section 6.6).

**Table 7.** Training configuration and outcome of the training. Epochs are counted from 1.

| Setting | Custom CNN | MobileNetV2 |
|---|---|---|
| Initial weights | Random | ImageNet |
| Trainable parameters | 1,206,886 | 7,686, then 1,847,302 |
| Maximum number of epochs | 100 | 15, then 40 |
| Initial learning rate | 10<sup>−3</sup> | 10<sup>−3</sup>, then 10<sup>−4</sup> |
| Dropout | 0.30 and 0.15 | 0.30 |
| L2 penalty | 5 × 10<sup>−5</sup> | None |
| Epochs run | 60 | 15, then 36 |
| Selected epoch | 45 | 36 (epoch 21 of stage 2) |

## 9. Results

### 9.1 Learning curves

The custom CNN (Figure 7) trained for 60 epochs. Its validation macro F1 rose slowly and peaked at 0.371, when the training value was 0.433. The two curves stay close to each other and both remain low, so the network underfits: it does not even learn the training images well.

![Three line charts of loss, accuracy and macro F1 per epoch for the custom CNN, for the training and validation sets](figures/custom_cnn_history.png)

**Figure 7.** Learning curves of the custom CNN. In Figures 7 and 8 the epochs are counted from 0.

MobileNetV2 (Figure 8) behaves differently. With the base frozen, the head reached a validation macro F1 of 0.482. The sudden drop at epoch 15 marks the start of fine-tuning, which then raised the score to 0.643. This network overfits. At the selected epoch, the training macro F1 was 0.902, and the validation loss rose from 0.888 at its lowest point to 1.311 at the end while the training loss kept falling.

![Three line charts of loss, accuracy and macro F1 per epoch for MobileNetV2, for the training and validation sets](figures/mobilenetv2_history.png)

**Figure 8.** Learning curves of MobileNetV2. Fine-tuning starts at epoch 15.

### 9.2 Overall performance

MobileNetV2 is better on every overall metric (Table 8), and none of the intervals of the differences contains zero. For comparison, a classifier that always answers BCC would reach an accuracy of 0.402 on this test set.

**Table 8.** Results on the 358 test images, with 95% bootstrap intervals in brackets. The differences are computed before rounding.

| Metric | Custom CNN | MobileNetV2 | Difference |
|---|---:|---:|---:|
| Accuracy | 0.534 (0.473 to 0.598) | **0.665** (0.603 to 0.727) | 0.131 (0.068 to 0.191) |
| Balanced accuracy | 0.425 (0.361 to 0.487) | **0.574** (0.476 to 0.672) | 0.148 (0.069 to 0.235) |
| Macro F1 | 0.385 (0.319 to 0.445) | **0.583** (0.473 to 0.664) | 0.198 (0.110 to 0.273) |
| Weighted F1 | 0.509 (0.445 to 0.578) | **0.655** (0.590 to 0.719) | 0.146 (0.083 to 0.202) |

### 9.3 Performance per class

The averages hide large differences between classes (Table 9 and Figure 9). MobileNetV2 recognises 83% of the BCC images and 74% of the nevi, but only 43% of the melanomas (3 of 7) and 26% of the SCC images (9 of 35). The custom CNN recognises 1 melanoma and no SCC at all.

**Table 9.** Precision, recall and F1-score per class on the test set.

<table>
<thead>
<tr><th rowspan="2">Class</th><th rowspan="2" align="right">Test images</th><th colspan="3" align="center">Custom CNN</th><th colspan="3" align="center">MobileNetV2</th></tr>
<tr><th align="right">Precision</th><th align="right">Recall</th><th align="right">F1</th><th align="right">Precision</th><th align="right">Recall</th><th align="right">F1</th></tr>
</thead>
<tbody>
<tr><td>ACK</td><td align="right">100</td><td align="right">0.55</td><td align="right">0.46</td><td align="right">0.50</td><td align="right">0.78</td><td align="right">0.58</td><td align="right">0.67</td></tr>
<tr><td>BCC</td><td align="right">144</td><td align="right">0.64</td><td align="right">0.68</td><td align="right">0.66</td><td align="right">0.68</td><td align="right">0.83</td><td align="right">0.74</td></tr>
<tr><td>MEL</td><td align="right">7</td><td align="right">0.20</td><td align="right">0.14</td><td align="right">0.17</td><td align="right">0.60</td><td align="right">0.43</td><td align="right">0.50</td></tr>
<tr><td>NEV</td><td align="right">39</td><td align="right">0.44</td><td align="right">0.69</td><td align="right">0.54</td><td align="right">0.66</td><td align="right">0.74</td><td align="right">0.70</td></tr>
<tr><td>SCC</td><td align="right">35</td><td align="right">0.00</td><td align="right">0.00</td><td align="right">0.00</td><td align="right">0.41</td><td align="right">0.26</td><td align="right">0.32</td></tr>
<tr><td>SEK</td><td align="right">33</td><td align="right">0.36</td><td align="right">0.58</td><td align="right">0.44</td><td align="right">0.54</td><td align="right">0.61</td><td align="right">0.57</td></tr>
</tbody>
</table>

![Dot plot of recall per class for both models with 95 percent intervals. MobileNetV2: BCC 119 of 144, MEL 3 of 7, SCC 9 of 35, ACK 58 of 100, NEV 29 of 39, SEK 20 of 33](figures/recall_intervals.svg)

**Figure 9.** Recall per class with 95% Wilson intervals. The interval for melanoma is very wide because the test set has only 7 melanoma images.

### 9.4 Confusion matrices

The confusion matrix of the custom CNN (Figure 10) shows that it assigned 25 of the 35 SCC images to BCC and 9 to ACK. It used the SCC label only three times, never correctly.

![Confusion matrices of the custom CNN on the test set, as counts and normalised by true class](figures/custom_cnn_test_confusion_matrix.png)

**Figure 10.** Confusion matrices of the custom CNN on the test set: counts (left) and proportions of each true class (right).

MobileNetV2 (Figure 11) makes fewer errors, but of the same kind. Most of them occur between ACK, BCC and SCC: 31 of the 100 ACK images and 20 of the 35 SCC images are labelled BCC. The model answers BCC for 176 images, although the test set contains 144. The other visible confusion is between NEV and SEK, with 7 errors in each direction. In total, 97 of the 120 errors stay inside one of two groups of classes: 78 among ACK, BCC and SCC, and 19 among MEL, NEV and SEK.

![Confusion matrices of MobileNetV2 on the test set, as counts and normalised by true class](figures/mobilenetv2_test_confusion_matrix.png)

**Figure 11.** Confusion matrices of MobileNetV2 on the test set: counts (left) and proportions of each true class (right).

### 9.5 Malignant and non-malignant lesions

Calling an SCC a BCC still points to a cancer, but calling a melanoma a nevus does not. Table 10 therefore groups the classes into malignant (BCC, MEL, SCC) and not malignant (ACK, NEV, SEK). Sensitivity is the recall of the malignant group and specificity the recall of the other group.

**Table 10.** Predictions regrouped into malignant and not malignant, with 95% Wilson intervals.

| | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Sensitivity (malignant) | 129 of 186, 0.694 (0.624 to 0.755) | 160 of 186, 0.860 (0.803 to 0.903) |
| Specificity (not malignant) | 141 of 172, 0.820 (0.756 to 0.870) | 129 of 172, 0.750 (0.680 to 0.809) |

MobileNetV2 finds more of the cancers, at the price of more false alarms. It still labels 26 of the 186 malignant images as non-malignant: 17 BCC, 6 SCC and 3 melanomas.

### 9.6 Confidence of the predictions

The probabilities of MobileNetV2 are too high. Its average confidence is 0.835, while its accuracy is 0.665. It gives a confidence of at least 0.90 to 173 images, and 30 of these predictions (17%) are wrong. The melanoma images in Table 11 illustrate the risk: three of the four errors are benign labels given with a confidence of 0.99.

**Table 11.** The seven melanoma test images as classified by MobileNetV2. Each patient has one melanoma.

| Image | Prediction | Confidence | Probability of melanoma |
|---|---|---:|---:|
| Patient A, image 1 | Melanoma (correct) | 0.92 | 0.917 |
| Patient A, image 2 | Melanoma (correct) | 0.71 | 0.713 |
| Patient B | Melanoma (correct) | 0.94 | 0.938 |
| Patient C | Melanocytic nevus | 0.99 | 0.007 |
| Patient D, image 1 | Seborrheic keratosis | 0.99 | 0.003 |
| Patient D, image 2 | Basal cell carcinoma | 0.57 | 0.000 |
| Patient E | Seborrheic keratosis | 0.99 | 0.004 |

## 10. Web application

A small Streamlit application demonstrates the models (Figure 12). The user chooses a model, uploads a photograph, checks the preview and starts the analysis. The application then shows the most probable class, with a warning if that class is malignant, and the probabilities of all six classes (Figure 13). It prepares the image with the same function as in training. Files that are empty, unreadable, larger than 10 MB, of another type than JPG or PNG, or smaller than 64 pixels on one side are rejected with an explanation.

![Start page of the web application, with the choice of the model and the list of classes on the left, the disclaimer at the top and the upload field below](figures/app_start_page.png)

**Figure 12.** Start page of the web application. "200MB per file" is Streamlit's default label; the real limit is 10 MB.

![Result page: the uploaded photograph on the left; on the right the top class BCC with a confidence of 92.4%, a warning that this is not a diagnosis, and a bar chart of the six probabilities](figures/app_result_page.png)

**Figure 13.** Analysis of a photograph of a basal cell carcinoma by MobileNetV2. It may be a training image, so this example shows the interface and not the performance. Image from PAD-UFES-20 [18], CC BY.

A disclaimer is shown at the top of the page and again below the results. It states that the application is an experimental prototype, that its predictions can be wrong and that they must not be used for medical decisions. The application was tested with synthetic files: both models of this run return six probabilities that sum to 1, and invalid files are rejected.

## 11. Discussion

### 11.1 Transfer learning or training from scratch (RQ1)

Transfer learning is clearly the better choice here. MobileNetV2 has a higher precision, recall and F1-score than the custom CNN on every class, and its macro F1 is higher by 0.198. The learning curves suggest an explanation. The custom CNN has to learn basic visual features from 1,632 images and does not succeed, even on the training data. MobileNetV2 already has general features and only needs to adapt them. Its weakness is the opposite one: it has enough capacity to memorise the training images, and its progress on new patients stops long before its progress on the training set.

### 11.2 Which classes fail (RQ2)

**Most errors are between classes that look alike.** Four out of five errors of MobileNetV2 stay inside one of the two groups visible in Figure 2: the reddish or scaly lesions (ACK, BCC and SCC) and the brown or black ones (MEL, NEV and SEK). The model places 335 of the 358 test images in the right group. The difficulty lies inside the groups, and each of them contains cancers as well as lesions that are not malignant.

**BCC acts as a default answer.** It is the most frequent class, and MobileNetV2 predicts it too often. Its high recall (0.83) is partly a consequence of this tendency.

**SCC fails because it resembles other classes, not only because it is rare.** The training set contains 141 SCC images, nearly as many as NEV (167) or SEK (174), but the recall of SCC is 0.26 against 0.74 and 0.61. All 26 missed images were labelled BCC or ACK, and SCC was the second choice of the model for 15 of them. Ou et al. [10] report the same confusion between SCC and BCC with a different model.

**Melanoma cannot be assessed reliably.** With 7 images from 5 patients, the 95% interval of the recall runs from 0.16 to 0.75. The three correct images come from only two patients. The data are enough to say that melanomas are missed, and not enough to say how often.

### 11.3 Comparison with published work and limiting factors (RQ3)

The balanced accuracy of MobileNetV2 (0.574) is below the value of about 0.65 reported for image-only models on smartphone images [9, 10]. Part of the gap may be due to chance, since the 95% interval (0.476 to 0.672) includes 0.65. The protocols also differ. The published values are averages over five folds, one of the studies uses another set of images, and neither describes grouping the images by patient. The present results do not allow these effects to be separated.

Two limiting factors are clear. The first is the amount of data for the rare and difficult classes. The second is the use of the image alone: published work consistently reports better results when patient data are added [9, 10, 12].

## 12. Limitations

1. **Poor recall on melanoma.** The best model recognised only 3 of the 7 melanoma images in the test set (recall 0.43, 95% interval 0.16 to 0.75). Of the four it missed, three were labelled as benign lesions with a confidence of 0.99.
2. **Poor recall on squamous cell carcinoma.** The best model recognised only 9 of the 35 SCC images (recall 0.26, 95% interval 0.14 to 0.42). It labelled 20 of them BCC and 6 ACK. The custom CNN recognised none.
3. **Small and imbalanced dataset.** PAD-UFES-20 has 2,298 images, of which 52 show melanoma, and only 36 of these are in the training set. Class weights reduce the effect of the imbalance but do not replace missing examples.
4. **One split and one training run.** The results come from a single patient-level split. Cross-validation and repeated training with other seeds were not done. An earlier run with the same configuration and the same split gave a lower macro F1 for MobileNetV2 and recognised far fewer SCC images. Its result files were not kept, so its values are not reported, but the recall of the rare classes clearly varies between runs.
5. **Test set already consulted.** The test results of earlier runs were known before the final run (Section 8.2). The changes were motivated by a visible failure in training and not by fine adjustments to the test score, but a slight optimistic bias is possible.
6. **Uncertain labels.** Only 58.4% of the diagnoses are confirmed by biopsy, and as few as 6.4% for SEK.
7. **Limited diversity.** All images come from one programme in one region of Brazil. Performance on other populations, skin tones and cameras is unknown and was not analysed. Published work shows that it can be much lower [8].
8. **Unreliable probabilities.** The model is overconfident, which is common in modern neural networks [24], and its probabilities were not calibrated. A high percentage in the application does not mean that the answer is safe.
9. **Unknown visual cues.** No heat map or similar method was used to see which parts of an image drive the predictions. Some photographs contain pen marks (Figure 2), and such marks have been shown to mislead a CNN trained to recognise melanoma [25].
10. **Closed set of classes.** The model always chooses one of six categories, even for healthy skin, another disease or a photograph that shows no skin.

> **This system is an educational prototype and not a diagnostic tool.** It has not been clinically validated. It misses cancers, sometimes with high confidence. It must not be used to diagnose a lesion, to decide on a treatment or to reassure anyone.

## 13. Conclusion and future work

This project built a complete and reproducible pipeline for classifying smartphone photographs of skin lesions: a verified public dataset, a split without leakage between patients, two CNN models, a detailed evaluation and a small web application. On 358 test images, MobileNetV2 with transfer learning reached a macro F1-score of 0.583 and an accuracy of 0.665. It outperformed the custom CNN on every class.

The analysis per class matters more than these averages. The better model recognised 3 of 7 melanomas and 9 of 35 squamous cell carcinomas, and made some of its errors with great confidence. The project therefore shows that transfer learning helps on a small dataset, and that a fair overall accuracy says little about safety.

Several extensions follow from the results:

1. add the patient data provided with PAD-UFES-20, such as age, body region and symptoms, which improved the results in comparable studies [9, 10, 12];
2. replace the single split with patient-level cross-validation and several random seeds, to measure the variation between runs;
3. test oversampling of the rare classes, which was more effective than other remedies in a systematic study [15];
4. obtain more images of melanoma and SCC, while accounting for the differences between data sources;
5. calibrate the probabilities, for example with temperature scaling [24], and let the application decline to answer when it is uncertain;
6. use heat maps to check that the predictions rely on the lesion and not on its surroundings;
7. measure the performance separately for each skin type.

## References

[1] M. Ervik et al., "Global Cancer Observatory: Cancer Today (2024 estimates, version 1.0). Melanoma of skin: fact sheet," International Agency for Research on Cancer, Lyon, 2026. <https://gco.iarc.who.int/media/globocan/factsheets/cancers/16-melanoma-of-skin-fact-sheet.pdf> (accessed 22 December 2026).

[2] M. Ervik et al., "Global Cancer Observatory: Cancer Today (2024 estimates, version 1.0). Non-melanoma skin cancer: fact sheet," International Agency for Research on Cancer, Lyon, 2026. <https://gco.iarc.who.int/media/globocan/factsheets/cancers/17-non-melanoma-skin-cancer-fact-sheet.pdf> (accessed 22 December 2026).

[3] A. Esteva, B. Kuprel, R. A. Novoa, J. Ko, S. M. Swetter, H. M. Blau and S. Thrun, "Dermatologist-level classification of skin cancer with deep neural networks," *Nature*, vol. 542, no. 7639, pp. 115–118, 2017. <https://doi.org/10.1038/nature21056>

[4] A. G. C. Pacheco et al., "PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones," *Data in Brief*, vol. 32, 106221, 2020. <https://doi.org/10.1016/j.dib.2020.106221>

[5] A. Balcere, L. Konrāde-Jilmaza, L. A. Pauliņa, I. Čēma and A. Krūmiņa, "Clinical characteristics of actinic keratosis associated with the risk of progression to invasive squamous cell carcinoma: A systematic review," *Journal of Clinical Medicine*, vol. 11, no. 19, 5899, 2022. <https://doi.org/10.3390/jcm11195899>

[6] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 100804, 2023. <https://doi.org/10.1016/j.patter.2023.100804>

[7] P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018. <https://doi.org/10.1038/sdata.2018.161>

[8] R. Daneshjou et al., "Disparities in dermatology AI performance on a diverse, curated clinical image set," *Science Advances*, vol. 8, no. 31, eabq6147, 2022. <https://doi.org/10.1126/sciadv.abq6147>

[9] A. G. C. Pacheco and R. A. Krohling, "The impact of patient clinical information on automated skin cancer detection," *Computers in Biology and Medicine*, vol. 116, 103545, 2020. <https://doi.org/10.1016/j.compbiomed.2019.103545> (values quoted from the preprint, <https://arxiv.org/abs/1909.12912>).

[10] C. Ou et al., "A deep learning based multimodal fusion model for skin lesion diagnosis using smartphone collected clinical images and metadata," *Frontiers in Surgery*, vol. 9, 1029991, 2022. <https://doi.org/10.3389/fsurg.2022.1029991>

[11] B. Krohling, P. B. C. Castro, A. G. C. Pacheco and R. A. Krohling, "A smartphone based application for skin cancer classification using deep learning with clinical images and lesion information," arXiv preprint, 2021. <https://arxiv.org/abs/2104.14353>

[12] J. Höhn et al., "Integrating patient data into skin cancer classification using convolutional neural networks: Systematic review," *Journal of Medical Internet Research*, vol. 23, no. 7, e20708, 2021. <https://doi.org/10.2196/20708>

[13] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 4510–4520, 2018. <https://arxiv.org/abs/1801.04381>

[14] F. Chollet, "Transfer learning & fine-tuning," Keras developer guide, 2020, last modified 2023. <https://keras.io/guides/transfer_learning/> (accessed 22 December 2026).

[15] M. Buda, A. Maki and M. A. Mazurowski, "A systematic study of the class imbalance problem in convolutional neural networks," *Neural Networks*, vol. 106, pp. 249–259, 2018. <https://doi.org/10.1016/j.neunet.2018.07.011>

[16] A. G. C. Pacheco et al., "PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones," Mendeley Data, version 1, 2020. <https://doi.org/10.17632/zr7vgbcyr2.1>

[17] International Skin Imaging Collaboration, "ISIC Challenge datasets," 2019 challenge. <https://challenge.isic-archive.com/data/> and <https://challenge.isic-archive.com/landing/2019/> (accessed 22 December 2026).

[18] International Skin Imaging Collaboration, "PAD-UFES-20," ISIC Archive, collection 406. The page of each image gives the attribution, Federal University of Espírito Santo (UFES), and the licence, CC BY. <https://api.isic-archive.com/collections/406> (accessed 22 December 2026).

[19] scikit-learn developers, "StratifiedGroupKFold," scikit-learn documentation. <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html> (accessed 22 December 2026).

[20] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *3rd International Conference on Learning Representations (ICLR)*, San Diego, 2015. <https://arxiv.org/abs/1412.6980>

[21] L. D. Brown, T. T. Cai and A. DasGupta, "Interval estimation for a binomial proportion," *Statistical Science*, vol. 16, no. 2, pp. 101–133, 2001. <https://doi.org/10.1214/ss/1009213286>

[22] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, PMLR 37, pp. 448–456, 2015. <https://proceedings.mlr.press/v37/ioffe15.html>

[23] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *Journal of Machine Learning Research*, vol. 15, pp. 1929–1958, 2014. <https://jmlr.org/papers/v15/srivastava14a.html>

[24] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks," in *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, pp. 1321–1330, 2017. <https://proceedings.mlr.press/v70/guo17a.html>

[25] J. K. Winkler et al., "Association between surgical skin markings in dermoscopic images and diagnostic performance of a deep learning convolutional neural network for melanoma recognition," *JAMA Dermatology*, vol. 155, no. 10, pp. 1135–1141, 2019. <https://doi.org/10.1001/jamadermatol.2019.1735>

## Appendix A. Reproducing the results

The code is in the project repository: <https://github.com/otmanek030/SkinLesion-AI-CNN-Based-Skin-Lesion-Classification-Using-Deep-Learning>.

**On Google Colab.** Open `notebooks/05_colab_training.ipynb`, select a GPU and run all cells. The notebook downloads and verifies the dataset, trains both models, evaluates them and packages the results.

**On a local machine.** Run these commands from the project root:

```
pip install -r requirements.txt
python -m src.download
python -m src.preprocessing all
python -m src.train --model custom_cnn
python -m src.train --model mobilenetv2
python -m src.evaluate --model custom_cnn
python -m src.evaluate --model mobilenetv2
python -m src.evaluate --compare
streamlit run app/app.py
```

The random seeds are fixed, but some GPU operations are not deterministic, so a new run gives similar, not identical, values.

**Numbers and figures of this report.** The folder `reports/report/run_2026-12-22/` keeps a copy of the metrics, predictions, training logs and split files of this run. The script `reports/report/analysis.py` recomputes the metrics from the predictions, checks that they match the saved ones, and derives the intervals and the additional counts. Figures 7, 8, 10 and 11 are the original output of the run. The photographs in Figures 2, 4 and 13 come from the ISIC Archive [18]; `reports/report/photo_figures.py` lists their identifiers and draws Figures 2 and 4.
