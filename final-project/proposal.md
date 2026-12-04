# CSC173 Deep Computer Vision Project Proposal
**Student:** Jan Atkinson Bolando, 2023-1864\
**Date:** December 4, 2026

## 1. Project Title
Adaptive Wardrobe Recommendation Using Vision Transformers

## 2. Problem Statement
Choosing visually compatible outfits from an existing wardrobe can be challenging for individuals with limited styling experience. Recommendations based solely on garment categories may overlook visual relationships involving color, pattern, texture, and style. Moreover, generally compatible outfits may not reflect a user's personal preferences. This project proposes a computer vision system that classifies individually photographed clothing items, ranks compatible outfit combinations from the user's own wardrobe, and optionally adapts its recommendations using accumulated user feedback.

## 3. Objectives
- Develop a Vision Transformer-based clothing classifier that identifies garment categories, targeting a macro-F1 score of at least 0.70 and reporting classification accuracy.
- Train an outfit compatibility model using visual features and garment categories, targeting a ROC-AUC of at least 0.75 and a fill-in-the-blank accuracy of at least 50% on four-choice questions.
- Implement a complete pipeline for data preprocessing, feature extraction, model training, validation, evaluation, and ranked outfit recommendation using only the user's uploaded clothing items.
- Develop and separately evaluate an adaptive preference-memory extension that updates recommendations from accepted and rejected outfits without retraining the vision model.

The numerical targets are proposed goals, not existing results. Compare classification against a majority-class baseline and compatibility against a category-only model and random ranking; report actual results and sample coverage.

## 4. Dataset Plan
- **Source:** [Polyvore Outfits Dataset](https://huggingface.co/datasets/mvasil/polyvore-outfits), introduced by [Vasileva et al. (ECCV 2018)](https://arxiv.org/abs/1803.09196). The complete collection contains 68,306 outfits. The project's earlier inventory of the released disjoint annotations identified 35,140 outfits (including training, validation, and test partitions); final usable image and outfit counts will be reported after preprocessing and leakage checks.
- **Classes:** Use the dataset's semantic garment labels, obtained by joining item metadata with `categories.csv`. The initial wardrobe demonstration will use tops, bottoms, and shoes; other supported semantic categories may be included in model training, subject to metadata coverage. Compatibility samples are labeled compatible (1) or incompatible (0).
- **Acquisition:** Use the existing academic dataset access to obtain individual clothing images, item metadata, category mappings, outfit annotations, compatibility samples, and fill-in-the-blank questions. Follow the dataset's research-use and attribution requirements.
- **Preprocessing:** Resize images to 224 × 224 pixels and normalize with the pretrained ViT image processor. Preserve the supplied disjoint partitions, check item IDs and image hashes for cross-split duplicates, and remove conflicting images and affected samples before training or evaluation. Record exclusions and retained sample counts.

## 5. Technical Approach
**Architecture sketch:**

```mermaid
flowchart TD
    A[Individual clothing images] --> B[Image preprocessing]
    B --> C[Pretrained ViT-B/16]
    C --> D[768-dimensional visual embeddings]
    D --> E[Trained garment classifier]
    E --> F[Predicted garment categories]
    F --> G[Generate wardrobe outfit candidates]
    D --> H[Trained compatibility model]
    F --> H
    G --> H
    H --> I[Compatibility scores]
    I --> J[Ranked outfit recommendations]
    J --> K[Optional accept or reject feedback]
    K --> L[Persistent preference memory]
    L --> J
```

- **Model:** Use pretrained [ViT-B/16](https://huggingface.co/google/vit-base-patch16-224) as a frozen visual feature extractor, producing 768-dimensional CLS embeddings. Train a lightweight multilayer perceptron (MLP) classifier using cross-entropy loss. For compatibility, propose a category-aware pairwise MLP: project item embeddings, combine pairs with symmetric visual interactions and category features, average pair logits across each outfit, and apply a sigmoid to obtain an outfit score. Train with binary cross-entropy on the supplied outfit-level labels. This permits variable-length outfits and does not require separately labeled item pairs.
- **Recommendation:** Generate combinations containing one top, one bottom, and one pair of shoes from the user's wardrobe. Use predicted categories (with optional manual correction), score each combination, and return the highest-ranked outfits. If a required category is missing, request additional items instead of recommending unavailable garments.
- **Adaptive preference extension:** Maintain a persistent profile of liked and disliked outfit embeddings. Represent each outfit by a normalized pooled visual embedding, and estimate preference from its cosine similarity to the user's positive and negative feedback history. Combine this bounded preference signal with the compatibility score using a validation-selected or predefined small weight; use compatibility alone when no feedback exists. The mechanism is inspired by persistent behavioral memory and does not require a second deep model.
- **Training and evaluation:** Fit models using training data, tune settings on validation data, and evaluate on held-out test data. Measure classification accuracy and macro-F1, compatibility ROC-AUC, and fill-in-the-blank accuracy by scoring each candidate completion. Use predicted categories for the main end-to-end evaluation; ground-truth categories may be used in a separately labeled diagnostic. Compare category-only and visual-plus-category models on identical samples; include a random-choice baseline for outfit completion. For preference adaptation, use a controlled sequence of feedback on held-out outfits and compare subsequent preference ranking against compatibility-only ranking. Simulated feedback demonstrates adaptation, not actual user satisfaction.
- **Framework:** PyTorch, Hugging Face Transformers, and scikit-learn for evaluation.
- **Hardware:** Google Colab GPU (Tesla T4 if available). Reuse cached ViT embeddings after verifying their split membership and preprocessing.
- **Demonstration:** Deliver a working notebook showing clothing classification and ranked wardrobe recommendations. If feasible, build a lightweight web interface with image upload, ranked outfit display, and optional feedback controls.

## 6. Expected Challenges & Mitigations
| Challenge | Mitigation |
|---|---|
| Imbalanced or missing garment labels | Inspect category coverage, use class weighting if needed, and exclude unsupported labels transparently. |
| Data leakage from repeated items or images | Audit cross-split item IDs and image hashes; remove overlaps and affected benchmark questions before evaluation. |
| Catalog images differ from personal photographs | Encourage clear single-item images with simple backgrounds, allow category correction, and test on representative wardrobe photographs. |
| Compatibility is subjective | Use curated outfits and supplied negatives, report limitations, and treat scores as relative recommendations rather than universal fashion rules. |
| Limited GPU and large wardrobe search space | Freeze ViT, cache embeddings, and cap or batch candidate scoring for large wardrobes. |
| Limited user preference data | Start with compatibility-only ranking, apply small feedback-based adjustments, and evaluate personalization separately using controlled feedback. |
