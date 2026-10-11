# Drug Review Condition Classification

Predicting the medical condition a patient is writing about from their free-text drug review, using the Drugs.com review dataset. The project compares classical ML, recurrent neural networks, and a fine-tuned BERT model, then ensembles the two best performers.

> CSE440 (Natural Language Processing) Lab Project, BRAC University

**[Live demo](YOUR_DEMO_LINK)** | **[Notebook](ULTIMATE_FINAL_440_PROJECT.ipynb)**

---

## Highlights

- **Task:** 10-class text classification (review text → medical condition)
- **Best single model:** fine-tuned `bert-base-uncased`, **86.8% accuracy / 0.81 macro-F1** on the held-out test set
- **Best overall:** weighted BERT + Bidirectional GRU ensemble, **87.1% accuracy / 0.81 macro-F1**
- **Models compared:** 3 classical ML models, 6 recurrent architectures, and BERT, each with 3 tuned configurations
- **Imbalance handling:** class-weighted losses and sample weights throughout (Birth Control alone is ~39% of the data)

## Dataset

[UCI ML Drug Review Dataset](https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018) on Kaggle: over 200,000 patient reviews originally collected from Drugs.com and released through the UCI Machine Learning Repository. This project uses a file of about 53K reviews from it, and only the `drugName`, `condition`, and `review` columns.

The raw data contains 708 distinct conditions with a long tail. To get a well-posed classification problem, conditions with fewer than 1,000 reviews were grouped into "Other" and then dropped, leaving 10 classes:

| Class | Samples | Class | Samples |
|---|---|---|---|
| Birth Control | 9,646 | Bipolar Disorder | 1,380 |
| Depression | 3,095 | Weight Loss | 1,248 |
| Pain | 2,099 | Insomnia | 1,231 |
| Anxiety | 1,908 | Obesity | 1,189 |
| Acne | 1,846 | ADHD | 1,126 |

After removing duplicates, nulls, and empty reviews, **24,768 reviews** remain (about 46% of the ~53K-review file). The split is stratified: **64% train (15,851) / 16% validation (3,963) / 20% test (4,954)**.

> Note: some condition labels in the raw data are truncated (e.g. `Bipolar Disorde`). They are kept as-is in the notebook output.

## Pipeline

1. **Label construction:** threshold rare conditions, drop "Other", encode labels
2. **Cleaning:** lowercase, strip HTML entities/tags and URLs, remove non-letters
3. **Normalization:** stopword removal, WordNet lemmatization, drop tokens shorter than 3 characters
4. **Exploration:** class distribution, review-length histogram, top words, word cloud
5. **Representations**
   - TF-IDF (5,000 features, unigrams + bigrams) for classical models
   - Word2Vec (100-d, trained on the training split) feeding an embedding layer for the RNN family; sequences padded to 64 tokens, 20k vocabulary cap
   - WordPiece tokenization (max length 128) for BERT
6. **Modeling and tuning:** three hyperparameter configurations per model, selected by validation macro-F1
7. **Evaluation:** accuracy, weighted and macro F1, per-class report, and confusion matrix on the test set
8. **Ensembling:** BERT and BiGRU probabilities combined with F1-derived weights (about 0.51 / 0.49)

### Models

| Family | Models |
|---|---|
| Classical ML (TF-IDF) | Logistic Regression, Random Forest, Multinomial Naive Bayes |
| Recurrent NN (Word2Vec) | SimpleRNN, GRU, LSTM, and the bidirectional version of each |
| Transformer | BERT (`bert-base-uncased`) fine-tuned with a class-weighted cross-entropy loss, early stopping, and checkpoint resume |

## Results

Test-set performance (4,954 reviews):

| Model | Accuracy | F1 (weighted) | F1 (macro) |
|---|---|---|---|
| **Ensemble (BERT + BiGRU)** | **0.8706** | **0.8705** | **0.8118** |
| **BERT** | 0.8684 | 0.8680 | 0.8115 |
| Bidirectional GRU | 0.8458 | 0.8459 | 0.7792 |
| Logistic Regression | 0.8434 | 0.8443 | 0.7777 |
| GRU | 0.8302 | 0.8288 | 0.7502 |
| Random Forest | 0.8276 | 0.8245 | 0.7687 |
| Naive Bayes | 0.8270 | 0.8288 | 0.7623 |
| Bidirectional SimpleRNN | 0.7850 | 0.7897 | 0.7081 |
| Bidirectional LSTM | 0.7572 | 0.7564 | 0.6573 |
| LSTM | 0.5937 | 0.5685 | 0.4043 |
| SimpleRNN | 0.3864 | 0.3525 | 0.1602 |

**BERT hyperparameter search (validation):**

| Config | Learning rate | Batch size | Val accuracy | Val macro-F1 |
|---|---|---|---|---|
| `config_1_baseline` (selected) | 2e-5 | 16 | 0.8673 | 0.8123 |
| `config_2_higher_lr` | 5e-5 | 16 | 0.8554 | 0.7917 |
| `config_3_lower_lr_small_batch` | 1e-5 | 8 | 0.8234 | 0.7378 |

### Observations

- Pretrained contextual representations help: BERT beats every other single model, and fine-tuning at a lower learning rate (2e-5) was more stable than 5e-5.
- Bidirectional context matters a lot for recurrent models. BiGRU outperforms unidirectional GRU, and the unidirectional LSTM and SimpleRNN variants were unstable on this setup.
- A tuned Logistic Regression on TF-IDF is a strong baseline, within about 2 points of BiGRU.
- **Obesity** and **Weight Loss** are the hardest classes (F1 roughly 0.62 to 0.68 for BERT). Their vocabulary overlaps heavily, so they are frequently confused with each other.
- **Birth Control**, **Pain**, and **Acne** are classified reliably (F1 of 0.89 to 0.97).

## Limitations

- The model always predicts one of the 10 known conditions. Because the "Other" class was dropped, off-topic or nonsensical input will still be assigned a confident label.
- Reviews are self-reported and noisy; a review often mentions several conditions or none by name.
- This is a coursework project and **not a medical tool**. Do not use it for diagnosis or treatment decisions.

## Getting Started

The notebook was developed on **Google Colab** (GPU runtime recommended for BERT).

1. Download the [dataset from Kaggle](https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018) and save the file you are using as `project.csv`.
2. Open `ULTIMATE_FINAL_440_PROJECT.ipynb` in Colab.
3. Run the install cell, then upload `project.csv` when prompted.
4. Run the notebook top to bottom. BERT checkpoints and tuning results are saved to Google Drive (`MyDrive/bert_tuning`), so interrupted runs resume automatically.

**Main dependencies:** `pandas`, `numpy`, `scikit-learn`, `nltk`, `gensim`, `tensorflow`/`keras`, `torch`, `transformers`, `datasets`, `matplotlib`, `seaborn`, `wordcloud`.

```bash
pip install nltk scikit-learn gensim tensorflow torch transformers datasets matplotlib seaborn wordcloud
```

## Repository Structure

```
.
├── ULTIMATE_FINAL_440_PROJECT.ipynb   # Full pipeline: preprocessing, training, evaluation
└── README.md
```

## Team

CSE440 Group 4

- Sanjida Afrin Mithila: [GitHub](YOUR_GITHUB_LINK)
- _Add teammates here_

## Acknowledgements

- Dataset: Gräßer, Kallumadi, Malberg, Zaunseder. *Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning* (2018), via the UCI ML Repository and the [Kaggle upload](https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018).
- Pretrained model: [`bert-base-uncased`](https://huggingface.co/bert-base-uncased) by Google, hosted on Hugging Face.
