# Amazon Review Helpfulness Classifier

Predicting whether an Amazon product review will be considered helpful by other users from the
review text alone (plus optional metadata). The dataset used in this project was obtained from
[Amazon product reviews dataset](https://jmcauley.ucsd.edu/data/amazon/) (`Clothing_Shoes_and_Jewelry_5`).

## Repository layout

```
Data/       download_dataset.txt   – dataset link (processed splits are written here)
EDA/        data_analysis.py       – exploratory analysis and figures
            data_processing.py     – cleaning, labelling, chronological train/val/test split
            f_analysis.py          – analysis helpers (reviewer scores, binning, tokenization stats)
            f_plotting.py          – plotting helpers
Modeling/   main.py                – training / evaluation entry point
            config.yaml            – all hyperparameters and paths
            f_data_prep.py         – Dataset and DataLoader
            f_models.py            – the three model architectures
            f_utils.py             – training loop, evaluation loop, metrics
```

## Analysis highlights

`EDA/data_analysis.py` answers the challenge's guiding questions and produces the figures used in
the presentation:

- distribution of total votes, helpful scores and star ratings;
- helpful-score distribution **per star rating** — the rating/helpfulness correlation question;
- **most helpful reviewers** - scored as `total_helpful_votes / total_votes` and filtered by a
  minimum number of reviews and votes so that a single 1/1 review cannot top the ranking;
- **helpfulness over time** - aggregated per month with a rolling window, showing the trend;
- token-length histograms for `reviewText` and `summary` under the DistilBERT tokenizer, which is
  what justifies the truncation settings used at training time.

## Modeling

A DistilBERT encoder (`distilbert-base-uncased`) with an MLP classification head, fine-tuned with
[LoRA](https://arxiv.org/abs/2106.09685) (rank 64 on the attention projections) so that training is
feasible on limited hardware. The summary and review text are fed as a sentence pair to the
tokenizer and the `[CLS]` representation is passed to the head.

Three architectures, selected by the `architecture` key in `config.yaml`, form an ablation over how
much non-text signal helps:

| `architecture`        | Inputs                                                        |
| --------------------- | ------------------------------------------------------------- |
| `sum_rev`             | summary + review text                                          |
| `sum_rev_rat`         | \+ star rating                                                 |
| `sum_rev_rat_revID`   | \+ learned reviewer embedding (index 0 reserved for reviewers unseen in training) |

Loss is `BCEWithLogitsLoss` and optimizer is `Adam`. Training and evaluation are tracked with Weights &
Biases (set `wandb_bool: false` in the config to disable).

### Evaluation

The label is heavily imbalanced, so accuracy is not reported. The model is evaluated with
**F1-score, precision and recall** (`torchmetrics`) — per-batch during training and over the full
concatenated prediction set for validation and test, which avoids the bias of averaging per-batch
metrics over unequal batches.

## Running it

```bash
pip install -r requirements.txt

# 1. Download Clothing_Shoes_and_Jewelry_5.csv into Data/ (see Data/download_dataset.txt)

# 2. Explore the data and generate figures  (writes to EDA/Figures/)
cd EDA && mkdir -p Figures && python data_analysis.py

# 3. Build the labelled train/validation/test splits  (writes to Data/MV_<min_votes>_Thres_<threshold>/)
python data_processing.py

# 4. Train and evaluate
cd ../Modeling && python main.py
```

Scripts use paths relative to their own directory, so run them from inside `EDA/` and `Modeling/`
as shown. When switching to a different labelling, update both the `path` entries and
`model.number_of_reviewers` in `config.yaml` (the reviewer embedding table must match the number of
reviewers in the new training split).

## Possible improvements

- **Confidence-weighted labels.** A review at 9/10 votes and one at 90/100 are treated identically.
  Weighting the loss by `total_votes` or modelling the vote ratio as a beta-binomial would use
  that information.
- **Exposure bias.** Vote counts depend on how long and how prominently a review was displayed,
  which is unobserved. Products with more traffic accumulate more votes independently of review
  quality — normalizing per product or adding product-level features would help.
- **Stronger encoders and full fine-tuning**, plus threshold tuning on the validation set instead of
  a fixed 0.5 cut and a lexical baseline (TF-IDF + logistic regression) to quantify what the
  transformer actually buys.
