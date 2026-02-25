import os
import pandas as pd
from f_analysis import *
from f_plotting import *


min_reviews = 3
min_votes = 3
helpful_threshold = 0.9
val_split = 0.13


df = pd.read_csv("../Data/Clothing_Shoes_and_Jewelry_5.csv")

### split values in helpful column into two different columns
df[["helpful_votes", "total_votes"]] = (
    df["helpful"]
    .str.strip("[]")
    .str.split(",", expand=True)
    .astype(int)
)

### split unixReviewTime column into a month and year column
df["review_year"] = pd.to_datetime(df["unixReviewTime"], unit="s").dt.year
df["review_month"] = pd.to_datetime(df["unixReviewTime"], unit="s").dt.month

### sort dataframe based on unixReviewTime column
df.sort_values(by="unixReviewTime", inplace=True)

### keep only instances with at least one vote
df = df[df["total_votes"] > 0]

### remove instances where reviewText is missing
df.dropna(subset=["reviewText"], inplace=True)

### remove instances where helpful_votes > total_votes
df.drop(df.index[df["helpful_votes"] > df["total_votes"]], inplace=True)

### compute helpful score as a percentage
df["helpful_score"] = df["helpful_votes"] / df["total_votes"]

### determine who are the most helpful reviewers based on mininum number of reviews and helpful votes
reviewer_metrics_df = get_reviewer_helpful_score(df, min_reviews=min_reviews, min_votes=min_votes)

### merge reviewer_helpful_score into main dataframe
df = df.merge(
    reviewer_metrics_df[["reviewerID", "reviewer_helpful_score"]],
    on = "reviewerID",
    how = "left" # keep all reviews -> reviewers without minimum metrics get NaN score
)

# mark all reviewers with a NaN score in a new column
df["reviewer_helpful_score_missing"] = df["reviewer_helpful_score"].isna().astype("int8")

### fill NaN values in reviewer_helpful_score with the mean value in this column
df.fillna({"reviewer_helpful_score": df["reviewer_helpful_score"].mean()}, inplace=True)

### create binary label based on min_votes and helpful_threshold
df["helpful_binary_score"] = np.where((df["total_votes"] >= min_votes) & (df["helpful_score"] >= helpful_threshold), 1, 0)

### remove unnecessary columns
df.drop(columns=["helpful", "reviewTime", "reviewerName"], inplace=True)

### split data into train, validation and test
test_df  = df[df["review_year"] == 2014].copy()
train_df = df[df["review_year"] < 2014].copy()
cut = int(len(train_df) * (1 - val_split))
validation_df = train_df.iloc[cut:].copy()
train_df = train_df.iloc[:cut].copy()

### convert reviewerID in training data to indices
reviewerID_to_idx, unknown_reviewer_idx = get_reviewer_idx(train_df)

# update reviewer indices in train, validation and test data
train_df["reviewer_idx"] = train_df["reviewerID"].map(reviewerID_to_idx).fillna(unknown_reviewer_idx).astype("int64")
validation_df["reviewer_idx"] = validation_df["reviewerID"].map(reviewerID_to_idx).fillna(unknown_reviewer_idx).astype("int64")
test_df["reviewer_idx"] = test_df["reviewerID"].map(reviewerID_to_idx).fillna(unknown_reviewer_idx).astype("int64")

### reorder colums -> OCD
ordered_columns = ["asin", "overall", "summary", "reviewText",
                   "reviewerID", "reviewer_idx", "reviewer_helpful_score", "reviewer_helpful_score_missing",
                   "helpful_votes", "total_votes", "helpful_score", "helpful_binary_score",
                   "review_year", "review_month", "unixReviewTime"]

train_df = train_df[ordered_columns]
validation_df = validation_df[ordered_columns]
test_df = test_df[ordered_columns]

### save data splits to csv files
if not os.path.exists(f"../Data/MV_{min_votes}_Thres_{helpful_threshold}"):
   os.makedirs(f"../Data/MV_{min_votes}_Thres_{helpful_threshold}")

train_df.to_csv(f"../Data/MV_{min_votes}_Thres_{helpful_threshold}/train_mv_{min_votes}_thres_{helpful_threshold}.csv", index=False)
validation_df.to_csv(f"../Data/MV_{min_votes}_Thres_{helpful_threshold}/validation_mv_{min_votes}_thres_{helpful_threshold}.csv", index=False)
test_df.to_csv(f"../Data/MV_{min_votes}_Thres_{helpful_threshold}/test_mv_{min_votes}_thres_{helpful_threshold}.csv", index=False)

### plot helpful binary score distribution each data split
plot_df = pd.concat([train_df.assign(split="Train"), validation_df.assign(split="Validation"), test_df.assign(split="Test")])

counts = (plot_df.groupby(["split", "helpful_binary_score"]).size().unstack(fill_value=0).reindex(["Train", "Validation", "Test"]))

ax = counts.plot(kind="bar", figsize=(10,5))

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", padding=1)

labels = [f"Train ({len(train_df)/len(df)*100:.2f}%)",
          f"Validation ({len(validation_df)/len(df)*100:.2f}%)",
          f"Test ({len(test_df)/len(df)*100:.2f}%)"]

ax.set_title(f"Helpful binary score distribution by data split (min_votes={min_votes}, threshold={helpful_threshold})")
ax.tick_params(axis="x", labelrotation=0)
ax.set_xticks([0,1,2])
ax.set_xticklabels(labels, rotation=0)
ax.set_xlabel("")
ax.set_ylabel("Number of reviews")
ax.legend(title="Helpful binary score")
ax.figure.savefig(f"../Data/MV_{min_votes}_Thres_{helpful_threshold}/distribution_mv_{min_votes}_thres_{helpful_threshold}.png", format="png", bbox_inches="tight")
plt.tight_layout()
plt.show()