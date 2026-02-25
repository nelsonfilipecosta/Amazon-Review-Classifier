import pandas as pd
from transformers import AutoTokenizer
from typing import Dict, Optional


def split_votes_into_bins(df:pd.DataFrame) -> pd.DataFrame:
    "Bin total_votes into int ranges for analysis."

    max_total_votes = df["total_votes"].max()

    bins = [0, 1, 2, 3, 4, 5, 10, 20, 50, max_total_votes]
    labels = ["1", "2", "3", "4", "5", "6–10", "11–20", "21–50", ">=51"]

    df["total_votes_bin"] = pd.cut(df["total_votes"], bins=bins, labels=labels, right=True)

    return df


def group_scores_into_bins(df:pd.DataFrame) -> pd.DataFrame:
    "Bin helpful_scores into float ranges for analysis."

    bins = [i/10 for i in range(11)]
    labels = [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)]

    df["helpful_score_bin"] = pd.cut(df["helpful_score"], bins=bins, labels=labels, right=True)

    return df


def check_multiple_names(df:pd.DataFrame) -> None:
    "Look for reviewerIDs with multiple reviewerNames."

    ### group reviewerIDs with multiple reviewerNames
    name_counts = df.groupby("reviewerID")["reviewerName"].nunique(dropna=False) # some users might have no name at some point -> NaN
    multiple_names = name_counts[name_counts > 1]
    print("ReviewerIDs with multiple names:", len(multiple_names))

    ### inspect instances with multiple reviewerNames for the same reviewerID
    conflicts = (
        df.loc[df["reviewerID"].isin(multiple_names.index), ["asin", "reviewerID", "reviewerName", "unixReviewTime", "overall", "reviewText"]]
          .sort_values(["reviewerID", "unixReviewTime"])
    )
    print(conflicts.head(50))


def check_multiple_reviews_same_product(df:pd.DataFrame) -> None:
    "Look for reviewerIDs with multiple reviews for the same product (asin)."

    ### group reviewerIDs with multiple reviews for the same product (asin)
    review_counts = df.groupby(["reviewerID", "asin"])["reviewText"].nunique(dropna=False)
    multiple_reviews_same_product = review_counts[review_counts > 1]
    print("ReviewerIDs with multiple reviews for the same product:", len(multiple_reviews_same_product))


def get_reviewer_helpful_score(df:pd.DataFrame, min_reviews:int, min_votes:int, verbose:Optional[bool]=False) -> pd.DataFrame:
    "Compute reviewer helpful scores as helpful_votes/total_votes ratio after filtering for min_reviews and min_votes."

    ### group all reviews of each reviewer and get the corresponding total votes and total helpful votes
    reviewer_metrics_df = df.groupby("reviewerID", as_index=False).agg(
        n_reviews=("reviewerID", "size"),
        total_helpful_votes=("helpful_votes", "sum"),
        total_votes=("total_votes", "sum"),
    )

    if verbose:
        print(reviewer_metrics_df["total_votes"].value_counts().sort_index().head(20))
        print(f"Number of reviewers before filtering: {len(reviewer_metrics_df)}")

    ### filter reviewers with a minimum number of votes
    reviewer_metrics_df = reviewer_metrics_df[
        (reviewer_metrics_df["n_reviews"] >= min_reviews) &
        (reviewer_metrics_df["total_votes"] >= min_votes)
    ]

    if verbose:
        print(f"Number of reviewers after filtering (min_reviews>={min_reviews}, min_votes>={min_votes}): {len(reviewer_metrics_df)}")

    ### compute helpful score for each reviewer as a ratio between helpful votes and total votes
    reviewer_metrics_df["reviewer_helpful_score"] = (reviewer_metrics_df["total_helpful_votes"]/reviewer_metrics_df["total_votes"])

    ### sort reviewers by helpful score and total helpful votes
    reviewer_metrics_df = reviewer_metrics_df.sort_values(["reviewer_helpful_score", "total_helpful_votes"], ascending=[False, False])

    return reviewer_metrics_df


def group_votes_into_months(df:pd.DataFrame, min_reviews:int, min_votes:int, verbose:Optional[bool]=False) -> pd.DataFrame:
    "Group monthly helpful scores as helpful_votes/total_votes ratio after filtering for min_reviews and min_votes."

    df["review_month"] = pd.to_datetime(df["unixReviewTime"], unit="s").dt.to_period("M")

    ### group all reviews from each month and get the corresponding total votes and total helpful votes
    monthly_metrics_df = df.groupby("review_month", as_index=False).agg(
        n_reviews=("reviewerID", "size"),
        total_helpful_votes=("helpful_votes", "sum"),
        total_votes=("total_votes", "sum"),
    )

    if verbose:
        print(f"Number of reviews before filtering: {len(monthly_metrics_df)}")

    ### filter reviewers with a minimum number of votes
    monthly_metrics_df = monthly_metrics_df[
        (monthly_metrics_df["n_reviews"] >= min_reviews) &
        (monthly_metrics_df["total_votes"] >= min_votes)
    ]

    if verbose:
        print(f"Number of reviews after filtering (min_reviews>={min_reviews}, min_votes>={min_votes}): {len(monthly_metrics_df)}")

    ### compute helpful score for each month as a ratio between helpful votes and total votes
    monthly_metrics_df["monthly_helpful_score"] = (monthly_metrics_df["total_helpful_votes"]/monthly_metrics_df["total_votes"])

    ### sort months in chronological order
    monthly_metrics_df = monthly_metrics_df.sort_values("review_month", ascending=True)

    return monthly_metrics_df


def get_token_length_of_texts(df:pd.DataFrame, model:str, verbose:Optional[bool]=False) -> pd.DataFrame:
    "Get token lengths for reviewTexts and summaries after tokenizing with a given model."

    tokenizer = AutoTokenizer.from_pretrained(model)

    review_encodings = tokenizer(list(df["reviewText"]), truncation=False, padding=False, return_length=True)
    summary_encodings = tokenizer(list(df["summary"]), truncation=False, padding=False, return_length=True)

    df["review_encodings_length"] = review_encodings["length"]
    df["summary_encodings_length"] = summary_encodings["length"]

    if verbose:
        print("Maximum token length of reviewText:", df["review_encodings_length"].max())
        print("Maximum token length of summary:", df["summary_encodings_length"].max())
        print("Number of reviews with more than 800 tokens for reviewText:", (df["review_encodings_length"] > 800).sum())
        print("Number of reviews with more than 40 tokens for summary:", (df["summary_encodings_length"] > 40).sum())

    return df


def get_reviewer_idx(df:pd.DataFrame) -> tuple[Dict[str,int],int]:
    "Map reviewerIDs (str) to indices (int) and reserve 0 for unknown reviewers."

    # enumerate all unique reviewers in the train data
    unique_reviewers = df["reviewerID"].unique()
    # the index of each reviewer in the list of unique reviewers becomes its index
    reviewerID_to_idx = {reviewer: i+1 for i, reviewer in enumerate(unique_reviewers)}
    # reserver index 0 for unknown reviewers in the validation/test data (hence, i+1)
    unknown_reviewer_idx = 0

    return reviewerID_to_idx, unknown_reviewer_idx