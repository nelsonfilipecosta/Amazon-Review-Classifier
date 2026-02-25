import pandas as pd
from f_analysis import *
from f_plotting import *


min_reviews = 5
min_votes = 50
model_name = "distilbert/distilbert-base-uncased"


df = pd.read_csv("../Data/Clothing_Shoes_and_Jewelry_5.csv")

### split values in helpful column into two different columns
df[["helpful_votes", "total_votes"]] = (
    df["helpful"]
    .str.strip("[]")
    .str.split(",", expand=True)
    .astype(int)
)

### keep only instances with at least one vote
df = df[df["total_votes"] > 0]

### remove instances where reviewText is missing (print(df.isna().sum()) -> 18)
df.dropna(subset=["reviewText"], inplace=True)

### remove instances where helpful_votes > total_votes (reviewerID: A353U0L2HAMSHV and asin:B000JD2614)
df.drop(df.index[df["helpful_votes"] > df["total_votes"]], inplace=True)

### compute helpful score as a percentage
df["helpful_score"] = df["helpful_votes"] / df["total_votes"]

### group total votes into bins
binned_votes_df = split_votes_into_bins(df)
binned_votes_counts = binned_votes_df["total_votes_bin"].value_counts().sort_index()

### plot distribution of total votes
title  = "Distribution of total votes"
xlabel = "Number of votes"
ylabel = "Number of reviews"
plot_bar_distributions(binned_votes_counts.index, binned_votes_counts.values, title, xlabel, ylabel, path = "Figures/distribution_total_votes.png")

# plot distribution of helpful votes -> TODO: remove colums
plot_helpful_scores(binned_votes_df[["helpful_votes", "total_votes", "helpful_score", "total_votes_bin"]])

### group helpful scores into bins
grouped_scores_df = group_scores_into_bins(binned_votes_df)
grouped_scores_counts = grouped_scores_df["helpful_score_bin"].value_counts().sort_index()

### plot distribution of scores
title  = "Distribution of total helpful scores"
xlabel = "Scores"
ylabel = "Number of reviews"
plot_bar_distributions(grouped_scores_counts.index, grouped_scores_counts.values, title, xlabel, ylabel, path = "Figures/distribution_total_helpful_scores.png")

### plot distribution of total ratings
ratings_counts = grouped_scores_df["overall"].value_counts().sort_index()
title  = "Distribution of total ratings"
xlabel = "Ratings"
ylabel = "Number of reviews"
plot_bar_distributions(ratings_counts.index, ratings_counts.values, title, xlabel, ylabel, path = "Figures/distribution_total_ratings.png")

### plot distribution of helpful scores for individual ratings
plot_individual_ratings(binned_votes_df[["overall", "helpful_score_bin"]])

### check for reviewerIDs with multiple reviewerNames
# check_multiple_names(grouped_scores_df)
### note: all times are set to 12AM -> impossible to differentiate during the day

### check for reviewerIDs with multiple reviews for the same product
# check_multiple_reviews_same_product(grouped_scores_df)

### determine who are the most helpful reviewers based on mininum number of reviews and helpful votes
reviewer_metrics_df = get_reviewer_helpful_score(grouped_scores_df, min_reviews=min_reviews, min_votes=min_votes, verbose=True)
print(reviewer_metrics_df.head(20))

### merge reviewer_helpful_score into main dataframe
reviewer_metrics_merged_df = grouped_scores_df.merge(
    reviewer_metrics_df[["reviewerID", "reviewer_helpful_score"]],
    on = "reviewerID",
    how = "left" # keep all reviews -> reviewers without minimum metrics get NaN score
)

### group all reviews from each month and compute a helpful score for that month
monthly_metrics_df = group_votes_into_months(reviewer_metrics_merged_df, min_reviews=min_reviews, min_votes=min_votes, verbose=True)
plot_monthly_helpfulness(monthly_metrics_df, window=6, min_reviews=min_reviews, min_votes=min_votes)

### split review dates into a month and year column
reviewer_metrics_merged_df["review_year"] = pd.to_datetime(reviewer_metrics_merged_df["unixReviewTime"], unit="s").dt.year
reviewer_metrics_merged_df["review_month"] = pd.to_datetime(reviewer_metrics_merged_df["unixReviewTime"], unit="s").dt.month

### plot distribution of total votes over the years
year_counts = reviewer_metrics_merged_df["review_year"].value_counts().sort_index()
title  = "Distribution of total votes over the years"
ylabel = "Number of reviews"
plot_bar_year_distributions(year_counts.index, year_counts.values, title, ylabel)
plot_bar_year_distributions(year_counts.index, year_counts.values, title, ylabel, coloured=True)

### get token length of reviews and summaries using "model_name" tokenizer
token_length_df = get_token_length_of_texts(reviewer_metrics_merged_df, model=model_name, verbose=False)

### plot histogram of token lengths
plot_token_length_histogram(token_length_df, column="review", model=model_name)
plot_token_length_histogram(token_length_df, column="summary", model=model_name)
plot_token_length_histogram(token_length_df, column="both", model=model_name)