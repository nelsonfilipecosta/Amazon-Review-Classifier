import numpy as np
import matplotlib.pyplot as plt
from f_analysis import *
from typing import Optional


def plot_bar_distributions(index:pd.Index, values:np.ndarray, title:str, xlabel:str, ylabel:str, path:str, percentage:Optional[bool]=False) -> None:
    "Plot bar distributions for different functions."

    plt.figure(figsize=(10, 5))

    if percentage:
        bars = plt.bar(index, values*100)
        plt.bar_label(bars, fmt="%.1f%%", padding=1)
        plt.ylim(0, 100)
        plt.yticks(np.arange(0, 101, 20))
    else:
        plt.bar(index, values)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(path, format="png", bbox_inches="tight")
    plt.tight_layout()
    plt.show()


def plot_helpful_scores(df:pd.DataFrame) -> None:
    "Plot distribution of helpful scores for reviews with different votes."

    for i in (df["total_votes_bin"].cat.categories.tolist()):
        sliced_df = df[df["total_votes_bin"] == i].copy()

        if i not in ["1", "2", "3", "4", "5"]:
            ### split scores into bins
            sliced_df = group_scores_into_bins(sliced_df)
            score_counts = sliced_df["helpful_score_bin"].value_counts().sort_index()

        else:
            score_counts = sliced_df["helpful_score"].value_counts().sort_index()

        # plot distribution of scores for reviews with i votes
        title  = f"Distribution of helpful scores for reviews with {i} votes ({len(sliced_df)} reviews)"
        xlabel = "Scores"
        ylabel = "Number of reviews"
        path =  f"Figures/distribution_helpful_scores_bins_{i}.png"
        plot_bar_distributions(score_counts.index.astype(str), score_counts.values, title, xlabel, ylabel, path)


def plot_individual_ratings(df:pd.DataFrame) -> None:
    "Plot distribution of helpful scores for reviews with different ratings."

    for i in sorted(df["overall"].unique()):
        sliced_df = df[df["overall"] == i].copy()
        score_counts = sliced_df["helpful_score_bin"].value_counts(normalize=True).sort_index()

        # plot distribution of scores for reviews with rating i
        title  = f"Distribution of helpful scores for reviews with rating {i} ({len(sliced_df)} reviews)"
        xlabel = "Scores"
        ylabel = "Percentage of reviews"
        path =  f"Figures/distribution_rating_{i}.png"
        plot_bar_distributions(score_counts.index, score_counts.values, title, xlabel, ylabel, path, percentage=True)


def plot_monthly_helpfulness(df:pd.DataFrame, window:int, min_reviews:int, min_votes:int) -> None:
    "Plot graph with monthly helpful scores over time."

    df["review_month_ts"] = df["review_month"].dt.to_timestamp()
    df["monthly_helpful_score_rolling_mean"] = df["monthly_helpful_score"].rolling(window=window, min_periods=1).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(df["review_month_ts"], df["monthly_helpful_score"], label="Monthly helpful score")
    plt.plot(df["review_month_ts"], df["monthly_helpful_score_rolling_mean"], label=f"{window}-month rolling mean")
    plt.grid(True, alpha=0.3)
    plt.title(f"Monthly helpful scores over time (min_reviews={min_reviews}, min_votes={min_votes})")
    plt.ylabel("Scores")
    plt.legend()
    plt.savefig(f"Figures/graph_monthly_helpfulness_mr_{min_reviews}_mv_{min_votes}.png", format="png", bbox_inches="tight")
    plt.tight_layout()
    plt.show()


def plot_bar_year_distributions(index:pd.Index, values:np.ndarray, title:str, ylabel:str, coloured:Optional[bool]=False) -> None:
    "Plot distribution of total votes over the years (optional colouring for test split)."

    plt.figure(figsize=(10, 5))

    bars = plt.bar(index, values)

    path = "Figures/distribution_total_votes_over_years.png"

    if coloured:
        ### highlight the last year (2014) for testing
        bars[-1].set_color("orange")

        ### get metrics for text box
        training_data = sum(values[:-1])
        test_data = values[-1]
        training_percentage = (training_data / sum(values)) * 100
        test_percentage = (test_data / sum(values)) * 100

        textstr = (
            f"Training data: {training_data} ({training_percentage:.1f}%) \n"
            f"Test data: {test_data} ({test_percentage:.1f}%)"
        )

        ### create text box
        ax = plt.gca()
        ax.text(
            x=0.02, y=0.96, s=textstr,
            transform=ax.transAxes,
            va="top", ha="left",
            ma="left",
            linespacing=1.6,
            bbox = dict(boxstyle="round", facecolor="white", alpha=1)
        )

        path = "Figures/distribution_total_votes_over_years_test.png"

    plt.bar_label(bars, padding=1)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(ticks=index, labels=[str(x) for x in index])
    plt.savefig(path, format="png", bbox_inches="tight")
    plt.tight_layout()
    plt.show()


def plot_token_length_histogram(df:pd.DataFrame, column:str, model:str) -> None:
    "Plot token length histogram of tokenized reviewText and/or summary."

    if "/" in model:
        model = model.split("/")[-1]

    plt.figure(figsize=(10, 5))

    if column == "review":
        max_length = 800
        plt.hist(df["review_encodings_length"], bins=40, range=(0, max_length))
        plt.title(f"Distribution of reviewText token length ({model})")
        path = f"Figures/distribution_review_encodings_length_{model}.png"

        textstr = (
            f"Maximum Length: {df['review_encodings_length'].max()}\n"
            f"Average Length: {int(df['review_encodings_length'].mean())}\n"
            f"Length > 512: {(df['review_encodings_length'] > 512).sum()}\n"
            f"Length > {str(max_length)}: {(df['review_encodings_length'] > max_length).sum()}"
        )

    elif column == "summary":
        max_length = 40
        plt.hist(df["summary_encodings_length"], bins=40, range=(0, max_length))
        plt.title(f"Distribution of summary token length ({model})")
        path = f"Figures/distribution_summary_encodings_length_{model}.png"

        textstr = (
            f"Maximum Length: {df['summary_encodings_length'].max()}\n"
            f"Average Length: {int(df['summary_encodings_length'].mean())}\n"
            f"Length > {str(max_length)}: {(df['summary_encodings_length'] > max_length).sum()}"
        )

    elif column == "both":
        max_length = 800
        both_columns = df["summary_encodings_length"] + df["review_encodings_length"]
        plt.hist(both_columns, bins=40, range=(0, max_length))
        plt.title(f"Distribution of reviewText+summary token length ({model})")
        path = f"Figures/distribution_both_encodings_length_{model}.png"

        textstr = (
            f"Maximum Length: {both_columns.max()}\n"
            f"Average Length: {int(both_columns.mean())}\n"
            f"Length > 512: {(both_columns > 512).sum()}\n"
            f"Length > {str(max_length)}: {(both_columns > max_length).sum()}"
        )

    ### create text box
    ax = plt.gca()
    ax.text(
        x=0.98, y=0.96, s=textstr,
        transform=ax.transAxes,
        va="top", ha="right",
        ma="left",
        linespacing=1.6,
        bbox = dict(boxstyle="round", facecolor="white", alpha=1)
    )
    
    plt.xlabel("Tokens")
    plt.ylabel("Number of reviews")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.savefig(path, format="png", bbox_inches="tight")
    plt.tight_layout()
    plt.show()