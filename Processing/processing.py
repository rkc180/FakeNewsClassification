import sys
import os

import joblib

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
from Cleaning.clean import clean_data
import pandas as pd
import nltk as nl
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
import numpy as np
import ast
import pyarrow as pa
import pyarrow.parquet as pq

from bbc import *
from data_exploration import *

from util import process_parallel_parquet_to_parquet, process_parallel_csv_to_parquet

def tokenize_data(df):
    df = df.to_pandas()
    df["content"] = df["content"].apply(nl.word_tokenize)
    return df

def remove_stopwords_in_data(df):
    df = df.to_pandas()
    stop_words = set(stopwords.words("english"))
    df["content"] = df["content"].apply(
        lambda x: [word for word in x if word not in stop_words]
    )
    return df

def stem_data(df):
    df = df.to_pandas()
    df["content"] = df["content"].apply(
        lambda x: [nl.PorterStemmer().stem(word) for word in x]
    )
    return df

def group_labels_dataset(file_basename):
    df = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")
    df.dropna(subset=["type"], inplace=True)
    types = df["type"].value_counts(dropna=False)
    print(types)

    fake_labels = {"fake", "conspiracy", "junksci"}
    reliable_labels = {"reliable"}
    drop_labels = {
        "unknown",
        "political",
        "clickbait",
        "hate",
        "2018-02-10 13:43:39.521661",
        "unreliable",
        "None",
        "bias",
        "satire",
        "rumor",
    }

    print("Before dropping labels")
    df = df[~df["type"].isin(drop_labels)]
    df["type"] = df["type"].apply(lambda x: "fake" if x in fake_labels else "reliable")

    print(df["type"].value_counts(normalize=True))

    print("now list of string to string")
    df["content"] = df["content"].apply(lambda x: " ".join(x))
    df.to_parquet(f"Data/final_{file_basename}.parquet")

def LiarTestData():
    test_df_new = pd.read_csv("Data/test.tsv", sep="\t")
    test_df_new = test_df_new.iloc[:, [1, 2]]
    test_df_new.columns = ["type", "content"]
    print("processing new data")

    clean_data(test_df_new)
    test_df_new["content"] = test_df_new["content"].apply(nl.word_tokenize)
    stop_words = set(stopwords.words("english"))
    test_df_new["content"] = test_df_new["content"].apply(
        lambda x: [word for word in x if word not in stop_words]
    )
    test_df_new["content"] = test_df_new["content"].apply(
        lambda x: [nl.PorterStemmer().stem(word) for word in x]
    )

    test_df_new.dropna(subset=["type"], inplace=True)
    test_df_new.dropna(subset=["content"], inplace=True)
    test_df_new["content"] = test_df_new["content"].apply(lambda x: " ".join(x))
    print(test_df_new["type"].value_counts())

    # Replace 'false' with 'fake' and 'true' with 'reliable'
    test_df_new["type"] = test_df_new["type"].replace(
        {
            "false": "fake",
            "true": "reliable",
            "mostly-true": "reliable",
            "pants-fire": "fake",
        }
    )
    # Filter the dataframe to keep only rows where 'type' is 'fake' or 'reliable'
    test_df_new = test_df_new[test_df_new["type"].isin(["fake", "reliable"])]
    print(test_df_new["type"].value_counts())
    test_df_new.to_csv("Data/liar.csv", index=False)

def get_all_files(file_basename: str):
    raw_data = pd.read_csv(f"Data/{file_basename}.csv", dtype=str)
    raw_data["order_index"]  = raw_data.index # Add dataframe index as column
    raw_data.to_csv(f"Data/indexed_{file_basename}.csv", index=False)
    del raw_data

    print("cleaning data")
    process_parallel_csv_to_parquet(
        f"Data/indexed_{file_basename}.csv",
        f"Data/cleaned_{file_basename}.parquet",
        clean_data,
        chunk_size=4000,
    )
    print("tokenizing data")
    process_parallel_parquet_to_parquet(
        f"Data/cleaned_{file_basename}.parquet",
        f"Data/tokenized_{file_basename}.parquet",
        tokenize_data,
        chunk_size=3500,
    )
    print("removing stopwords from data")
    process_parallel_parquet_to_parquet(
        f"Data/tokenized_{file_basename}.parquet",
        f"Data/removed_stopwords_{file_basename}.parquet",
        remove_stopwords_in_data,
        chunk_size=4000,
    )
    print("stemming data")
    process_parallel_parquet_to_parquet(
        f"Data/removed_stopwords_{file_basename}.parquet",
        f"Data/stemmed_{file_basename}.parquet",
        stem_data,
        chunk_size=4000,
    )

    print("grouping labels")
    group_labels_dataset(file_basename)

    print("\nsorting data by order of the raw data")
    stemmed_data = pd.read_parquet(f"Data/final_{file_basename}.parquet")
    # casting somehow necessary to sort order_index values as integers
    stemmed_data["order_index"] = pd.to_numeric(stemmed_data["order_index"], downcast="integer")
    stemmed_data.sort_values(by="order_index", inplace=True)
    print(f"Stemmed data in original order: {stemmed_data['order_index'].is_monotonic_increasing}\n")
    if not file_basename == "news_sample":
        stemmed_data.to_parquet(f"Data/final_data.parquet", index=False)
    else:
        stemmed_data.to_parquet(f"Data/final_{file_basename}.parquet", index=False)
    del stemmed_data

    if not file_basename.startswith("news_sample"):
        print("merging with BBC dataset")
        get_processed_bbc_data()
        get_mergedWithBBC_dataset()
        get_sorted_word_freqs(file_basename)

        LiarTestData()
    else:
        get_sorted_word_freqs(file_basename)

if __name__ == "__main__":
    nl.download("punkt_tab", quiet=True)
    nl.download("stopwords", quiet=True)

    get_all_files("news_sample")

    if len(sys.argv) != 2:
        print("Usage: SplitData object that contains vectorized splits as .pkl file, and model as .pkl file>")
        sys.exit(1)
        
    file_path_data = sys.argv[1]
    valid_extension = ".csv"

    if not file_path_data.lower().endswith(valid_extension):
        print(f"Error: The file must be a .csv file")
        sys.exit(1)

    filename = file_path_data.replace(".csv", "")
    get_all_files(filename)
