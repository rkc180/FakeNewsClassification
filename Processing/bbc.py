from processing import *
import pandas as pd
import nltk as nl
import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
from Cleaning.clean import clean_data

def pipelineFromURL(df):
    clean_data(df)
    df['content'] = df['content'].apply(nl.word_tokenize)
    stop_words = set(stopwords.words('english'))
    df['content'] = df['content'].apply(lambda x: [word for word in x if word not in stop_words])
    df['content'] = df['content'].apply(lambda x: [nl.PorterStemmer().stem(word) for word in x])
    df.to_parquet("Data/processed_bbc_articles.parquet", index=False)
    print("Finished processing the BBC data")

def get_processed_bbc_data():
    df_bbc = pd.read_csv("Data/scraped_bbc_articles.csv")
    df_bbc.rename(columns={'text': 'content'}, inplace=True)
    df_bbc.rename(columns={'link': 'url'}, inplace=True)
    df_bbc.rename(columns={'author': 'authors'}, inplace=True)
    df_bbc.rename(columns={'headline': 'title'}, inplace=True)
    df_bbc.rename(columns={'published_date': 'scraped_at'}, inplace=True) # Closes to correct date.
    df_bbc.dropna(subset=['content'], inplace=True)
    df_bbc['domain'] = 'bbc.com'
    df_bbc['type'] = 'reliable'
    pipelineFromURL(df_bbc)

def get_mergedWithBBC_dataset():
    df = pd.read_parquet("Data/final_data.parquet")
    bbc_df = pd.read_parquet("Data/processed_bbc_articles.parquet")
    bbc_df['content'] = df['content'].apply(lambda x: ' '.join(x))
    df = pd.concat([df, bbc_df], ignore_index=True)
    df.to_parquet("Data/merged_with_bbc_final.parquet")