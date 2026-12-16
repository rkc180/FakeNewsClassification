import re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from matplotlib import axis
import pandas as pd
import matplotlib.pyplot as plt
from cleantext import clean
import nltk
from nltk.corpus import stopwords
import string

# nltk.download('stopwords')

def match_URL(text):
    pattern = re.compile(r"((https?:\/\/|www\.)\S+|(?!(?i:[A-Z]\.[A-Z][a-z]+(?:\b|$)))[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(\/\S*)?)")
    match = pattern.search(text)
    result = pattern.sub("<URL>", text) if match else text
    return result

def match_num(text):
    pattern = re.compile(r"(\$?)([-+]?\d+(?:[.,]\d+)?)")
    return pattern.sub(lambda m: m.group(1) + "<NUM>", text)

def match_email(text):
    pattern = re.compile(r"(?!.*\.\.)(?!.*@.*@)([A-Za-z\d!#$%&'*+\-\/=?^_`{|}~]+(?:\.[A-Za-z\d!#$%&'*+\-\/=?^_`{|}~]+)*)@([\dA-Za-z]+(?:-?[A-Za-z\d.]?)+)\.([A-Za-z]+)")
    match = pattern.search(text)
    result = pattern.sub("<EMAIL>", text) if match else text
    return result

def match_date(text):
    pattern = re.compile(r"(?i)((\d{1,2}[/-]\d{1,2}[/-]\d{4}))|(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[.]?\s\d{1,2},?\s\d{4})")
    match = pattern.search(text)
    result = pattern.sub("<DATE>", text) if match else text
    return result

def remove_whitespace(text):
    result = re.sub(r'\s+', ' ', text)
    return result

# helper function for applying a string-cleaning function to the content column of a copy of the original dataframe
# def clean_content_column(df, clean_function):
#     new_df = df.copy()  
#     new_df['content'] = new_df['content'].apply(clean_function)
#     return new_df

# Using the clean-text library
def clean_text(text):
    cleaned = match_date(text)
    cleaned = clean(
        text,
        fix_unicode=False,
        to_ascii=False,
        lower=True, ##
        no_line_breaks=True, ##
        no_urls=True, ##
        no_emails=True, ##
        no_phone_numbers=False,
        no_numbers=True, ##
        no_digits=False,
        no_currency_symbols=False,
        no_punct=True, ##
        replace_with_punct="",
        replace_with_url="|URL|",
        replace_with_email="|EMAIL|",
        replace_with_number="|NUM|",
        lang="en"
    )

    # Substitute all cominations of separator characters with a single space
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned

def tokenize_string(text):
    return nltk.word_tokenize(text)

def remove_stopwords(word_list):
    stop_words = set(stopwords.words('english'))
    return [word for word in word_list if word not in stop_words]

def stem(word_list):
    stemmer = nltk.stem.PorterStemmer()
    return [stemmer.stem(word) for word in word_list]

def composed_clean(text):
    return stem(remove_stopwords(tokenize_string(clean_text(text))))

def pipeline(column):
    return column.apply(lambda text: composed_clean(text))

def parallel_apply(df, func, num_partitions=4, num_workers=4):
    df_split = np.array_split(df, num_partitions)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(func, df_split))

    return pd.concat(results, ignore_index=True)


def get_unique_words_in_series_column(column):
    """Expects a column where each entry is a list of strings e.g a tokenized string"""
    return column.apply(lambda x: pd.Series(x).value_counts()).sum(axis=0) 

def total_unique_word_count(column):
    return len(get_unique_words_in_series_column(column))

def plot_top_words(column, word_amount):
    word_counts = get_unique_words_in_series_column(column)
    word_counts = word_counts.sort_values(ascending=False)

    top50 = word_counts.head(word_amount)

    plt.figure(figsize=(12, 8))
    top50.plot(kind="bar")
    plt.xlabel("Word")
    plt.ylabel("Frequency")
    plt.title("Top 50 Most Frequent Words")
    plt.xticks(rotation=45) 
    plt.tight_layout()
    plt.show()


