import pandas as pd
from cleantext import clean
import re
from collections import Counter
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from util import process_parallel_csv_to_parquet

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\b(?:jan\.|feb\.|mar\.|apr\.|may\.|jun\.|jul\.|aug\.|sep\.|oct\.|nov\.|dec\.|january|february|march|april|may|june|july|august|september|october|november|december) ?(0?[1-9]|[12][0-9]|3[01])(?:, (\d{4}))\b', '|DATE|', text)
    text = re.sub(r'\b(0?[1-9]|[12][0-9]|3[01])/(0?[1-9]|1[0-2])/\d{4}\b', '|DATE|', text) # European date format DD/MM/YY
    text = re.sub(r'\b(0?[1-9]|1[0-2])/(0?[1-9]|[12][0-9]|3[01])/\d{4}\b', '|DATE|', text) # American date format: MM/DD/YY
    text = clean(text,
    fix_unicode=True,               # fix various unicode errors
    to_ascii=True,                  # transliterate to closest ASCII representation
    lower=True,                     # lowercase text
    no_line_breaks=False,            # fully strip line breaks as opposed to only normalizing them
    no_urls=True,                  # replace all URLs with a special token
    no_emails=True,                # replace all email addresses with a special token
    no_phone_numbers=True,         # replace all phone numbers with a special token
    no_numbers=True,               # replace all numbers with a special token
    no_digits=False,                # replace all digits with a special token
    no_currency_symbols=True,      # replace all currency symbols with a special token
    no_punct=True,                 # remove punctuations
    replace_with_punct="",         # instead of removing punctuations you may replace them
    replace_with_url="|URL|",
    replace_with_email="|EMAIL|",
    replace_with_phone_number="|PHONE|",
    replace_with_number="|NUM|",
    replace_with_digit="|DIGIT|",
    replace_with_currency_symbol="|CUR|",
    lang="en"                       # set to 'de' for German special handling
    )
    return text

def clean_data(data_frame:pd.DataFrame):
    data_frame.dropna(inplace=True, subset=["content"])
    data_frame['content'] = data_frame['content'].apply(clean_text)
    return data_frame

def print_cleaning_metrics(data):
    df = pd.read_csv(data)
    print("======== Cleaning Metrics ========")

    unique_words_before = set(df['content'].apply(lambda x: str(x).split()).explode())
    word_counts_before = Counter(" ".join(df['content'].apply(str)).split())
    sorted_word_counts_before = sorted(word_counts_before.items(), key=lambda x: x[1], reverse=True)

    clean_data(df)
    unique_words_after = set(df['content'].apply(lambda x: str(x).split()).explode())
    word_counts_after = Counter(" ".join(df['content'].apply(str)).split())
    sorted_word_counts_after = sorted(word_counts_after.items(), key=lambda x: x[1], reverse=True)

    print(f"Total words before cleaning: {len(unique_words_before)}")
    print(f"Total words after cleaning: {len(unique_words_after)}")

    print("\n")
    print("Word frequencies (RAW DATA):")
    for word, count in sorted_word_counts_before[:20]:
        print(f"{word}: {count}")
    
    print("\n")
    print("Word frequencies (CLEANED DATA):")
    for word, count in sorted_word_counts_after[:20]:
        print(f"{word}: {count}")

if __name__ == "__main__":
    print_cleaning_metrics("news_sample.csv")
