import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import os
import sys
import nltk as nl
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from box_plot import create_category_density_boxplots , create_article_length_boxplot

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
from Cleaning.clean import clean_data

width = 75
padding = 10

def wordFreq(df):
    freq = {}
    for content in df['content']:
        for word in content:
            if word in freq:
                freq[word] += 1
            else:
                freq[word] = 1
    return freq

def get_sorted_word_freqs(file_basename):
    table = pq.ParquetFile(f"Data/tokenized_{file_basename}.parquet")
    chunks = []
    for batch in table.iter_batches(50_000):
        df_chunk = batch.to_pandas()  # Convert batch to Pandas DataFrame
        chunks.append(df_chunk)
    df = pd.concat(chunks, ignore_index=True)

    word_frequencies = wordFreq(df)
    sorted_word_freq = sorted(word_frequencies.items(), key=lambda item: item[1], reverse=True)
    vocab_df = pd.DataFrame(sorted_word_freq, columns=['word', 'frequency'])
    vocab_df.to_parquet(f"Data/sorted_vocab_tokenized_{file_basename}.parquet", index=False)

    df = pd.read_parquet(f"Data/removed_stopwords_{file_basename}.parquet", engine="pyarrow")
    print("Finished loading removed stopwords data")
    word_frequencies = wordFreq(df)
    sorted_word_freq = sorted(word_frequencies.items(), key=lambda item: item[1], reverse=True)
    print("Finished sorting word frequencies")
    vocab_df = pd.DataFrame(sorted_word_freq, columns=['word', 'frequency'])
    vocab_df.to_parquet(f"Data/sorted_vocab_removed_stopwords_{file_basename}.parquet", index=False)
    print("Finished saving sorted word frequencies")

    df = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet", engine="pyarrow")
    print("Finished loading stemmed data")
    word_frequencies = wordFreq(df)
    sorted_word_freq = sorted(word_frequencies.items(), key=lambda item: item[1], reverse=True)
    print("Finished sorting word frequencies")
    vocab_df = pd.DataFrame(sorted_word_freq, columns=['word', 'frequency'])
    vocab_df.to_parquet(f"Data/sorted_vocab_stemmed_{file_basename}.parquet", index=False)
    print("Finished saving sorted word frequencies")

def load_and_report_vocab_stats(file_basename):
    stemmed_vocab = pd.read_parquet(f"Data/sorted_vocab_stemmed_{file_basename}.parquet")
    tokenized_vocab = pd.read_parquet(f"Data/sorted_vocab_tokenized_{file_basename}.parquet")
    removed_stopwords_vocab = pd.read_parquet(f"Data/sorted_vocab_removed_stopwords_{file_basename}.parquet")
    tokenized_vocab_size = len(tokenized_vocab)
    removed_stopwords_vocab_size = len(removed_stopwords_vocab)
    stemmed_vocab_size = len(stemmed_vocab)

    stopwords_reduction_rate = (tokenized_vocab_size - removed_stopwords_vocab_size) / tokenized_vocab_size
    stemming_reduction_rate = (removed_stopwords_vocab_size - stemmed_vocab_size) / removed_stopwords_vocab_size

    print(f"Size of unique word vocabulary after tokenization: {tokenized_vocab_size}")
    print(f"Size of unique word vocabulary after stopwords removal: {removed_stopwords_vocab_size}")
    print(f"Reduction rate of vocabulary size after removing stopwords: {stopwords_reduction_rate:.2%}")
    print(f"Size of unique word vocabulary after stemming: {stemmed_vocab_size}")
    print(f"Reduction rate of vocabulary size after stemming: {stemming_reduction_rate:.2%}")
    
    return stemmed_vocab

def report_token_frequencies(stemmed_vocab):
    num_urls = stemmed_vocab.loc[stemmed_vocab['word'] == "|url|", "frequency"].iloc[0]
    dates = stemmed_vocab.loc[stemmed_vocab['word'] == "|date|", "frequency"].iloc[0]
    numbers = stemmed_vocab.loc[stemmed_vocab['word'] == "|num|", "frequency"].iloc[0]
    print(f"Number of urls: {num_urls}")
    print(f"Number of dates: {dates}")
    print(f"Number of numbers: {numbers}")
    
def get_domain_distributions(file_basename):
    df = pd.read_parquet(f"Data/cleaned_{file_basename}.parquet")
    top_num = 20
    title = f"Distribution over top-{top_num} domains with the most articles"

    domain_counts = df['domain'].value_counts()
    top_domains = domain_counts.head(top_num)
    domains, frequency = top_domains.index, top_domains.values

    print(f"{title}:")
    print(top_num)
    
    plt.figure(figsize=(15, 6))
    plt.bar(domains, frequency, color='blue', edgecolor='black')
    plt.tight_layout(pad=12.0)  
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.xlabel("Domain")
    plt.ylabel(f"Number of articles")
    plt.savefig(f"domain_distribution_{file_basename}.png")
    print(f"Saved the {title.lower()} as distribution_over_domains_{file_basename}.png")
    
def print_processing_metrics(df_stemmed):
    df_stemmed = df_stemmed[df_stemmed['content'].apply(len) > 0]
    print(f"Total number of articles: {len(df_stemmed)}")
    print(f"Mean length of articles: {df_stemmed['content'].apply(len).mean():.2f} words")
    print(f"Standard deviation of article lengths: {df_stemmed['content'].apply(len).std():.2f} words")
    print(f"Total number of unique words: {len(set(word for content in df_stemmed['content'] for word in content))}")
    print(f"Minimum length of articles: {df_stemmed['content'].apply(len).min()} words")
    print(f"25th percentile of article lengths: {df_stemmed['content'].apply(len).quantile(0.25)} words")
    print(f"Median length of articles: {df_stemmed['content'].apply(len).median()} words")
    print(f"75th percentile of article lengths: {df_stemmed['content'].apply(len).quantile(0.75)} words")
    print(f"Maximum length of articles: {df_stemmed['content'].apply(len).max()} words")
    
def non_trivial(file_basename, df_stemmed):
    # Distribution of article lengths
    article_lengths = df_stemmed['content'].apply(len)
    plt.hist(article_lengths, bins=300, color='blue', edgecolor='black')
    plt.xlabel('Article Length (words)')
    plt.ylabel('Frequency')
    plt.xlim(0, 4000)
    plt.title('Distribution of Article Lengths')
    plt.savefig(f"article_length_distribution_{file_basename}.png")
    print(f"Saved the distribution of article lengths as article_length_distribution_{file_basename}.png")

    long_articles = df_stemmed[df_stemmed['content'].apply(len) > 3500]
    print(f"Number of articles with more than 3500 words: {len(long_articles)}")
    long_articles.to_parquet(f"long_articles_{file_basename}.parquet", index=False)
    print(f"Saved articles with more than 3500 words to 'long_articles_{file_basename}.parquet'.")
    print("-"*width)

    print(f"Observation 1: Identify outliers in article lengths")
    Q1 = article_lengths.quantile(0.25)
    Q3 = article_lengths.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df_stemmed[(article_lengths < lower_bound) | (article_lengths > upper_bound)]
    print(f"Number of outlier articles based on length: {len(outliers)}")

    print("Observation 2: Check for articles with excessive URLs")
    excessive_urls = df_stemmed[df_stemmed['content'].apply(lambda x: str(x).count('|url|') > 5)]

    print(f"Number of articles with excessive URLs: {len(excessive_urls)}")

    print("Observation 3: Check for articles with excessive dates")
    excessive_dates = df_stemmed[df_stemmed['content'].apply(lambda x: str(x).count('|date|') > 5)]
    print(f"Number of articles with excessive dates: {len(excessive_dates)}")

    print("Observation 4: Check for articles with excessive numbers")
    excessive_numbers =df_stemmed[df_stemmed['content'].apply(lambda x: str(x).count('|num|') > 10)]
    print(f"Number of articles with excessive numbers: {len(excessive_numbers)}")

    print("Observation 5: Check for articles with high frequency of specific words")
    stemmed_vocab = pd.read_parquet(f"Data/sorted_vocab_stemmed_{file_basename}.parquet")
    high_freq_words = stemmed_vocab[stemmed_vocab['frequency'] > 1000]
    print(f"Number of words with frequency higher than 1000: {len(high_freq_words)}")

def get_pipeline_metrics(file_basename):
    stemmed_vocab=load_and_report_vocab_stats(file_basename)
    df_stemmed = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet", engine="pyarrow")
    print("-"*width)
    get_domain_distributions(file_basename)
    print("-"*width)
    report_token_frequencies(stemmed_vocab)
    print("-"*width)
    print_processing_metrics(df_stemmed)
    print("-"*width)
    non_trivial(file_basename,df_stemmed)
    print("-"*width)

def print_headline(title):
    print("")
    print("*"*width)
    print(f"{' '*padding}{title}{' '*padding}")
    print("*"*width)
    print("")

def print_subheadline(header):
    print("")
    print("="*width)
    print(f"{' '*padding}{header}{' '*padding} ")
    print("="*width)

def print_freqPlots(fileName, saveTo):
    df_stemmed_vocab = pd.read_parquet(fileName)
    top_10000_words = df_stemmed_vocab.head(10000)
    plt.figure(figsize=(12, 6))
    plt.bar(top_10000_words['word'], top_10000_words['frequency'], color='blue')
    plt.ylim(10**3, 3 * 10**7)
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    title_suffix = "stemmed" if "stemmed" in fileName else "tokenized"
    plt.title(f'Log scale of Top 10000 Most Frequent Words ({title_suffix})')
    plt.xticks([])
    plt.yscale('log')
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.savefig(saveTo)
    print(f"Saved the plot of the top 10000 most frequent words as {saveTo}")

def dotPlot(fileName, saveTo):
    df_stemmed_vocab = pd.read_parquet(fileName)
    top_10000_words = df_stemmed_vocab.head(10000)
    plt.figure(figsize=(12, 6))
    plt.scatter(top_10000_words['word'], top_10000_words['frequency'], color='blue')
    
    x = np.linspace(1, 10000, 10000) 
    slope = -1 
    intercept = 2.5 * 10**7 
    y = np.power(x, slope)  * intercept
    plt.plot(x, y, color='red', linestyle='--', label=f'Line with Slope = {slope}')

    plt.legend()
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    plt.title('Log-Log scale dot plot of Top 10000 Most Frequent Words')
    plt.xticks([])
    plt.xscale('log')
    plt.yscale('log')
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.savefig(saveTo)
    print(f"Saved the dot plot of the top 10000 most frequent words as {saveTo}")

def versus(df_stemmed, df_tokenized):
    # Prepare data for plotting
    top_10000_stemmed = df_stemmed.head(10000)
    top_10000_tokenized = df_tokenized.head(10000)

    # Create a dot plot showing both distributions
    plt.figure(figsize=(12, 6))
    plt.scatter(top_10000_stemmed['word'].index, top_10000_stemmed['frequency'], color='blue', label='Stemmed')
    plt.scatter(top_10000_tokenized['word'].index, top_10000_tokenized['frequency'], color='red', label='Tokenized')
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    plt.title('Log scale dot plot of Top 10000 Most Frequent Words (Stemmed vs Tokenized)')
    plt.xticks([])
    plt.ylim(10**3, 3 * 10**7)
    plt.yscale('log')
    plt.legend()
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.savefig("dot_plot_stemmed_vs_tokenized.png")
    print("Saved the dot plot of the top 10000 most frequent words (Stemmed vs Tokenized) as dot_plot_stemmed_vs_tokenized.png")

def getAllPlots(file_basename):
    stemmed_vocab = pd.read_parquet(f"Data/sorted_vocab_stemmed_{file_basename}.parquet")
    tokenized_vocab = pd.read_parquet(f"Data/sorted_vocab_tokenized_{file_basename}.parquet")
    versus(stemmed_vocab, tokenized_vocab)
    print_freqPlots(f"Data/sorted_vocab_stemmed_{file_basename}.parquet", "top_10000_words_stemmed.png")
    print_freqPlots(f"Data/sorted_vocab_tokenized_{file_basename}.parquet", "top_10000_words_tokens.png")
    dotPlot(f"Data/sorted_vocab_tokenized_{file_basename}.parquet", "dot_plot_tokens.png")

def first100words(df_stemmed, df_tokenized):
    print("First 100 sorted words in stemmed data:")
    for word in df_stemmed.head(100)['word']:
        print(word)

    print("First 100 sorted words in tokenized data:")
    for word in df_tokenized.head(100)['word']:
        print(word)

def counts(file_basename):
    # Read the stemmed data
    df_stemmed = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")

    # Count the number of URLs, dates, and numeric values in the content
    num_urls = df_stemmed['content'].apply(lambda x: list(x).count('|url|')).sum()
    num_dates = df_stemmed['content'].apply(lambda x: list(x).count('|date|')).sum()
    num_numbers = df_stemmed['content'].apply(lambda x: list(x).count('|num|')).sum()

    print(f"Total number of URLs in the content: {num_urls}")
    print(f"Total number of dates in the content: {num_dates}")
    print(f"Total number of numeric values in the content: {num_numbers}")

    # Filter out articles with a length of 0
    df_stemmed = df_stemmed[df_stemmed['content'].apply(len) > 0]
    # Calculate the length of all articles in the dataset
    article_lengths = df_stemmed['content'].apply(len)
    length_summary = article_lengths.describe().to_dict()
    print("Summary statistics for the length of all articles:")
    for key, value in length_summary.items():
        print(f"{key}: {value}")

    # Calculate the number of URLs, numbers, and dates in the stemmed data for each type per article
    stemmed_stats = df_stemmed[df_stemmed['content'].apply(len) > 0].groupby('type')['content'].apply(lambda x: pd.Series({        
        'num_urls_summary': x.apply(lambda y: y.tolist().count('|url|')).describe().to_dict(),
        'num_lengths_summary': x.apply(len).describe().to_dict(),
        'num_dates_summary': x.apply(lambda y: y.tolist().count('|date|')).describe().to_dict(),
        'num_numbers_summary': x.apply(lambda y: y.tolist().count('|num|')).describe().to_dict()
    })).reset_index()

    # Print the statistics
    for _, row in stemmed_stats.iterrows():
        print(f"{row['type']}: {row['level_1']}: {row['content']}")

def domainDist(file_basename):
    df_stemmed = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")
    domain_counts = df_stemmed['domain'].value_counts()
    print(f"Number of unique domains: {len(domain_counts)}")

    total_articles = len(df_stemmed)
    top_20_domains = domain_counts.head(25)
    domain_stats = []

    for domain, count in top_20_domains.items():
        domain_df = df_stemmed[df_stemmed['domain'] == domain]
        type_counts = domain_df['type'].value_counts(normalize=True) * 100
        domain_stats.append({
            'domain': domain,
            'total_articles': count,
            'percentage_of_total': (count / total_articles) * 100,
            'type_distribution': type_counts.to_dict()
        })

    table_data = []
    all_types = set()
    for stat in domain_stats:
        all_types.update(stat['type_distribution'].keys())

    headers = ["Domain", "Total Articles", "Percentage of Total Articles"] + list(all_types)
    for stat in domain_stats:
        row = [stat['domain'], stat['total_articles'], f"{stat['percentage_of_total']:.2f}%"]
        for type_ in all_types:
            row.append(f"{stat['type_distribution'].get(type_, 0):.2f}%")
        table_data.append(row)

    table_df = pd.DataFrame(table_data, columns=headers)
    print(table_df)

def density(file_basename):
    # Calculate the number of URLs, numbers, and dates in the stemmed data for each type per article
    df_stemmed = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")
    print("Loaded the stemmed data")
    stemmed_stats = df_stemmed.groupby('type')['content'].apply(lambda x: pd.Series({        
        'date_density': x.apply(lambda y: list(y).count('|date|') / len(y) if len(y) > 0 else 0).describe().to_dict(),
        'num_density': x.apply(lambda y: list(y).count('|num|') / len(y) if len(y) > 0 else 0).describe().to_dict(),
        'url_density': x.apply(lambda y: list(y).count('|url|') / len(y) if len(y) > 0 else 0).describe().to_dict(),
    })).reset_index()

    for index, row in stemmed_stats.iterrows():
        print(f"{row['type']}: {row['level_1']}: {row['content']}")

def timeOrder(file_basename):
    df_stemmed = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")
    print("Loaded the stemmed data")

    # Convert 'scraped_at' to datetime if it's not already
    df_stemmed['scraped_at'] = pd.to_datetime(df_stemmed['scraped_at'], errors='coerce')

    # Group by year and month
    df_stemmed['year_month'] = df_stemmed['scraped_at'].dt.to_period('M')
    grouped = df_stemmed.groupby('year_month').size()

    print("Counts per year and month:")
    print(grouped)
    
def create_density_boxplot(file_basename):
    print(f"\n--- Generating Density Boxplot for {file_basename} ---")
    try:
        # Load the stemmed data
        df_stemmed = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")
        print(f"Loaded stemmed data: Data/stemmed_{file_basename}.parquet")
    except FileNotFoundError:
        print(f"Error: File not found - Data/stemmed_{file_basename}.parquet")
        return
    except Exception as e:
        print(f"Error loading Parquet file: {e}")
        return

    # Calculate article length (number of words/tokens)
    # Ensure content is treated as a list for len()
    df_stemmed['length'] = df_stemmed['content'].apply(lambda x: len(list(x)) if isinstance(x, (list, np.ndarray)) else 0)

    # Filter out articles with zero length to avoid division by zero errors
    # Use .copy() to avoid SettingWithCopyWarning
    df_analysis = df_stemmed[df_stemmed['length'] > 0].copy()

    if len(df_analysis) == 0:
        print("Warning: No articles with length > 0 found. Cannot generate density plot.")
        return

    print(f"Analyzing {len(df_analysis)} articles with length > 0.")

    # --- Calculate Counts and Densities ---
    # Ensure content is treated as list for .count()
    print("Calculating token counts per article...")
    df_analysis['url_count'] = df_analysis['content'].apply(lambda x: list(x).count('|url|'))
    df_analysis['date_count'] = df_analysis['content'].apply(lambda x: list(x).count('|date|'))
    df_analysis['num_count'] = df_analysis['content'].apply(lambda x: list(x).count('|num|'))

    print("Calculating token densities per article...")
    df_analysis['url_density'] = df_analysis['url_count'] / df_analysis['length']
    df_analysis['date_density'] = df_analysis['date_count'] / df_analysis['length']
    df_analysis['num_density'] = df_analysis['num_count'] / df_analysis['length']

    # --- Prepare Data for Boxplot ---
    # Create a list of the density series/arrays for the boxplot function
    data_to_plot = [
        df_analysis['url_density'].dropna(), # Drop NA just in case (though filtering length > 0 should prevent it)
        df_analysis['date_density'].dropna(),
        df_analysis['num_density'].dropna()
    ]
    labels = ['URL Density', 'Date Density', 'Number Density']

    # --- Create Boxplot ---
    print("Generating plot...")
    plt.figure(figsize=(10, 7)) # Adjusted figure size for clarity
    # patch_artist=True allows filling boxes with color
    # showfliers=True (default) shows outliers. Set to False if outliers skew the view too much.
    boxplot = plt.boxplot(data_to_plot, labels=labels, patch_artist=True, showfliers=True)

    # Optional: Add colors to boxes for better distinction
    colors = ['skyblue', 'lightgreen', 'lightcoral']
    for patch, color in zip(boxplot['boxes'], colors):
        patch.set_facecolor(color)

    plt.title(f'Density Distribution of URL, Date, and Number Tokens\n({file_basename})', fontsize=14)
    plt.ylabel('Density (Token Count / Article Length)', fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.7) # Add horizontal grid lines
    # ----------------    
    # Add this line before plt.tight_layout() or plt.savefig()
    plt.yscale('log')
    plt.ylabel('Density (Token Count / Article Length) - Log Scale') # Update label
    plt.tight_layout() # Adjust layout to prevent labels overlapping
    # ----------------    

    # --- Save Plot ---
    save_filename = f"density_boxplot_{file_basename}.png"
    try:
        plt.savefig(save_filename)
        print(f"Successfully saved density boxplot as {save_filename}")
    except Exception as e:
        print(f"Error saving plot '{save_filename}': {e}")
    finally:
        # Close the plot figure to release memory, important if generating many plots
        plt.close()

def fake_news_vs_liar(file_basename):
    fake_news = pd.read_parquet(f"Data/final_{file_basename}.parquet")
    liar = pd.read_csv(f"Data/liar.csv")
    print("\nToken count statistics in Final:")
    print(fake_news["content"].apply(lambda x: len(str(x).split(sep=' '))).describe())
    print("Final[reliable] statistics:")
    print(fake_news["content"][fake_news["type"] == "reliable"].apply(lambda x: len(str(x).split(sep=' '))).describe())
    print("Final[fake] statistics:")
    print(fake_news["content"][fake_news["type"] == "fake"].apply(lambda x: len(str(x).split(sep=' '))).describe())

    print("\n\nBalance of LIAR labels:")
    reliable_count = liar[liar["type"] == "reliable"].size
    fake_count = liar[liar["type"] == "fake"].size
    total_count = reliable_count + fake_count
    print(f"Of {total_count} entries, {reliable_count/total_count * 100:.2f}% are reliable and {fake_count/total_count * 100:.2f}% are fake")
    print("\nToken count statistics in LIAR data")
    print(liar["content"].apply(lambda x: len(str(x).split(sep=' '))).describe())
    print("LIAR[reliable] statistics:")
    print(liar["content"][liar["type"] == "reliable"].apply(lambda x: len(str(x).split(sep=' '))).describe())
    print("LIAR[fake] statistics:")
    print(liar["content"][liar["type"] == "fake"].apply(lambda x: len(str(x).split(sep=' '))).describe())

def lengthFakeOther(file_basename):
    df = pd.read_parquet(f"Data/stemmed_{file_basename}.parquet")
    print("Loaded the stemmed data")

    # Filter the data to include only 'reliable' and 'fake' categories
    df = df[df['type'].isin(['reliable', 'fake', 'conspiracy'])]
    # Set 'conspiracy' type to 'fake'
    df.loc[df['type'].isin(['conspiracy', 'fake']), 'type'] = 'fake & conspiracy'
    # Calculate article lengths and add as a new column
    df["article_length"] = df["content"].apply(len)

    # Filter data for 'fake' and 'reliable' categories
    fake_lengths = df[df["type"] == "fake & conspiracy"]["article_length"]
    reliable_lengths = df[df["type"] == "reliable"]["article_length"]

    # Plot histograms
    plt.figure(figsize=(8,6))
    plt.hist(fake_lengths, bins=500, alpha=0.6, label="Fake & Conspiracy", color='red')
    plt.hist(reliable_lengths, bins=500, alpha=0.6, label="Reliable", color='blue')

    # Labels and title
    plt.xlabel("Article Length")
    plt.ylabel("Frequency")
    plt.xlim(0, 2000)
    plt.title("Article Length Distribution: Fake vs. Reliable vs Conspiracy")
    plt.legend()
    plt.savefig("article_length_distribution_fake_vs_reliable.png")
    print("Saved the plot as article_length_distribution_fake_vs_reliable.png")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python data_exploration.py <file_basename>")
        sys.exit(1)


    file_basename = sys.argv[1]
    valid_extension = ".csv"

    if not file_basename.lower().endswith(valid_extension):
        print(f"Error: The file must be a .csv file")
        sys.exit(1)

    file_basename = file_basename.replace(".csv", "")

    
    print(f"Running exploration for: {file_basename}") # Keep minimal feedback

    get_pipeline_metrics(file_basename)

    getAllPlots(file_basename)
    counts(file_basename)
    domainDist(file_basename)
    density(file_basename)
    timeOrder(file_basename)
    fake_news_vs_liar(file_basename)
    lengthFakeOther(file_basename)

    create_category_density_boxplots(
        file_basename,
        category_col='type',
        density_scale='symlog',
        show_fliers=True,
        linthresh=0.001
    )
    create_article_length_boxplot(
        file_basename,
        category_col='type',
        length_scale='symlog',
        show_fliers=True,
        linthresh=480
    )

    print(f"Finished exploration for: {file_basename}") # Minimal feedback
