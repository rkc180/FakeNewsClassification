from numbers import Number
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def create_category_density_boxplots(file_basename, category_col='type', density_scale='symlog', linthresh=0.001, data_dir="Data", show_fliers=True):
    print(f"\n--- Generating Category Density Boxplots for {file_basename} ---")
    filepath = f"{data_dir}/stemmed_{file_basename}.parquet"
    try:
        df_stemmed = pd.read_parquet(filepath)
        print(f"Loaded stemmed data: {filepath}")
    except FileNotFoundError:
        print(f"Error: File not found - {filepath}")
        return
    except Exception as e:
        print(f"Error loading Parquet file '{filepath}': {e}")
        return

    if category_col not in df_stemmed.columns:
        print(f"Error: Category column '{category_col}' not found in the DataFrame.")
        return

    df_stemmed['length'] = df_stemmed['content'].apply(lambda x: len(list(x)) if isinstance(x, (list, np.ndarray)) else 0)
    df_analysis = df_stemmed[df_stemmed['length'] > 0].copy()

    if len(df_analysis) == 0:
        print("Warning: No articles with length > 0 found. Cannot generate density plots.")
        return

    placeholder = 'Missing' 
    df_analysis[category_col] = df_analysis[category_col].fillna(placeholder)
    print(f"Filled potential missing values in '{category_col}' with '{placeholder}'.")

    print("Calculating densities...")
    df_analysis['url_count'] = df_analysis['content'].apply(lambda x: list(x).count('|url|'))
    df_analysis['date_count'] = df_analysis['content'].apply(lambda x: list(x).count('|date|'))
    df_analysis['num_count'] = df_analysis['content'].apply(lambda x: list(x).count('|num|'))

    df_analysis['url_density'] = df_analysis['url_count'] / df_analysis['length']
    df_analysis['date_density'] = df_analysis['date_count'] / df_analysis['length']
    df_analysis['num_density'] = df_analysis['num_count'] / df_analysis['length']

    categories = sorted(df_analysis[category_col].unique())
    print(f"Found categories: {categories}")

    df_analysis = df_analysis[df_analysis[category_col] != '2018-02-10 13:43:39.521661']
    url_data_by_category = [df_analysis[df_analysis[category_col] == cat]['url_density'].dropna() for cat in categories]
    num_data_by_category = [df_analysis[df_analysis[category_col] == cat]['num_density'].dropna() for cat in categories]

    density_data = {
        'URL': url_data_by_category,
        'Number': num_data_by_category
    }
    density_titles = {
        'URL': 'URL Density by Category',
        # 'Date': 'Date Density by Category',
        'Number': 'Number Density by Category'
    }

    n_density_types = len(density_data)
    fig, axes = plt.subplots(n_density_types, 1, figsize=(12, 6 * n_density_types), sharex=False)

    if n_density_types == 1: 
         axes = [axes] 

    for i, (dtype, data) in enumerate(density_data.items()):
        if dtype == "URL":
            linthresh = 0.005
        elif dtype == "Number": 
            linthresh = 0.03
            
        ax = axes[i]
        valid_data = [d for d in data if not d.empty]
        valid_indices = [idx for idx, d in enumerate(data) if not d.empty]
        valid_categories = [categories[idx] for idx in valid_indices]

        if not valid_data:
            ax.text(0.5, 0.5, f'No data for {dtype}', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(density_titles[dtype], fontsize=13)
            continue

        bp = ax.boxplot(valid_data, labels=valid_categories, patch_artist=True, showfliers=show_fliers, widths=0.6)

        ax.set_title(density_titles[dtype], fontsize=13)
        ax.tick_params(axis='x', rotation=45, labelsize=10, labelright=False)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        scale_label_map = {
            'log': f'{dtype} Density (Log Scale)',
            'symlog': f'{dtype} Density (Symlog Scale, linthresh={linthresh})',
            'linear': f'{dtype} Density (Linear Scale)'
        }
        ylabel = scale_label_map.get(density_scale, scale_label_map['linear'])

        try:
            if density_scale == 'symlog':
                 ax.set_yscale(density_scale, linthresh=linthresh)
            elif density_scale == 'log':
                 ax.set_yscale(density_scale)
            else:
                 ax.set_yscale('linear')
            ax.set_ylabel(ylabel, fontsize=10)
        except ValueError as e:
            print(f"Warning: Could not set y-scale to '{density_scale}' for {dtype}. Using linear. Error: {e}")
            ax.set_yscale('linear')
            ax.set_ylabel(scale_label_map['linear'], fontsize=10)

        for j, cat_label in enumerate(valid_categories):
             original_index = categories.index(cat_label)
             cat_data = data[original_index]
             count = len(cat_data) 

             try:
                 if show_fliers and len(bp['fliers'][j].get_ydata()) > 0:
                     y_pos = max(bp['fliers'][j].get_ydata())
                 else:
                     y_pos = bp['whiskers'][j*2+1].get_ydata()[1] 

                 ax_min, ax_max = ax.get_ylim()
                 if density_scale == 'log':
                     y_pos = y_pos * 1.5
                     y_pos = y_pos + (ax_max - ax_min) * 0.03 

                 y_pos = max(y_pos, ax_min)
                 y_pos = min(y_pos, ax_max) if density_scale != 'log' else y_pos 

             except (IndexError, ValueError):
                 y_pos = ax.get_ylim()[1] * 0.95

             if np.isfinite(y_pos) and (y_pos > 0 or density_scale != 'log'):
                 ax.text(j + 1, y_pos, f'n={count}', ha='center', va='bottom', fontsize=8, color='gray')

    fig.suptitle(f'Token Densities by Category ({file_basename})', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    save_filename = f"category_density_boxplots_{file_basename}.png"
    try:
        plt.savefig(save_filename)
        print(f"Successfully saved category density boxplots as {save_filename}")
    except Exception as e:
        print(f"Error saving plot '{save_filename}': {e}")
    finally:
        plt.close(fig)

def create_article_length_boxplot(file_basename, category_col='type', length_scale='symlog', linthresh=100, data_dir="Data", show_fliers=True, figsize=(12, 7)):
    print(f"\n--- Generating Article Length Boxplot by Category for {file_basename} ---")
    filepath = f"{data_dir}/stemmed_{file_basename}.parquet"
    try:
        df_stemmed = pd.read_parquet(filepath)
        print(f"Loaded stemmed data: {filepath}")
    except FileNotFoundError:
        print(f"Error: File not found - {filepath}")
        return
    except Exception as e:
        print(f"Error loading Parquet file '{filepath}': {e}")
        return

    if category_col not in df_stemmed.columns:
        print(f"Error: Category column '{category_col}' not found in the DataFrame.")
        return

    df_stemmed['length'] = df_stemmed['content'].apply(lambda x: len(list(x)) if isinstance(x, (list, np.ndarray)) else 0)
    df_analysis = df_stemmed[df_stemmed['length'] > 0].copy() 

    if len(df_analysis) == 0:
        print("Warning: No articles with length > 0 found. Cannot generate length plot.")
        return

    placeholder = 'Missing'
    df_analysis[category_col] = df_analysis[category_col].fillna(placeholder)
    print(f"Filled potential missing values in '{category_col}' with '{placeholder}'.")

    df_analysis = df_analysis[df_analysis[category_col] != '2018-02-10 13:43:39.521661']

    categories = sorted(df_analysis[category_col].unique())
    print(f"Found categories for length plot: {categories}")

    length_data_by_category = [df_analysis[df_analysis[category_col] == cat]['length'].dropna() for cat in categories]

    valid_data = [d for d in length_data_by_category if not d.empty]
    valid_indices = [idx for idx, d in enumerate(length_data_by_category) if not d.empty]
    valid_categories = [categories[idx] for idx in valid_indices]

    if not valid_data:
        print(f"Warning: No valid data found for any category in '{category_col}'. Cannot generate plot.")
        return

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    bp = ax.boxplot(valid_data, labels=valid_categories, patch_artist=True, showfliers=show_fliers, widths=0.6)

    title = f'Article Length Distribution by {category_col.capitalize()} ({file_basename})'
    ax.set_title(title, fontsize=14)
    ax.tick_params(axis='x', rotation=45, labelsize=10, labelright=False)
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    scale_label_map = {
        'log': 'Article Length (Log Scale, >0)',
        'symlog': f'Article Length (Symlog Scale, linthresh={linthresh})',
        'linear': 'Article Length (Words/Tokens, >=0)'
    }
    ylabel = scale_label_map.get(length_scale, scale_label_map['linear'])

    try:
        current_bottom, current_top = ax.get_ylim() 

        if length_scale == 'symlog':
            ax.set_yscale(length_scale, linthresh=abs(linthresh))
            ax.set_ylim(bottom=0, top=current_top)
            ylabel = scale_label_map['symlog'] 

        elif length_scale == 'log':
            if all(d.min() > 0 for d in valid_data if not d.empty):
                ax.set_yscale(length_scale)
                ax.set_ylim(bottom=max(0.5, current_bottom) , top=current_top) 
                ylabel = scale_label_map['log']
            else:
                print("Warning: Data contains non-positive values, cannot use 'log' scale. Using 'symlog'.")
                ax.set_yscale('symlog', linthresh=abs(linthresh))
                ax.set_ylim(bottom=0, top=current_top) 
                ylabel = scale_label_map['symlog']
                length_scale = 'symlog'
        else: 
            ax.set_yscale('linear')
            ax.set_ylim(bottom=0, top=current_top)
            ylabel = scale_label_map['linear']

        ax.set_ylabel(ylabel, fontsize=12)

        new_bottom, _ = ax.get_ylim()
        ax.set_ylim(bottom=new_bottom, top=current_top)

    except ValueError as e:
        print(f"Warning: Could not set y-scale to '{length_scale}'. Using linear. Error: {e}")
        ax.set_yscale('linear')
        ax.set_ylim(bottom=0)
        ax.set_ylabel(scale_label_map['linear'], fontsize=12)

    for i, cat_label in enumerate(valid_categories):
        original_index = categories.index(cat_label)
        cat_data = length_data_by_category[original_index]
        count = len(cat_data)

        try:
            if show_fliers and len(bp['fliers'][i].get_ydata()) > 0:
                y_pos = max(bp['fliers'][i].get_ydata())
            else:
                y_pos = bp['whiskers'][i*2+1].get_ydata()[1]

            ax_min, ax_max = ax.get_ylim()
            offset = (ax_max - ax_min) * 0.03 
            y_pos += offset

            if length_scale != 'log':
                y_pos = min(y_pos, ax_max)
            y_pos = max(y_pos, ax_min)

        except (IndexError, ValueError):
            y_pos = ax.get_ylim()[1] * 0.95

        if np.isfinite(y_pos) and (y_pos > ax_min or length_scale != 'log'): 
            ax.text(i + 1, y_pos, f'n={count}', ha='center', va='bottom', fontsize=8, color='gray')

    plt.tight_layout()

    save_filename = f"article_length_boxplot_{file_basename}_by_{category_col}.png"
    try:
        plt.savefig(save_filename)
        print(f"Successfully saved article length boxplot as {save_filename}")
    except Exception as e:
        print(f"Error saving plot '{save_filename}': {e}")
    finally:
        plt.close(fig)