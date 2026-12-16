import sys
import pandas as pd

def process_liar(dataset):

    df_liar = pd.read_csv(dataset, sep='\t', header=None, quoting=3)

    # Rename columns according to the LIAR dataset documentation.
    # Column indices:
    # 0: ID, 1: label, 2: statement, 3: subject(s), 4: speaker, 5: speaker's job title,
    # 6: state info, 7: party, 8-13: credit history counts, 14: context.
    df_liar.columns = ['id', 'label', 'statement', 'subjects', 'speaker', 'speaker_job',
                'state_info', 'party', 'barely_true', 'false', 'half_true',
                'mostly_true', 'pants_on_fire', 'context']

    
    # We want the label column to be called "type" and the statement column to be "content".
    df_liar = df_liar.rename(columns={'label': 'type', 'statement': 'content'})

    # Convert the labels to binary.
    
    def convert_label(label):
        label_clean = label.lower().strip()  # remove any extra spaces
        if label_clean in ['true']:
            return 0  # reliable
        elif label_clean in ['false']:
            return 1  # fake
        # For anything else, return None to mark for removal
        else:
            return None

    df_liar['type'] = df_liar['type'].apply(convert_label)
    df_liar = df_liar.dropna(subset=['type'])

    print(f"Saving file liar_labelled.csv")
    df_liar.to_csv('liar_labelled.csv')

if __name__ == "__main__":
    process_liar(sys.argv[1])