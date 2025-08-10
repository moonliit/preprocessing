# This file was used for generating the emoji translations csv file used by the preprocessor

import emoji
import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm

def build_emoji_translation_dataset():
    # All emoji and their descriptions from the emoji library
    emoji_dict = emoji.EMOJI_DATA

    dataset = []

    for emj in tqdm(emoji_dict.keys(), desc="Processing emojis", unit="emoji"):
        # Step 1: Get the English description
        english_desc = emoji.demojize(emj)

        # Step 2: Clean it (remove ":" and replace "_" with spaces)
        cleaned_desc = english_desc.strip(":").replace("_", " ")

        # Step 3: Translate to Spanish and Portuguese
        try:
            spanish_desc = GoogleTranslator(source='en', target='es').translate(cleaned_desc)
            portuguese_desc = GoogleTranslator(source='en', target='pt').translate(cleaned_desc)
        except Exception as e:
            print(f"Translation failed for {emj}: {e}")
            spanish_desc, portuguese_desc = None, None

        # Step 4: Store data
        dataset.append({
            "emoji": emj,
            "description_en": cleaned_desc,
            "description_es": spanish_desc,
            "description_pt": portuguese_desc
        })

    # Step 5: Convert to DataFrame and save
    df = pd.DataFrame(dataset)
    df.to_csv("emoji_translations.csv", index=False, encoding="utf-8")
    print(f"✅ Dataset saved to emoji_translations.csv with {len(df)} entries.")

def retry_missing_translations(csv_path):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Track how many fixes are needed
    missing_rows = df[df[['description_es', 'description_pt']].isnull().any(axis=1)]
    print(f"🔍 Found {len(missing_rows)} rows with missing translations.")

    # Loop over missing entries with tqdm
    for idx, row in tqdm(missing_rows.iterrows(), total=len(missing_rows), desc="Retrying translations"):
        try:
            if pd.isna(row['description_es']):
                df.at[idx, 'description_es'] = GoogleTranslator(source='en', target='es').translate(row['description_en'])
            if pd.isna(row['description_pt']):
                df.at[idx, 'description_pt'] = GoogleTranslator(source='en', target='pt').translate(row['description_en'])
        except Exception as e:
            print(f"⚠️ Translation failed again for {row['emoji']}: {e}")

    # Save updated file
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"✅ Finished retrying translations. Saved to {csv_path}")

if __name__ == "__main__":
    # build_emoji_translation_dataset()
    retry_missing_translations("emoji_translations.csv")