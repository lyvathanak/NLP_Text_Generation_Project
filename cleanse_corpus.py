import re

def cleanse_corpus(input_file, output_file):
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Error: {input_file} not found. Ensure the file is in the same folder.")
        return

    # 1. Remove metadata tags (e.g., HTML/XML-like tags such as <ref>...</ref>)
    # These are not part of the actual natural language text
    cleansed = re.sub(r'<[^>]+>', '', content)

    # 2. Remove Wikipedia citation brackets like [2] or [12]
    # This prevents the model from treating [2] as a word
    cleansed = re.sub(r'\[\d+\]', '', cleansed)

    # 3. Standardize Case (Lowercasing)
    cleansed = cleansed.lower()

    # 4. Remove special characters but keep basic punctuation
    # Raw string r'' prevents the SyntaxError you encountered
    cleansed = re.sub(r'[^a-z0-9\s.,?!]', '', cleansed)

    # 5. Normalize whitespace
    cleansed = re.sub(r'\s+', ' ', cleansed).strip()

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(cleansed)
    
    print(f"Success! {output_file} created.")
    return cleansed

# Run the cleaning
cleanse_corpus('raw_corpus.txt', 'cleansed_corpus.txt')