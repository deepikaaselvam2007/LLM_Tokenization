import pandas as pd
from transformers import BertTokenizer, GPT2Tokenizer

df = pd.read_csv(
    r"C:\Users\DEEPIKA SELVAM\OneDrive\Desktop\LLM_Tokenization\dataset\clean_text.csv"
)

print(df)

texts = df["Clean_Text"].dropna().tolist()

print("Number of texts:", len(texts))

text = texts[0]

print("Original Text:")
print(text)

bert = BertTokenizer(
    vocab_file=r"D:\bert_tokenizer\vocab.txt"
)

print("BERT tokenizer loaded")

bert_tokens = bert.tokenize(text)

print("BERT TOKENS:")
print(bert_tokens)

bert_ids = bert.encode(
    text,
    add_special_tokens=True
)

print("BERT TOKEN IDS:")
print(bert_ids)

bert_decode = bert.decode(bert_ids)

print("BERT DECODED TEXT:")
print(bert_decode)

gpt2 = GPT2Tokenizer(
    vocab_file=r"D:\gpt2_tokenizer\vocab.json",
    merges_file=r"D:\gpt2_tokenizer\merges.txt"
)

print("GPT-2 tokenizer loaded")

gpt2_tokens = gpt2.tokenize(text)

print("GPT-2 TOKENS:")
print(gpt2_tokens)

gpt2_ids = gpt2.encode(
    text,
    add_special_tokens=False
)

print("GPT-2 TOKEN IDS:")
print(gpt2_ids)

gpt2_decode = gpt2.decode(gpt2_ids)

print("GPT-2 DECODED TEXT:")
print(gpt2_decode)

print("Original:", text)

print("BERT TOKENS:")
print(bert_tokens)

print("GPT-2 TOKENS:")
print(gpt2_tokens)

print("BERT TOKEN COUNT:", len(bert_tokens))

print("GPT-2 TOKEN COUNT:", len(gpt2_tokens))

results = []

for text in texts:
    b_tokens = bert.tokenize(text)
    g_tokens = gpt2.tokenize(text)

    results.append({
        "Original Text": text,
        "BERT Tokens": " ".join(b_tokens),
        "GPT-2 Tokens": " ".join(g_tokens),
        "BERT Count": len(b_tokens),
        "GPT-2 Count": len(g_tokens)
    })

comparison = pd.DataFrame(results)

print(comparison)

comparison.to_csv(
    r"C:\Users\DEEPIKA SELVAM\OneDrive\Desktop\LLM_Tokenization\dataset\comparison.csv",
    index=False
)

print("comparison.csv created successfully")

token_rows = []

for text in texts:
    b_tokens = bert.tokenize(text)
    b_ids = bert.convert_tokens_to_ids(b_tokens)

    g_tokens = gpt2.tokenize(text)
    g_ids = gpt2.convert_tokens_to_ids(g_tokens)

    token_rows.append({
        "Original Text": text,
        "BERT Tokens": " ".join(b_tokens),
        "BERT Token IDs": str(b_ids),
        "GPT-2 Tokens": " ".join(g_tokens),
        "GPT-2 Token IDs": str(g_ids)
    })

token_ids = pd.DataFrame(token_rows)

token_ids.to_csv(
    r"C:\Users\DEEPIKA SELVAM\OneDrive\Desktop\LLM_Tokenization\dataset\token_ids.csv",
    index=False
)

print("token_ids.csv created successfully")

bert_vocab = bert.get_vocab()
gpt2_vocab = gpt2.get_vocab()

with open(
    r"C:\Users\DEEPIKA SELVAM\OneDrive\Desktop\LLM_Tokenization\dataset\vocabulary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("===== BERT VOCABULARY =====\n")

    for token, token_id in bert_vocab.items():
        f.write(f"{token} : {token_id}\n")

    f.write("\n===== GPT-2 VOCABULARY =====\n")

    for token, token_id in gpt2_vocab.items():
        f.write(f"{token} : {token_id}\n")

print("vocabulary.txt created successfully")

print("BERT vocabulary size:", bert.vocab_size)
print("GPT-2 vocabulary size:", gpt2.vocab_size)
print("BERT tokens in dataset:", comparison["BERT Count"].sum())
print("GPT-2 tokens in dataset:", comparison["GPT-2 Count"].sum())
print("Highest BERT count:", comparison["BERT Count"].max())
print("Highest GPT-2 count:", comparison["GPT-2 Count"].max())

print("TOKENIZATION TASK COMPLETED!")

print("Files created:")
print("1. comparison.csv")
print("2. token_ids.csv")
print("3. vocabulary.txt")
