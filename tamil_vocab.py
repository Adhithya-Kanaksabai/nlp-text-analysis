import warnings
warnings.filterwarnings("ignore", category=UserWarning)


import re
from collections import Counter
import matplotlib.pyplot as plt

# Step 1: Read Tamil text
with open("data/tamil.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 2: Normalize whitespace
text = re.sub(r"\s+", " ", text)

# Step 3: Keep only Tamil Unicode characters
text = re.sub(r"[^\u0B80-\u0BFF\s]", " ", text)

# Step 4: Tokenization
tokens = text.split()

# Step 5: Tamil stopwords
tamil_stopwords = {
    "மற்றும்", "அது", "இந்த", "என்று", "ஒரு", "என", "ஆக",
    "இது", "அவர்கள்", "அவன்", "அவள்", "என்ன"
}

filtered_tokens = [
    word for word in tokens
    if word not in tamil_stopwords and len(word) > 1
]

# Step 6: Bag-of-Words vocabulary
vocab = Counter(filtered_tokens)
# Average token length (Tamil)
total_characters = sum(len(word) for word in filtered_tokens)
avg_token_length = total_characters / len(filtered_tokens)

# Lexical diversity (Tamil)
lexical_diversity = len(vocab) / len(filtered_tokens)

# Step 7: Print statistics
print("TAMIL TEXT STATISTICS")
print("Total tokens:", len(filtered_tokens))
print("Vocabulary size:", len(vocab))
print("Average token length:", round(avg_token_length, 2))
print("Lexical diversity:", round(lexical_diversity, 3))

print("\nTop 10 frequent words:")
for word, freq in vocab.most_common(10):
    print(word, ":", freq)

# Step 8: Plot
words, frequencies = zip(*vocab.most_common(20))

plt.figure(figsize=(10,5))
plt.bar(words, frequencies)
plt.xticks(rotation=45)
plt.title("Top 20 Tamil Words")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
