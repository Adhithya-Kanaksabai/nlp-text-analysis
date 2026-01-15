import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import matplotlib.pyplot as plt

# Step 1: Read English text
with open("data/english.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 2: Lowercasing
text = text.lower()

# Step 3: Remove punctuation and numbers
text = re.sub(r"[^a-z\s]", " ", text)

# Step 4: Tokenization using NLTK
tokens = word_tokenize(text)

# Step 5: Stopword removal using NLTK corpus
stop_words = set(stopwords.words("english"))
filtered_tokens = [word for word in tokens if word not in stop_words and len(word) > 1]

# Step 6: Vocabulary construction (Bag-of-Words)
vocab = Counter(filtered_tokens)

# Average token length (English)
total_characters = sum(len(word) for word in filtered_tokens)
avg_token_length = total_characters / len(filtered_tokens)

# Lexical diversity (English)
lexical_diversity = len(vocab) / len(filtered_tokens)

# Step 7: Print statistics
print("ENGLISH TEXT STATISTICS")
print("Total tokens:", len(filtered_tokens))
print("Vocabulary size:", len(vocab))
print("Average token length:", round(avg_token_length, 2))
print("Lexical diversity:", round(lexical_diversity, 3))

print("\nTop 10 frequent words:")
for word, freq in vocab.most_common(10):
    print(word, ":", freq)

# Step 8: Plot top 20 frequent words
words, frequencies = zip(*vocab.most_common(20))

plt.figure(figsize=(10,5))
plt.bar(words, frequencies)
plt.xticks(rotation=45)
plt.title("Top 20 English Words")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
