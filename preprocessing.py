import nltk
from nltk.corpus import stopwords
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Download stopwords
nltk.download("stopwords")

# Download other packages for lemmatization purposes
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("averaged_perceptron_tagger_eng")

# Initializing the lemmatizer
lemmatizer = WordNetLemmatizer()


# Mapping NLTK POS tags to WordNet POS tags (The goal here is to recognize nouns, verbs, etc.)
# (The goal here is to recognize nouns, verbs, adjectives, and adverbs to perform more accurate lemmatization.
# For example, without proper POS tagging, the word "running" might always be lemmatized to "running" instead of "run"
# if treated as a verb.)
def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # default

def lemmatize(tokens):
    pos_tags = nltk.pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in pos_tags]
    return lemmas

def preprocess(text):
    # 1. Lowercase the text
    text = text.lower()
    
    # 2. Tokenize into words
    tokens = word_tokenize(text)
    
    # 3. Keep only alphabetic tokens (remove punctuation & numbers)
    tokens = [word for word in tokens if word.isalpha()]

    # 4. Lemmatization
    tokens = lemmatize(tokens)

    # 5. Remove stopwords
    stop_words = set(stopwords.words("english"))
    stop_words.remove("not") # It is important to keep the "not" stopword
    tokens = [word for word in tokens if word not in stop_words]

    return " ".join(tokens)