#  Assignment
# Using the TV_Show.csv dataset perform the following:
    
#     1. extract the "Title coloumn"
#     2. perform stop word operation
#     3. part of speech tagging operation
#     4. stemming words operation


#     1. extract the "Title coloumn"
import pandas as pd 
ds = pd.read_csv('Popular_Tv_shows.csv')
print(ds.head())
print("Data Information:" )
ds.info()

features = ds['title']
features.shape
print(features.shape)

target = ds['title']   
target.shape
print(target.shape)


#     2. perform stop word operation
#  Stop words, punctuation and tokenize
import nltk
# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

stop_words = set(stopwords.words('english'))
punctuation_set = set(string.punctuation)

# Removing stop words and punctuation from target
def remove_stopwords(target):
    if isinstance(target, str):
         # Tokenize and lowercase
        tokens = word_tokenize(target.lower())
        # Remove stop words and punctuation
        cleaned = [word for word in tokens if word not in stop_words and word not in punctuation_set]
        return " ".join(cleaned)
    else:
        return ""

# Applying stop word removal to all the titles
cleaned_titles = target.apply(remove_stopwords)

# Display cleaned titles
print("Original Titles: ")
print(target.head())
print("Cleaned Titles: ")
print(cleaned_titles.head())   


#     3. part of speech tagging operation

# nltk.download('averaged_perceptron_tagger')
# nltk.download('averaged_perceptron_tagger_eng')

# # Load libraries
from nltk import pos_tag_sents
from nltk import word_tokenize

# Extracting the 'title' column as a list of strings
title_data = ds['title'].astype(str).tolist()

# Tokenize each title
tokenized_titles = [word_tokenize(title.lower()) for title in title_data]

# Use pre-trained part of speech tagger
title_tagged = pos_tag_sents(tokenized_titles)
# print(title_tagged)

#     4. stemming words operation

import pandas as pd
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# Extract titles
from_data = ds['title'].astype(str)

# Create stemmer
porter = PorterStemmer()

#  Tokenize
tokenized = [word_tokenize(title.lower()) for title in ds['title'].astype(str)]

#  Apply porter stemmer to words
stemmed_titles = [[porter.stem(word) for word in tokens] for tokens in tokenized]
# print(stemmed_titles)