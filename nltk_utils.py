import nltk
# nltk.download('punkt_tab')  # Download the Punkt tokenizer models
import numpy as np
from nltk.stem.porter import  PorterStemmer
stemmer = PorterStemmer()

def tokenize(sentence):
    return nltk.word_tokenize(sentence)

def stem(word):
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, all_words):
    
    tokenized_sentence = [stem(w) for w in tokenized_sentence]

    bag =  np.zeros(len(all_words), dtype =np.float32)
    for idx, word in enumerate(all_words):
        if word in tokenized_sentence:
            bag[idx] = 1.0

    return bag

sentence = "How are you?"
tokenized_sentence = tokenize(sentence)
words = ["hi", "hello", "I", "you", "bye", "thank", "cool"]
bag = bag_of_words(tokenized_sentence, words)
print(bag)

 