import pandas as pd
import nltk
import spacy

# nltk.download("vader_lexicon")

from sklearn.model_selection import train_test_split
from nltk.sentiment.vader import SentimentIntensityAnalyzer
sid = SentimentIntensityAnalyzer()
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from spacytextblob.spacytextblob import SpacyTextBlob
nlp = spacy.load('en_core_web_sm')
nlp.add_pipe('spacytextblob')

# Duomenų nuskaitymas ir sutvarkymas:
McDonaldsData = pd.read_csv("data\\McDonald_s_Reviews.csv", encoding="latin-1")
PizzaHutData = pd.read_csv("data\\pizza-hut-reviews.csv", encoding="latin-1")
McDonaldsData = McDonaldsData[['latitude ', 'longitude', 'review', 'rating']]
PizzaHutData = PizzaHutData.rename(columns={"ratings":"rating"})
PizzaHutData = PizzaHutData[['review', 'rating']]
McDonaldsData["rating"] = McDonaldsData["rating"].str.extract(r"(\d+)").astype(int)
McDonaldsData["rating"] = McDonaldsData["rating"].map({1: "neg", 2: "neg", 3: "neu", 4: "pos", 5: "pos"})
PizzaHutData["rating"] = PizzaHutData["rating"].map({1: "neg", 2: "neg", 3: "neu", 4: "pos", 5: "pos"})
# print(McDonaldsData.head())
# print(PizzaHutData.head())

# Duomenų rinkinių suskaidymas į mokymosi ir testavimo rinkinius:
print("McDonals Data:")
print(f'100%: {len(McDonaldsData)}')
McDonaldsTrain, McDonaldsTest = train_test_split(McDonaldsData, test_size = 0.2)
print(f'train - 80%: {len(McDonaldsTrain)}')
print(f'test - 20%: {len(McDonaldsTest)}')
print("-"*50)

print("PizzaHut Data:")
print(f'100%: {len(PizzaHutData)}')
PizzaHutTrain, PizzaHutTest = train_test_split(PizzaHutData, test_size = 0.2)
print(f'train - 80%: {len(PizzaHutTrain)}')
print(f'test - 20%: {len(PizzaHutTest)}')

# Klasifikacijos funkcija:
def classify(x):
    if x >= 0.05:
        return 'pos'
    elif x <= -0.05:
        return 'neg'
    return 'neu'

# VADER sentimentų analizė:
McDonaldsTest['scores'] = McDonaldsTest['review'].apply(lambda review: sid.polarity_scores(review))
McDonaldsTest['compound'] = McDonaldsTest['scores'].apply(lambda score: score['compound'])
McDonaldsTest['comp_score'] = McDonaldsTest['compound'].apply(classify)

print(f'{"-"*10}VADER sentimentų analizė{"-"*10}')
print("McDonals Data:")
print(f'Analizės tikslumas: {accuracy_score(McDonaldsTest['rating'], McDonaldsTest['comp_score'])}')
print(f'Analizės preciziškumas: {precision_score(McDonaldsTest['rating'], McDonaldsTest['comp_score'], average='weighted')}')
print(f'Analizės atkūrimas: {recall_score(McDonaldsTest['rating'], McDonaldsTest['comp_score'], average='weighted')}')
print(f'Analizės F1-metrika: {f1_score(McDonaldsTest['rating'], McDonaldsTest['comp_score'], average='weighted')}')

PizzaHutTest['scores'] = PizzaHutTest['review'].apply(lambda review: sid.polarity_scores(review))
PizzaHutTest['compound'] = PizzaHutTest['scores'].apply(lambda score: score['compound'])
PizzaHutTest['comp_score'] = PizzaHutTest['compound'].apply(classify)

print("-"*50)
print("PizzaHut Data:")
print(f'Analizės tikslumas: {accuracy_score(PizzaHutTest['rating'], PizzaHutTest['comp_score'])}')
print(f'Analizės preciziškumas: {precision_score(PizzaHutTest['rating'], PizzaHutTest['comp_score'], average='weighted')}')
print(f'Analizės atkūrimas: {recall_score(PizzaHutTest['rating'], PizzaHutTest['comp_score'], average='weighted')}')
print(f'Analizės F1-metrika: {f1_score(PizzaHutTest['rating'], PizzaHutTest['comp_score'], average='weighted')}')

# SpacyTextBlob sentimentų analizė:
McDonaldsTest['textblobscore'] = McDonaldsTest['review'].apply(lambda review: nlp(review)._.blob.polarity)
McDonaldsTest['textblobcompound'] = McDonaldsTest['textblobscore'].apply(classify)

print(f'{"-"*10}SpacyTextBlob sentimentų analizė{"-"*10}')
print("McDonals Data:")
print(f'Analizės tikslumas: {accuracy_score(McDonaldsTest['rating'], McDonaldsTest['textblobcompound'])}')
print(f'Analizės preciziškumas: {precision_score(McDonaldsTest['rating'], McDonaldsTest['textblobcompound'], average='weighted')}')
print(f'Analizės atkūrimas: {recall_score(McDonaldsTest['rating'], McDonaldsTest['textblobcompound'], average='weighted')}')
print(f'Analizės F1-metrika: {f1_score(McDonaldsTest['rating'], McDonaldsTest['textblobcompound'], average='weighted')}')

PizzaHutTest['textblobscore'] = PizzaHutTest['review'].apply(lambda review: nlp(review)._.blob.polarity)
PizzaHutTest['textblobcompound'] = PizzaHutTest['textblobscore'].apply(classify)

print("-"*50)
print("PizzaHut Data:")
print(f'Analizės tikslumas: {accuracy_score(PizzaHutTest['rating'], PizzaHutTest['textblobcompound'])}')
print(f'Analizės preciziškumas: {precision_score(PizzaHutTest['rating'], PizzaHutTest['textblobcompound'], average='weighted')}')
print(f'Analizės atkūrimas: {recall_score(PizzaHutTest['rating'], PizzaHutTest['textblobcompound'], average='weighted')}')
print(f'Analizės F1-metrika: {f1_score(PizzaHutTest['rating'], PizzaHutTest['textblobcompound'], average='weighted')}')