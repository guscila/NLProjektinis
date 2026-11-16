import pandas as pd
import nltk

# nltk.download("vader_lexicon")

from sklearn.model_selection import train_test_split
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Duomenų nuskaitymas ir sutvarkymas:
McDonaldsData = pd.read_csv("data\McDonald_s_Reviews.csv", encoding="latin-1")
PizzaHutData = pd.read_csv("data\pizza-hut-reviews.csv", encoding="latin-1")
McDonaldsData = McDonaldsData[['latitude ', 'longitude', 'review', 'rating']]
print(McDonaldsData.columns)
PizzaHutData = PizzaHutData.rename(columns={"ratings":"rating"})
PizzaHutData = PizzaHutData[['review', 'rating']]
McDonaldsData["rating"] = McDonaldsData["rating"].str.extract(r"(\d+)").astype(int)
McDonaldsData["rating"] = McDonaldsData["rating"].map({1: "neg", 2: "neg", 3: "neu", 4: "pos", 5: "pos"})
PizzaHutData["rating"] = PizzaHutData["rating"].map({1: "neg", 2: "neg", 3: "neu", 4: "pos", 5: "pos"})
print(McDonaldsData.head())
print(PizzaHutData.head())

# Duomenų rinkinių suskaidymas į mokymosi ir testavimo rinkinius:
print(f'100%: {len(McDonaldsData)}')
McDonaldsTrain, McDonaldsTest = train_test_split(McDonaldsData, test_size = 0.2)
print(f'train - 80%: {len(McDonaldsTrain)}')
print(f'test - 20%: {len(McDonaldsTest)}')
