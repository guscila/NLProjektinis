import pandas as pd

McDonaldsData = pd.read_csv("data\McDonald_s_Reviews.csv", encoding="latin-1")
PizzaHutData = pd.read_csv("data\pizza-hut-reviews.csv", encoding="latin-1")
print(McDonaldsData.head())
print(PizzaHutData.head())
