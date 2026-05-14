# examples/usage_example.py

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from automodelling import AutoModel

# load example dataset:
df = fetch_openml(name='house_prices', parser='auto').frame
# drop irrelevant variables, convert year sold column to dummy variables:
years = pd.get_dummies(df['YrSold'], prefix='yr')
df = df[['SalePrice', 'OverallQual', 'OverallCond','LotArea','TotRmsAbvGrd']]
df = df.join(years)
# log sale price and lot area:
df[['SalePrice','LotArea']] = df[['SalePrice','LotArea']].apply(np.log)
# randomly assign observations to training and testing data:
train, test = train_test_split(df, test_size=0.25, random_state=20260101)

# use my AutoModel class to build the optimal regression model & return results!
data_con = AutoModel(data=[train,test],y='SalePrice',rs=20260101)
reg_output = data_con.run(model='reg', plot=True)

# also has functionality for random forest and knn, so let's also do that!
rforest_output = data_con.run(model='rforest', plot=True)
knn_output = data_con.run(model='knn', plot=True)


