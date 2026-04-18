# -*- coding: utf-8 -*-
"""
Created on Fri May 17 19:54:46 2024

@author: DELL
"""

# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# load file
df = pd.read_csv('D:/Techstack Institute - India/Data Science & A.I with IBM Certification - Diploma\Machine Learning - Subject/Machine Learning - Supervised Algorithm - projects/PropertyPrice_Data.csv')

# Checking the dimension of datasets
df.shape # 1459,26
print(f'The number of Rows: {df.shape[0]}')
print(f'The number of Columns: {df.shape[1]}')

# Checking information of datasets
df.info()
# It seems that we've missing values in 
# Garage and Garage_Built_Year Columns
# we've 20 Continuous Columns and 6 Categorical Columns

# Satistical Summary
pd.set_option('display.width', 1000)
df.describe()
# Transpose Method
df.describe().T
|
# Let us check the columns
df.columns

# dropping the Id columns sense it not mandatory
# for our analysis
df.drop('Id', inplace=True, axis=1)

# We've dependent variable sale_price and an Identifier Column which is Id

df.shape
# Previously, we've 26 columns. Now we've 25 columns

# ------------------------------------------------------

# Univariate Analysis
# Checking the missing values
df.isnull().sum()
# we got two missing values columns
# Garage & Garage_Built_Year
# before imputing missing values
# let us check first dtypes of columns
# Garage:
df['Garage'].dtypes # Object

# imputing missing values
# checking the process of manual impuatation
# this isn't a filling process
tempMode = df['Garage'].mode()[0]
tempMode

# manual imputation for Garage
df['Garage'].fillna(tempMode, inplace=True)

# Garage_Built_Year
df['Garage_Built_Year'].dtypes # float64

# checking the process of manual impuatation
# this isn't a filling process
tempMedian = df['Garage_Built_Year'].median()
tempMedian

# manual imputation for Garage_Built_Year 
df['Garage_Built_Year'].fillna(tempMedian, inplace=True)

# Applying loop to impute the missing values
# for col in df.columns:
#     if col != 'Sale_Price' and df[col].dtype != 'O':
#         tempMedian = df[col].median()
#         df[col].fillna(tempMedian, inplace=True)
#     else:
#         tempMode = df[col].mode()[0]
#         df[col].fillna(tempMode, inplace=True)      
        
# checking the  missing values after imputations
df.isnull().sum()
# we've successfully imputed all the missing values

# ------------------------------------------------------

# Bivariate Analysis
# Dep Vars Vs Indep Vars Continuous-Columns Correlation

contVar = []

for i in df.columns:
    if df[i].dtypes != 'O':
        contVar.append(i)
        
print(contVar)

# Correlation Graph- Visualization
corrDf = df[contVar].corr()
# Visualizating the continuous columns
sns.heatmap(corrDf, annot=True, cmap='rainbow')

# Dep Vars Vs Indep Vars Column-Boxplot
# Graphing
sns.boxplot(y=df['Sale_Price'], x=df['Road_Type'])
# This graphing isn't intending to expose Outliers

# Graphing Dep Vars Vs All Categorical Vars

for i in df.columns:
    if df[i].dtypes == 'O':
        sns.boxplot(y=df['Sale_Price'], x=df[i])

# Since this loop only print a single graph
# it's not useful to use it
# importing figure from matplotlib for visualizing all
# categorical columns

from matplotlib.pyplot import figure
figure()

for i in df.columns:
    if df[i].dtypes == 'O':
        figure()
        sns.boxplot(y=df['Sale_Price'], x=df[i])
        
# ------------------------------------------------------
        
# Encoding Process- One-Hot-Encoding
# Dummy Variable Creation

dummy_df = pd.get_dummies(df, drop_first=True)

dummy_df.shape

# ------------------------------------------------------

# Adding intercept column
from statsmodels.api import add_constant

# fitting the line into datasets
int_df = add_constant(dummy_df)

# ------------------------------------------------------

# Split- Train & Test datasets
# Import Library
from sklearn.model_selection import train_test_split

# Split the datasets into two train and test 
# For model preparation
trainDf, testDf = train_test_split(int_df, train_size=0.8, random_state=42)

# Divide the data into Dep Vars and Indep Vars
### Train Part
trainX = trainDf.drop('Sale_Price', axis=1)
trainY = trainDf['Sale_Price']
### Test Part
testX = testDf.drop('Sale_Price', axis=1)
testY = testDf['Sale_Price']

# ------------------------------------------------------

# Model Building
# Linear Regression Algorithm- L.R.A
# Import Library
from sklearn.linear_model import LinearRegression

# Load linear regression & fitting the model
LR_M = LinearRegression().fit(trainX, trainY) # fit- fit the data on defined the model

# Predictions
LR_P = LR_M.predict(testX) # predict- Using predict to do the prediction

# Predictions of 1st five rows
LR_P[:5]

# Actual values aside from predictions
testY[:5]

# Evaluation
# Import Library
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# Squared mean error
print(np.sqrt(mean_squared_error(testY, LR_P)))

# Percentage Error
print(mean_absolute_percentage_error(testY, LR_P))

# Percentage Error: 13% which is considered small and acceptable
