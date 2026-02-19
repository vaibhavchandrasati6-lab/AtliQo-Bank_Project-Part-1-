# ================================
# Importing Required Libraries
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ================================
# Loading Customer Dataset
# ================================
df = pd.read_csv('customers.csv', encoding_errors='ignore')

# Basic Data Overview
print(df.head())
print(df.describe())

# Checking Missing Values
print(df.isnull().sum())

# Checking rows where income is missing
print(df[df['annual_income'].isnull()])


# ================================
# Handling Missing Annual Income
# ================================

# Overall median income
print(df['annual_income'].median())

# Median income for specific occupation
print(df[df['occupation'] == 'Artist'].annual_income.median())

# Median income grouped by occupation
grouping = df.groupby('occupation')['annual_income'].median()
print(grouping)


# Function to fill missing income based on occupation median
def get_value(row):
    if pd.isnull(row['annual_income']):
        return grouping.get(row['occupation'])
    else:
        return row['annual_income']


# Applying transformation
df['annual_income'] = df.apply(get_value, axis=1)

print(df.isnull().sum())


# ================================
# Income Distribution Visualization
# ================================
plt.figure(figsize=(10,5))
sns.histplot(df['annual_income'], kde=True, color='indigo', edgecolor='black')
plt.title('Annual Income Histogram')
plt.show()


# ================================
# Handling Unrealistic Income (<100)
# ================================
print(df[df['annual_income'] < 100])

def get_value(row):
    if pd.isnull(row['annual_income']) or (row['annual_income'] < 100):
        return grouping.get(row['occupation'])
    else:
        return row['annual_income']

df['annual_income'] = df.apply(get_value, axis=1)

print(df[['annual_income']])


# ================================
# Average Income by Occupation
# ================================
group = df.groupby('occupation')['annual_income'].mean()

plt.figure(figsize=(10,5))
sns.barplot(x=group.index, y=group.values, palette=['blue','red','yellow'])
plt.title('Annual Income on basis of Occupation')
plt.xticks(rotation=45)
plt.show()


# ================================
# Income Analysis across Categories
# ================================
categorical_column = ['occupation','gender','location','marital_status']

plt.figure(figsize=(20, 12))

for i, col in enumerate(categorical_column, 1):
    plt.subplot(2, 2, i)
    group = df.groupby(col)['annual_income'].mean().sort_values(ascending=False)

    sns.barplot(
        x=group.index,
        y=group.values,
        palette='viridis'
    )

    plt.title(f'Average Annual Income per {col.capitalize()}')
    plt.xticks(rotation=45)

plt.tight_layout(pad=3)
plt.show()


# ================================
# Age Cleaning & Analysis
# ================================
print(df.describe().age)

plt.figure(figsize=(10,5))
sns.histplot(df['age'], edgecolor='black', bins=20, color='indigo')
plt.title('Age Distribution')
plt.show()

# Median age by occupation
grouping = df.groupby('occupation')['age'].median()
print(grouping)


# Replace unrealistic ages (<15 or >80)
def get_value(row):
    if (row['age'] < 15) or (row['age'] > 80):
        return grouping.get(row['occupation'])
    else:
        return row['age']

df['age'] = df.apply(get_value, axis=1)

print(df.describe().age)


# ================================
# Age Group Creation
# ================================
bins = [17,25,48,65]
labels = ['18-25','26-48','49-65']

df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)

print(df.head())


# Pie Chart of Age Groups
age_group = df['age_group'].value_counts(normalize=True) * 100

plt.figure(figsize=(10,5))
plt.pie(age_group, labels=age_group.index, autopct='%1.1f%%')
plt.title('Distribution of Age Groups')
plt.show()


# ================================
# Location & Gender Distribution
# ================================
group = df.groupby(['location','gender']).size().unstack()

plt.figure(figsize=(10,5))
group.plot(kind='bar', stacked=True)
plt.title('Customer distribution by location and gender')
plt.show()


# =====================================================
# CREDIT PROFILE DATASET
# =====================================================
df_credit = pd.read_csv('credit_profiles.csv', encoding_errors='ignore')

print(df_credit.head())
print(df_credit.shape)

# Removing duplicate customers
print(df_credit['cust_id'].duplicated().sum())
df_credit = df_credit.drop_duplicates(subset='cust_id', keep='last')
print(df_credit.shape)


# Missing values check
print(df_credit.isnull().sum())
print(df_credit[df_credit['credit_limit'].isnull()])


# Scatter Plot: Credit Score vs Credit Limit
plt.figure(figsize=(10,5))
plt.scatter(df_credit['credit_limit'], df_credit['credit_score'])
plt.title('Credit Score v/s Credit Limit')
plt.grid(True)
plt.show()


# ================================
# Credit Limit Imputation
# ================================
bins = [300,450,500,550,600,650,700,750,800]
labels = ['300-449','450-499','500-549','550-599','600-649','650-699','700-749','750-799']

df_credit['credit_score_range'] = pd.cut(
    df_credit['credit_score'],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# Mode credit limit per score range
grouping = df_credit.groupby('credit_score_range')['credit_limit'].agg(lambda x: x.mode().iloc[0])


def get_value(row):
    if pd.isnull(row['credit_limit']):
        return grouping.get(row['credit_score_range'])
    else:
        return row['credit_limit']

df_credit['credit_limit'] = df_credit.apply(get_value, axis=1)

print(df_credit.isnull().sum())


# ================================
# Outstanding Debt Cleaning
# ================================
plt.figure(figsize=(10,5))
sns.boxplot(x=df_credit.outstanding_debt)
plt.title('Boxplot of Outstanding Debt')
plt.show()

# Cap debt to credit limit
df_credit.loc[
    df_credit['outstanding_debt'] > df_credit['credit_limit'],
    'outstanding_debt'
] = df_credit['credit_limit']


# =====================================================
# MERGING CUSTOMER + CREDIT DATA
# =====================================================
df_merged = df.merge(df_credit, on='cust_id', how='inner')

numeric_cols = [
    'credit_score',
    'credit_utilisation',
    'outstanding_debt',
    'credit_limit',
    'annual_income'
]

correlation_matrix = df_merged[numeric_cols].corr()

plt.figure(figsize=(10,5))
sns.heatmap(correlation_matrix, annot=True, linewidths=0.8)
plt.title('Correlation Table')
plt.show()


# =====================================================
# TRANSACTION DATASET
# =====================================================
df_trans = pd.read_csv('transactions.csv', encoding_errors='ignore')

print(df_trans.head())
print(df_trans.shape)
print(df_trans.isnull().sum())


# Platform Analysis
plt.figure(figsize=(10,5))
sns.countplot(y='platform', data=df_trans)
plt.title('Platform Distribution')
plt.show()


# Product vs Platform
plt.figure(figsize=(10,5))
sns.countplot(y='product_category', hue='platform', data=df_trans)
plt.title('Products of different platforms')
plt.show()


# Fill missing platform with mode
mode = df_trans['platform'].mode()[0]
df_trans['platform'].fillna(mode, inplace=True)


# ================================
# Handling Zero Transaction Amount
# ================================
df_trans_zero = df_trans[df_trans.tran_amount == 0]

df_trans_1 = df_trans[
    (df_trans.platform == 'Amazon') &
    (df_trans.product_category == 'Electronics') &
    (df_trans.payment_type == 'Credit Card')
]

median = df_trans_1[df_trans_1.tran_amount > 0].tran_amount.median()

# Replace zero with median
df_trans['tran_amount'].replace(0, median, inplace=True)


# Distribution after cleaning
plt.figure(figsize=(10,5))
sns.histplot(x='tran_amount', bins=20, data=df_trans)
plt.title('Transaction Amount')
plt.show()


# ================================
# Outlier Treatment using IQR
# ================================
Q1, Q3 = df_trans['tran_amount'].quantile([0.25, 0.75])
IQR = Q3 - Q1

lower = Q1 - 2 * IQR
upper = Q3 + 2 * IQR

df_trans_outliers = df_trans[df_trans.tran_amount > upper]
df_trans_normal = df_trans[df_trans.tran_amount < upper]

# Replace outliers with category mean
mean_values = df_trans_normal.groupby('product_category')['tran_amount'].mean()

df_trans.loc[
    df_trans_outliers.index,
    'tran_amount'
] = df_trans_outliers['product_category'].map(mean_values)


# Final Distribution
plt.figure(figsize=(10,5))
sns.histplot(x='tran_amount', bins=20, data=df_trans)
plt.title('Transaction Amount After Cleaning')
plt.show()


# Payment Type Analysis
plt.figure(figsize=(10,5))
x = sns.countplot(x='payment_type', data=df_trans)

for bars in x.containers:
    x.bar_label(bars)

plt.title('Payment Types')
plt.show()


# =====================================================
# FINAL MERGE (ALL DATA)
# =====================================================
df_merged_2 = pd.merge(df_merged, df_trans, on='cust_id', how='inner')


# Age Group vs Payment Method
plt.figure(figsize=(10,5))
x = sns.countplot(x='age_group', hue='payment_type', data=df_merged_2)

for bars in x.containers:
    x.bar_label(bars)

plt.title('Age Group vs Payment Method')
plt.show()


# Age Group vs Platform
plt.figure(figsize=(10,5))
x = sns.countplot(x='age_group', hue='platform', data=df_merged_2)

for bars in x.containers:
    x.bar_label(bars)

plt.title('Age Group vs Platform')
plt.show()
