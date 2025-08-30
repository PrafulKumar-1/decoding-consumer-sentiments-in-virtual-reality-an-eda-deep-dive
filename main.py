import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind

# Generate synthetic data
np.random.seed(42)
n_users = 100

data = {
    'user_id': range(1, n_users + 1),
    'time_in_vr': np.random.normal(loc=30, scale=10, size=n_users), # Time spent in VR (minutes)
    'sentiment_score': np.random.normal(loc=0.5, scale=0.3, size=n_users), # Sentiment score (0-1)
    'engagement_level': np.random.randint(1, 6, size=n_users), # Engagement level (1-5)
    'completed_tutorial': np.random.choice([True, False], size=n_users, p=[0.7, 0.3]),
    'purchased_item': np.random.choice([True, False], size=n_users, p=[0.2, 0.8]),
    'age': np.random.randint(18, 65, size=n_users),
    'vr_experience': np.random.choice(['Beginner', 'Intermediate', 'Advanced'], size=n_users, p=[0.4, 0.35, 0.25])
}

df = pd.DataFrame(data)
df['time_in_vr'] = df['time_in_vr'].clip(lower=0) # Ensure no negative time values
df['sentiment_score'] = df['sentiment_score'].clip(lower=0, upper=1) # Ensure sentiment score is between 0 and 1

# Exploratory Data Analysis

# 1. Descriptive Statistics
print("Descriptive Statistics:\n", df.describe())

# 2. Distribution of Key Variables
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
sns.histplot(df['time_in_vr'], kde=True)
plt.title('Distribution of Time in VR')

plt.subplot(2, 2, 2)
sns.histplot(df['sentiment_score'], kde=True)
plt.title('Distribution of Sentiment Score')

plt.subplot(2, 2, 3)
sns.countplot(x='engagement_level', data=df)
plt.title('Distribution of Engagement Level')

plt.subplot(2, 2, 4)
sns.countplot(x='vr_experience', data=df)
plt.title('Distribution of VR Experience')

plt.tight_layout()
plt.show()

# 3. Correlation Analysis
correlation_matrix = df[['time_in_vr', 'sentiment_score', 'engagement_level', 'age']].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# 4. Segment Analysis (e.g., by VR experience)
print("\nAverage Sentiment Score by VR Experience:\n", df.groupby('vr_experience')['sentiment_score'].mean())

# 5. Relationship between Time in VR and Sentiment
plt.figure(figsize=(8, 6))
sns.scatterplot(x='time_in_vr', y='sentiment_score', data=df)
plt.title('Time in VR vs. Sentiment Score')
plt.show()

# 6. A/B Testing (e.g., Completed Tutorial vs. Sentiment)
group1 = df[df['completed_tutorial'] == True]['sentiment_score']
group2 = df[df['completed_tutorial'] == False]['sentiment_score']

t_statistic, p_value = ttest_ind(group1, group2)

print(f"\nT-test: Completed Tutorial vs. Sentiment Score")
print(f"T-statistic: {t_statistic}, P-value: {p_value}")

if p_value < 0.05:
    print("There is a statistically significant difference in sentiment scores between users who completed the tutorial and those who did not.")
else:
    print("There is no statistically significant difference in sentiment scores between users who completed the tutorial and those who did not.")

# 7. Engagement level vs Sentiment
plt.figure(figsize=(8, 6))
sns.boxplot(x='engagement_level', y='sentiment_score', data=df)
plt.title('Engagement Level vs. Sentiment Score')
plt.show()