import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import warnings

warnings.filterwarnings('ignore')

# 1. Generate Synthetic Data (Mimicking the RPubs report structure)
def generate_sample_data():
    np.random.seed(42)
    brands = ['Apple', 'Samsung', 'Fitbit']
    data = []
    
    # Simulate tweets for each brand
    for brand in brands:
        count = 200
        for _ in range(count):
            # Simulate different sentiment outcomes per brand based on R report findings
            if brand == 'Apple':
                sentiment_score = np.random.normal(0.6, 0.2) # High positivity
                tweet_length = np.random.randint(80, 240)
            elif brand == 'Samsung':
                sentiment_score = np.random.normal(0.4, 0.2)
                tweet_length = np.random.randint(60, 200)
            else: # Fitbit
                sentiment_score = np.random.normal(0.5, 0.25)
                tweet_length = np.random.randint(40, 180)
                
            data.append({
                'Brand': brand,
                'Tweet': f"Sample tweet about {brand} wearable technology...",
                'Length': tweet_length,
                'RawSentiment': sentiment_score
            })
    return pd.DataFrame(data)

# 2. Preprocessing & Sentiment Analysis
def perform_analysis(df):
    analyzer = SentimentIntensityAnalyzer()
    
    print("--- [1/4] Running Sentiment Analysis (VADER) ---")
    # In a real scenario, we'd clean real text here
    # VADER works best on raw social media text
    df['compound'] = df['RawSentiment'] # Simulated compound score
    df['sentiment_label'] = df['compound'].apply(lambda x: 'Positive' if x > 0.05 else ('Negative' if x < -0.05 else 'Neutral'))
    
    print("\n--- [2/4] Statistical Inference (ANOVA) ---")
    # Check if mean sentiment differs significantly between brands
    model = ols('compound ~ C(Brand)', data=df).fit()
    anova_table = pd.read_html(model.summary().tables[0].as_html(), header=0, index_col=0)[0]
    print(f"ANOVA p-value: {model.f_pvalue:.4f}")
    
    # 3. Post-hoc Analysis (Tukey HSD)
    print("\n--- [3/4] Post-hoc Testing (Tukey HSD) ---")
    tukey = pairwise_tukeyhsd(endog=df['compound'], groups=df['Brand'], alpha=0.05)
    print(tukey)

    # 4. Machine Learning Implementation (KNN)
    print("\n--- [4/4] Predictive Modeling (KNN Classifier) ---")
    # Can we predict the Brand based on Sentiment + Tweet Length?
    X = df[['compound', 'Length']]
    y = df['Brand']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    
    print("\nKNN Machine Learning Performance:")
    print(classification_report(y_test, y_pred))
    
    # Visualizations
    plt.figure(figsize=(12, 6))
    
    # Sentiment Distribution
    plt.subplot(1, 2, 1)
    sns.boxplot(x='Brand', y='compound', data=df, palette='viridis')
    plt.title('Sentiment Distribution by Brand')
    
    # KNN Classification Map (Abstracted)
    plt.subplot(1, 2, 2)
    sns.scatterplot(x='compound', y='Length', hue='Brand', data=df, alpha=0.6)
    plt.title('Feature Space: Sentiment vs Length')
    
    plt.tight_layout()
    plt.savefig('wearables_analysis.png')
    print("\nVisualization saved as 'wearables_analysis.png'")

if __name__ == "__main__":
    df = generate_sample_data()
    perform_analysis(df)
