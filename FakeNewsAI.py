import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load LIAR dataset using Hugging Face
def load_and_preprocess_liar_dataset():
    """
    Loads and preprocesses the LIAR dataset from Hugging Face.
    """
    dataset = load_dataset('ucsbnlp/liar')
    liar_df = pd.DataFrame(dataset['train'])
    liar_df = liar_df[['label', 'statement']].rename(columns={'statement': 'text'})
    
    # Filter to keep only 'true' and 'false' labels for binary classification
    liar_df = liar_df[liar_df['label'].isin(['true', 'false'])]
    
    # Clean and preprocess text
    liar_df['clean_text'] = liar_df['text'].str.lower()
    liar_df['label'] = liar_df['label'].apply(lambda x: 1 if x == 'false' else 0)  # 1 for fake, 0 for real
    
    return liar_df

# Step 2: Add sentiment features using VADER
def add_sentiment_features(df):
    """
    Adds sentiment scores as features using VADER.
    """
    analyzer = SentimentIntensityAnalyzer()
    sentiments = df['clean_text'].apply(analyzer.polarity_scores)
    df['sentiment_pos'] = sentiments.apply(lambda x: x['pos'])
    df['sentiment_neg'] = sentiments.apply(lambda x: x['neg'])
    df['sentiment_neu'] = sentiments.apply(lambda x: x['neu'])
    df['sentiment_compound'] = sentiments.apply(lambda x: x['compound'])
    return df

# Step 3: Feature extraction and splitting
def extract_features_and_split(df):
    """
    Extracts features using TF-IDF and sentiment scores and splits data.
    """
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(df['clean_text'])
    sentiment_features = df[['sentiment_pos', 'sentiment_neg', 'sentiment_neu', 'sentiment_compound']].values
    features = np.hstack((tfidf_matrix.toarray(), sentiment_features))
    labels = df['label'].values
    return train_test_split(features, labels, test_size=0.2, random_state=42)

# Step 4: Train models
def train_baseline_model(X_train, y_train):
    """
    Trains a baseline Logistic Regression model.
    """
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model

def train_enhanced_model(X_train, y_train):
    """
    Trains an ensemble model with Random Forest and Gradient Boosting.
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    ensemble_model = VotingClassifier(estimators=[('rf', rf), ('gb', gb)], voting='soft')
    ensemble_model.fit(X_train, y_train)
    return ensemble_model

# Step 5: Evaluate model
def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model using various metrics.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

# Step 6: Visualization
def visualize_sentiment_distribution(df):
    """
    Visualizes sentiment distribution for real vs. fake news.
    """
    fake_news = df[df['label'] == 1]
    real_news = df[df['label'] == 0]
    
    plt.figure(figsize=(10, 6))
    sns.histplot(fake_news['sentiment_compound'], color='red', label='Fake News', kde=True)
    sns.histplot(real_news['sentiment_compound'], color='blue', label='Real News', kde=True)
    plt.title('Sentiment Compound Score Distribution')
    plt.xlabel('Compound Sentiment Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.show()

# Main Workflow
if __name__ == "__main__":
    # Load and preprocess dataset
    df = load_and_preprocess_liar_dataset()
    
    # Add sentiment features
    df = add_sentiment_features(df)
    
    # Extract features and split data
    X_train, X_test, y_train, y_test = extract_features_and_split(df)
    
    # Train and evaluate baseline model
    print("Baseline Model Performance:")
    baseline_model = train_baseline_model(X_train, y_train)
    evaluate_model(baseline_model, X_test, y_test)
    
    # Train and evaluate enhanced model
    print("\nEnhanced Model Performance:")
    enhanced_model = train_enhanced_model(X_train, y_train)
    evaluate_model(enhanced_model, X_test, y_test)
    
    # Visualize sentiment distribution
    visualize_sentiment_distribution(df)