import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# sample dataset
data = {
    'text': [
        'Congratulations, you won a lottery of $1,000,000!',
        'Hello, are we meeting tomorrow?',
        'Earn money fast with this simple trick',
        'Important update from your bank account',
        'Hey, long time no see! let’s catch up',
        'Click here to claim your free prize now'
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'ham', 'spam']
}

df = pd.DataFrame(data)

# preprocessing
x_train, x_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.3, random_state=42)

vectorizer = CountVectorizer()
x_train_vec = vectorizer.fit_transform(x_train)
x_test_vec = vectorizer.transform(x_test)

# model
model = MultinomialNB()
model.fit(x_train_vec, y_train)
y_pred = model.predict(x_test_vec)

# accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Prediction for 'Win free recharge now':", model.predict(vectorizer.transform(["Win free recharge now"]))[0])
