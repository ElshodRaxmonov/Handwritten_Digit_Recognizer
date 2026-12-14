import numpy as np
import joblib

from pathlib import Path
from torchvision.datasets import MNIST
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

train_dataset = MNIST(
    root="../data/raw",
    train=True,
    download=True
)

X= train_dataset.data.numpy()
y= train_dataset.targets.numpy()

X = X.reshape(len(X),-1).astype(np.float32)/255.0


X_train, X_val, y_train, y_val = train_test_split(
    X,y, stratify=y,test_size=0.1,random_state=42
)

model = LogisticRegression(max_iter=300,C = 5.0,solver="lbfgs")

print("Training model...")
model.fit(X_train,y_train)
predictions = model.predict(X_val)

accuracy = accuracy_score(y_val,predictions)

print("Validation accuracy: ",accuracy)

Path("models").mkdir(exist_ok=True)

joblib.dump(model,"models/digital_model.joblib")

print("Model saved successfully!")