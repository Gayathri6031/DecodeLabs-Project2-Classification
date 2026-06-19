from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

print("Dataset Loaded Successfully!")
print("Features:", iris.feature_names)
print("Target Names:", iris.target_names)

print("\nFirst Sample:")
print(iris.data[0])
print("Class:", iris.target[0])



X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Size:", len(X_train))
print("Testing Data Size:", len(X_test))

model = KNeighborsClassifier()

model.fit(X_train, y_train)

print("\nModel Training Complete!")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nPredictions:")
print(predictions)

print("\nAccuracy:", accuracy)