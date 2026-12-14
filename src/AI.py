from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load the dataset
iris = load_iris()

X = iris.data
y = iris.target

# 2. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create our AI model
ai = RandomForestClassifier(random_state=42)

# 4. Train our AI model
ai.fit(X_train, y_train)

# 5. Evaluate our AI model
accuracy = ai.score(X_test, y_test)

print("AI Accuracy:", accuracy * 100, "%")

# 6. Make a prediction using user input

print("Enter the measurements of your flower:")

sepal_length = float(input("Sepal length (cm): "))
sepal_width = float(input("Sepal width (cm): "))
petal_length = float(input("Petal length (cm): "))
petal_width = float(input("Petal width (cm): "))

flower = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

prediction = ai.predict(flower)

print("Recognized flower:", iris.target_names[prediction[0]])
