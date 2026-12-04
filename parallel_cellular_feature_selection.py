
import numpy as np
import pandas as pd

from joblib import Parallel, delayed

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ==========================================
# 1. GET USER INPUT
# ==========================================

print("FEATURE SELECTION USING PARALLEL CELLULAR ALGORITHM")

file_path = input("\nEnter CSV dataset path: ")

data = pd.read_csv(file_path)

print("\nDataset:")
print(data.head())

print("\nAvailable columns:")
print(list(data.columns))

target = input("\nEnter target column: ")

if target not in data.columns:
    raise ValueError("Invalid target column!")

# Separate features and target
X = data.drop(columns=[target])
y = data[target]

# Convert categorical features
X = pd.get_dummies(X)

# Handle missing values
X = X.fillna(X.median())

# Encode target
if y.dtype == "object":
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

X = X.to_numpy()
y = np.array(y)

n_features = X.shape[1]

if n_features == 0:
    raise ValueError("Dataset has no usable features!")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y if len(np.unique(y)) > 1 else None
)


# ==========================================
# 2. ALGORITHM PARAMETERS
# ==========================================

NUM_CELLS = 4
CELL_SIZE = 5
ITERATIONS = 30

TOTAL_POPULATION = NUM_CELLS * CELL_SIZE

print("\nNumber of features:", n_features)
print("Number of cells:", NUM_CELLS)


# ==========================================
# 3. FITNESS FUNCTION
# ==========================================

def fitness(solution):

    selected = np.where(solution == 1)[0]

    if len(selected) == 0:
        return 0

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train[:, selected], y_train)

    predictions = model.predict(X_test[:, selected])

    accuracy = accuracy_score(y_test, predictions)

    # Reward fewer selected features
    feature_penalty = 0.01 * (
        len(selected) / n_features
    )

    return accuracy - feature_penalty


# ==========================================
# 4. INITIALIZE CELL POPULATION
# ==========================================

def initialize_population():

    population = np.random.randint(
        0, 2,
        size=(TOTAL_POPULATION, n_features)
    )

    for solution in population:

        if np.sum(solution) == 0:
            solution[np.random.randint(n_features)] = 1

    return population.reshape(
        NUM_CELLS, CELL_SIZE, n_features
    )


# ==========================================
# 5. CELLULAR NEIGHBOURHOOD UPDATE
# ==========================================

def update_cell(cell_index, population):

    current_cell = population[cell_index]

    # Left and right neighbouring cells
    left = population[(cell_index - 1) % NUM_CELLS]

    right = population[(cell_index + 1) % NUM_CELLS]

    updated_cell = []

    for solution in current_cell:

        # Find the best neighbouring solution
        candidates = np.concatenate(
            [current_cell, left, right],
            axis=0
        )

        scores = [fitness(x) for x in candidates]

        best_neighbor = candidates[np.argmax(scores)]

        # Cellular update
        new_solution = solution.copy()

        for j in range(n_features):

            # Adopt a neighbour's feature value
            if np.random.random() < 0.3:
                new_solution[j] = best_neighbor[j]

            # Small random cellular perturbation
            if np.random.random() < 0.05:
                new_solution[j] = 1 - new_solution[j]

        if np.sum(new_solution) == 0:
            new_solution[np.random.randint(n_features)] = 1

        # Keep the better solution
        if fitness(new_solution) > fitness(solution):
            updated_cell.append(new_solution)
        else:
            updated_cell.append(solution.copy())

    return np.array(updated_cell)


# ==========================================
# 6. PARALLEL CELLULAR ALGORITHM
# ==========================================

population = initialize_population()

best_solution = None
best_score = -1

print("\nStarting Parallel Cellular Algorithm...\n")

for iteration in range(ITERATIONS):

    # Process all cells simultaneously
    new_population = Parallel(n_jobs=NUM_CELLS)(
        delayed(update_cell)(i, population)
        for i in range(NUM_CELLS)
    )

    population = np.array(new_population)

    # Find global best solution
    for cell in population:

        for solution in cell:

            score = fitness(solution)

            if score > best_score:
                best_score = score
                best_solution = solution.copy()

    print(
        "Iteration:", iteration + 1,
        "Best Fitness:", round(best_score, 4)
    )


# ==========================================
# 7. DISPLAY SELECTED FEATURES
# ==========================================

feature_names = pd.get_dummies(
    data.drop(columns=[target])
).columns

selected_indices = np.where(best_solution == 1)[0]

selected_features = feature_names[selected_indices]

print("\n================================")
print("       FINAL RESULTS")
print("================================")

print("\nSelected Features:")

for feature in selected_features:
    print(feature)

print("\nTotal Features:", n_features)

print("Selected Features:", len(selected_features))


# ==========================================
# 8. FINAL ACCURACY
# ==========================================

final_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

final_model.fit(
    X_train[:, selected_indices],
    y_train
)

predictions = final_model.predict(
    X_test[:, selected_indices]
)

accuracy = accuracy_score(y_test, predictions)

print("\nClassification Accuracy:",
      round(accuracy * 100, 2), "%")

print("\nFeature Selection Completed!")
print("Chinnakotla Geethika,1BF24CS090")
