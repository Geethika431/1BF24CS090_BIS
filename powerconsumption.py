
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("=" * 55)
print(" POWER CONSUMPTION PREDICTION USING GENETIC ALGORITHM")
print("=" * 55)

file_path = input("\nEnter dataset CSV path: ")

data = pd.read_csv(file_path)

print("\nDataset loaded successfully!")
print(data.head())

# Extract hour from date
data["date"] = pd.to_datetime(data["date"], errors="coerce")
data["hour"] = data["date"].dt.hour

# Select required features
features = [
    "lights",
    "T1",
    "RH_1",
    "T2",
    "RH_2",
    "T_out",
    "RH_out",
    "hour"
]

target = "Appliances"

data = data[features + [target]].dropna()

X = data[features]
y = data[target]

# Chronological train-test split
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]


# ==========================================
# 2. TRAIN PREDICTION MODEL
# ==========================================

print("\nTraining Power Consumption Model...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Training Completed!")

print("Mean Absolute Error:", round(mae, 2), "Wh")
print("R2 Score:", round(r2, 4))


# ==========================================
# 3. TAKE USER INPUT
# ==========================================

print("\n========== ENTER HOUSE DETAILS ==========")

T1 = float(input("Kitchen temperature (C): "))
RH1 = float(input("Kitchen humidity (%): "))

RH2 = float(input("Living room humidity (%): "))

Tout = float(input("Outside temperature (C): "))
RHout = float(input("Outside humidity (%): "))

hour = int(input("Current hour (0-23): "))

current_T2 = float(input("Current living room temperature (C): "))
current_lights = float(input("Current lighting consumption (Wh): "))

min_T2 = float(input("Minimum acceptable living room temperature (C): "))
max_T2 = float(input("Maximum acceptable living room temperature (C): "))

max_lights = float(input("Maximum lighting consumption (Wh): "))

if not 0 <= hour <= 23:
    raise ValueError("Hour must be between 0 and 23.")

if min_T2 >= max_T2:
    raise ValueError("Minimum temperature must be less than maximum.")

if not min_T2 <= current_T2 <= max_T2:
    raise ValueError("Current temperature must be within the acceptable range.")

if not 0 <= current_lights <= max_lights:
    raise ValueError("Current lighting consumption must be within the limit.")


# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================

def predict_consumption(T2, lights):

    input_data = pd.DataFrame([[
        lights,
        T1,
        RH1,
        T2,
        RH2,
        Tout,
        RHout,
        hour
    ]], columns=features)

    return model.predict(input_data)[0]


# Current consumption prediction
current_prediction = predict_consumption(
    current_T2,
    current_lights
)


# ==========================================
# 5. GENETIC ALGORITHM PARAMETERS
# ==========================================

POPULATION_SIZE = 30
GENERATIONS = 40

MUTATION_RATE = 0.15
ELITE_SIZE = 2

# Each chromosome contains:
# [Living room temperature, Lighting consumption]


# ==========================================
# 6. INITIALIZE POPULATION
# ==========================================

def initialize_population():

    population = []

    for i in range(POPULATION_SIZE):

        chromosome = [
            np.random.uniform(min_T2, max_T2),
            np.random.uniform(0, max_lights)
        ]

        population.append(chromosome)

    return np.array(population)


# ==========================================
# 7. FITNESS FUNCTION
# ==========================================

def fitness(chromosome):

    T2, lights = chromosome

    predicted = predict_consumption(T2, lights)

    # Lower predicted consumption is better
    return predicted


# ==========================================
# 8. SELECTION
# ==========================================

def selection(population, scores):

    candidates = np.random.choice(
        len(population), 3, replace=False
    )

    best = candidates[np.argmin(scores[candidates])]

    return population[best].copy()


# ==========================================
# 9. CROSSOVER
# ==========================================

def crossover(parent1, parent2):

    alpha = np.random.random()

    child = alpha * parent1 + (1 - alpha) * parent2

    return child


# ==========================================
# 10. MUTATION
# ==========================================

def mutation(child):

    if np.random.random() < MUTATION_RATE:

        child[0] += np.random.normal(
            0, (max_T2 - min_T2) * 0.1
        )

    if np.random.random() < MUTATION_RATE:

        child[1] += np.random.normal(
            0, max_lights * 0.1
        )

    # Maintain valid boundaries
    child[0] = np.clip(child[0], min_T2, max_T2)

    child[1] = np.clip(child[1], 0, max_lights)

    return child


# ==========================================
# 11. GENETIC ALGORITHM
# ==========================================

population = initialize_population()

best_solution = None
best_score = float("inf")

print("\n========== GENETIC ALGORITHM ==========")

for generation in range(GENERATIONS):

    scores = np.array([
        fitness(chromosome)
        for chromosome in population
    ])

    # Find best solution
    best_index = np.argmin(scores)

    if scores[best_index] < best_score:

        best_score = scores[best_index]

        best_solution = population[best_index].copy()

    # Elitism
    elite_indices = np.argsort(scores)[:ELITE_SIZE]

    new_population = [
        population[i].copy()
        for i in elite_indices
    ]

    # Generate new population
    while len(new_population) < POPULATION_SIZE:

        parent1 = selection(population, scores)

        parent2 = selection(population, scores)

        child = crossover(parent1, parent2)

        child = mutation(child)

        new_population.append(child)

    population = np.array(new_population)

    print(
        "Generation:", generation + 1,
        "| Best Consumption:",
        round(best_score, 2), "Wh"
    )


# ==========================================
# 12. FINAL OPTIMIZED RESULTS
# ==========================================

optimized_T2, optimized_lights = best_solution

optimized_consumption = predict_consumption(
    optimized_T2,
    optimized_lights
)

reduction = current_prediction - optimized_consumption

percentage = (
    reduction / current_prediction * 100
    if current_prediction > 0 else 0
)


# ==========================================
# 13. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 55)
print("             FINAL RESULTS")
print("=" * 55)

print("\nCURRENT CONDITIONS")

print("Living Room Temperature:",
      round(current_T2, 2), "C")

print("Lighting Consumption:",
      round(current_lights, 2), "Wh")

print("Predicted Power Consumption:",
      round(current_prediction, 2), "Wh")


print("\nOPTIMIZED CONDITIONS")

print("Recommended Living Room Temperature:",
      round(optimized_T2, 2), "C")

print("Recommended Lighting Consumption:",
      round(optimized_lights, 2), "Wh")

print("Optimized Predicted Consumption:",
      round(optimized_consumption, 2), "Wh")


print("\nENERGY OPTIMIZATION")

print("Predicted Reduction:",
      round(reduction, 2), "Wh")

print("Predicted Reduction Percentage:",
      round(percentage, 2), "%")

print("\nModel R2 Score:", round(r2, 4))

print("\nGenetic Algorithm Completed!")
print("Chinnakotla Geethika,1BF24CS090")