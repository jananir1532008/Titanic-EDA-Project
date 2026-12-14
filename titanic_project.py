# PROJECT 01: Exploratory Data Analysis (EDA) on Titanic
# Domain: Data Science & AI
# Tools: Python, Pandas, Seaborn, Matplotlib

# -------------------- 1. Import libraries --------------------
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

print("\nPROJECT 01: TITANIC EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# -------------------- 2. Load the dataset --------------------
df = sns.load_dataset("titanic")

print("\n1. DATASET SIZE")
print("Rows and columns:", df.shape)

# -------------------- 3. Inspect the dataset --------------------
print("\n2. FIRST FIVE ROWS")
print(df.head())

print("\n3. DATASET INFORMATION")
df.info()

print("\n4. SUMMARY STATISTICS")
print(df.describe())

print("\n5. COLUMN NAMES")
print(df.columns.tolist())

# -------------------- 4. Find missing values --------------------
print("\n6. MISSING VALUES BEFORE CLEANING")
print(df.isna().sum())

# -------------------- 5. Handle missing values --------------------
# Fill missing age values with the median age for the same passenger
# class and sex. This uses similar passenger groups.
df["age"] = df["age"].fillna(
    df.groupby(["pclass", "sex"], observed=True)["age"].transform("median")
)

# Fill any age values still missing with the overall median.
df["age"] = df["age"].fillna(df["age"].median())

# Fill missing embarked values with the most common value.
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# Drop deck because this column contains many missing values.
df = df.drop(columns=["deck"])

print("\n7. MISSING VALUES AFTER CLEANING")
print(df.isna().sum())

# -------------------- 6. Check duplicates and data types --------------------
duplicate_count = df.duplicated().sum()
print("\n8. NUMBER OF EXACT DUPLICATE ROWS:", duplicate_count)

# We count duplicates but do not automatically delete them.
# There is no unique passenger ID here to confirm identical-looking rows
# are actually the same passenger.

for column in ["sex", "embarked", "class", "who", "adult_male", "alone"]:
    if column in df.columns:
        df[column] = df[column].astype("category")

print("\n9. DATA TYPES AFTER CLEANING")
print(df.dtypes)

# -------------------- 7. Survival by sex --------------------
print("\n10. SURVIVAL RATE BY SEX")
survival_by_sex = df.groupby("sex", observed=True)["survived"].agg(
    ["mean", "count"]
)
survival_by_sex = survival_by_sex.rename(
    columns={"mean": "survival_rate", "count": "passenger_count"}
)
survival_by_sex["survival_percent"] = (
    survival_by_sex["survival_rate"] * 100
).round(1)
print(survival_by_sex.round(3))

# -------------------- 8. Survival by passenger class --------------------
print("\n11. SURVIVAL RATE BY PASSENGER CLASS")
survival_by_class = df.groupby("pclass", observed=True)["survived"].agg(
    ["mean", "count"]
)
survival_by_class = survival_by_class.rename(
    columns={"mean": "survival_rate", "count": "passenger_count"}
)
survival_by_class["survival_percent"] = (
    survival_by_class["survival_rate"] * 100
).round(1)
print(survival_by_class.round(3))

# -------------------- 9. Create age groups and compare --------------------
print("\n12. SURVIVAL RATE BY AGE GROUP")
age_bins = [0, 12, 18, 40, 60, 100]
age_labels = ["Child", "Teen", "Adult", "Middle-aged", "Senior"]

df["age_band"] = pd.cut(
    df["age"],
    bins=age_bins,
    labels=age_labels,
    include_lowest=True
)

survival_by_age = df.groupby("age_band", observed=True)["survived"].agg(
    ["mean", "count"]
)
survival_by_age = survival_by_age.rename(
    columns={"mean": "survival_rate", "count": "passenger_count"}
)
survival_by_age["survival_percent"] = (
    survival_by_age["survival_rate"] * 100
).round(1)
print(survival_by_age.round(3))

# -------------------- 10. Three findings --------------------
print("\n13. THREE FINDINGS")
print("-" * 55)

# Finding 1: Female compared with male passengers
sex_rates = df.groupby("sex", observed=True)["survived"].mean() * 100
if "female" in sex_rates.index and "male" in sex_rates.index:
    print(
        f"Finding 1: Female passengers had a survival rate of "
        f"{sex_rates['female']:.1f}%, while male passengers had "
        f"{sex_rates['male']:.1f}%."
    )

# Finding 2: Passenger class with highest survival rate
class_rates = df.groupby("pclass", observed=True)["survived"].mean() * 100
best_class = class_rates.idxmax()
print(
    f"Finding 2: Passenger class {best_class} had the highest survival "
    f"rate at {class_rates.loc[best_class]:.1f}%."
)

# Finding 3: Age group with highest survival rate
age_rates = df.groupby("age_band", observed=True)["survived"].mean() * 100
age_rates = age_rates.dropna()
best_age_group = age_rates.idxmax()
print(
    f"Finding 3: The {best_age_group} age group had the highest survival "
    f"rate at {age_rates.loc[best_age_group]:.1f}%."
)

# -------------------- 11. Charts --------------------
print("\n14. CREATING CHARTS...")

survival_by_sex["survival_rate"].plot(
    kind="bar", title="Survival Rate by Sex",
    xlabel="Sex", ylabel="Survival rate", ylim=(0, 1)
)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

survival_by_class["survival_rate"].plot(
    kind="bar", title="Survival Rate by Passenger Class",
    xlabel="Passenger class", ylabel="Survival rate", ylim=(0, 1)
)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

survival_by_age["survival_rate"].plot(
    kind="bar", title="Survival Rate by Age Group",
    xlabel="Age group", ylabel="Survival rate", ylim=(0, 1)
)
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

print("\nPROJECT COMPLETED SUCCESSFULLY!")
