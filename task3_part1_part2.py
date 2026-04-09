import pandas as pd
data = {
    "Name": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"],
    "Age": [20, 21, 19, 22, 20, 21, 23, 20, 19, 22, 21, 20, 23, 22, 21],
    "Gender": ["F", "M", "F", "M", "F", "M", "M", "F", "F", "M", "M", "F", "M", "F", "M"],
    "Score": [85, 78, 92, 70, 88, 76, 65, 90, 95, 60, 82, 89, 73, 91, 77],
    "Passed": ["Yes", "Yes", "Yes", "No", "Yes", "Yes", "No", "Yes", "Yes", "No", "Yes", "Yes", "No", "Yes", "Yes"]
}
index_labels = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14", "S15"]
df = pd.DataFrame(data, index=index_labels)
print(df)
df.to_csv("my_dataset.csv")
df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())     
print(df.info())      
print(df.describe())  

df = df.fillna({"Age": df["Age"].median(), "Embarked": df["Embarked"].mode()[0]})

df = df.drop("Cabin", axis=1)

df = df.drop_duplicates()
print(df.isnull().sum())
print("Cabin" in df.columns)
print(df.shape)

# 2. Data Analysis using groupby
print("\n=== Data Analysis ===")

# Survival rate by gender
survival_by_gender = df.groupby('Sex')['Survived'].mean()
print("Survival rate by gender:")
print(survival_by_gender)

# Survival rate by class (Pclass)
survival_by_class = df.groupby('Pclass')['Survived'].mean()
print("\nSurvival rate by class:")
print(survival_by_class)

# Average age per class
avg_age_by_class = df.groupby('Pclass')['Age'].mean()
print("\nAverage age per class:")
print(avg_age_by_class)

# Survival rate by age group
bins = [0, 13, 19, 61, 100]  # Child (0-12), Teen (13-18), Adult (19-60), Senior (61+)
labels = ['Child', 'Teen', 'Adult', 'Senior']
df['age_group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
survival_by_age_group = df.groupby('age_group')['Survived'].mean()
print("\nSurvival rate by age group:")
print(survival_by_age_group)

# 3. Filtering
print("\n=== Filtering ===")

# List female passengers who survived
female_survivors = df[(df['Sex'] == 'female') & (df['Survived'] == 1)]
print("Female passengers who survived:")
print(female_survivors[['Name', 'Age', 'Pclass']].head(10))  # Show first 10

# List children who survived
children_survivors = df[(df['Age'] <= 12) & (df['Survived'] == 1)]
print("\nChildren who survived:")
print(children_survivors[['Name', 'Age', 'Pclass']].head(10))

# List passengers in 1st class with high survival probability (survivors)
first_class_survivors = df[(df['Pclass'] == 1) & (df['Survived'] == 1)]
print("\nPassengers in 1st class who survived:")
print(first_class_survivors[['Name', 'Age', 'Sex']].head(10))

# 4. Insights
print("\n=== Insights ===")

# Who was more likely to survive by gender?
if survival_by_gender['female'] > survival_by_gender['male']:
    print("Females were more likely to survive than males.")
else:
    print("Males were more likely to survive than females.")

# Did class affect survival?
class_diff = survival_by_class.max() - survival_by_class.min()
if class_diff > 0.1:  # arbitrary threshold
    print("Yes, class affected survival rates significantly.")
else:
    print("Class had minimal impact on survival rates.")

# Were children prioritized?
child_survival = survival_by_age_group['Child']
adult_survival = survival_by_age_group['Adult']
if child_survival > adult_survival:
    print("Yes, children were prioritized (higher survival rate than adults).")
else:
    print("Children were not prioritized (lower or equal survival rate compared to adults).")

# What combination had the highest survival rate?
survival_by_gender_class = df.groupby(['Sex', 'Pclass'])['Survived'].mean()
max_combo = survival_by_gender_class.idxmax()
max_rate = survival_by_gender_class.max()
print(f"The combination with the highest survival rate was {max_combo[0]} in class {max_combo[1]} with {max_rate:.2%} survival rate.")