import pandas as pd
import numpy as np
#LOAD DATA AND ADD COLUMN NAMES
customer_cols = ["customer_id", "Gender", "age", "driving_licence_present",
                 "region_code", "previously_insured", "vehicle_age", "vehicle_damage"]

policy_cols = ["customer_id", "annual_premium", "sales_channel_code", "vintage", "response"]

df_customer = pd.read_csv(r"C:\Users\Ankita\customer_details.csv", header=None, names=customer_cols)
print(df_customer)
df_policy = pd.read_csv(r"C:\Users\Ankita\customer_policy_details.csv", header=None, names=policy_cols)
print(df_policy)


# Summary of null values column-wise
null_summary = df_customer.isnull().sum().reset_index()
null_summary.columns = ['Column', 'Null Count']
print("Null Values Summary of customer table:")
print(null_summary)


null_summary = df_policy.isnull().sum().reset_index()
null_summary.columns = ['Column', 'Null Count']
print("Null Values Summary of policy table:")
print(null_summary)

# Drop rows where customer_id is null
customer_null = df_customer.dropna(subset=['customer_id'])
policy_null = df_policy.dropna(subset=['customer_id'])
print(customer_null)
print(policy_null)

# Replace nulls: numeric = mean, categorical = mode
# Replace nulls in customer dataset
for col in df_customer.columns:
    if df_customer[col].dtype != 'object':
        df_customer[col] = df_customer[col].fillna(df_customer[col].mean())
    else:
        df_customer[col] = df_customer[col].fillna(df_customer[col].mode()[0])

# Replace nulls in policy dataset
for col in df_policy.columns:
    if df_policy[col].dtype != 'object':
        df_policy[col] = df_policy[col].fillna(df_policy[col].mean())
    else:
        df_policy[col] = df_policy[col].fillna(df_policy[col].mode()[0])

# Handling Outliers Using IQR Method (Corrected)
# Customer dataset numeric columns
customer_numeric = ["age", "region_code"]

print("\n--- OUTLIER SUMMARY (customer_df) ---")
for col in customer_numeric:
    Q1 = df_customer[col].quantile(0.25)
    Q3 = df_customer[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df_customer[(df_customer[col] < lower) | (df_customer[col] > upper)][col].count()
    print(f"{col}: {outliers} outliers before")

    mean_value = df_customer[col].mean()
    df_customer[col] = np.where((df_customer[col] < lower) | (df_customer[col] > upper),
                                mean_value, df_customer[col])

print("\n Customer outliers replaced.\n")

#
# Policy dataset numeric columns
policy_numeric = ["annual_premium", "sales_channel_code", "vintage"]

print("\n--- OUTLIER SUMMARY (policy_df) ---")
for col in policy_numeric:
    Q1 = df_policy[col].quantile(0.25)
    Q3 = df_policy[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df_policy[(df_policy[col] < lower) | (df_policy[col] > upper)][col].count()
    print(f"{col}: {outliers} outliers before")

    mean_value = df_policy[col].mean()
    df_policy[col] = np.where((df_policy[col] < lower) | (df_policy[col] > upper),
                              mean_value, df_policy[col])

print("\n Policy outliers replaced.\n")


# Remove White Spaces + Convert to UPPERCASE (Combined Step)
for col in df_customer.select_dtypes(include='object').columns:
    df_customer[col] = df_customer[col].str.strip().str.upper()

for col in df_policy.select_dtypes(include='object').columns:
    df_policy[col] = df_policy[col].str.strip().str.upper()

# # Convert Categorical Columns to Dummy Variables

categorical_cols = df_customer.select_dtypes(include='object').columns.tolist()
categorical_cols.remove('Gender')  # keep Gender as-is
categorical_cols.remove('vehicle_age')  # keep vehicle_age as-is
cust = pd.get_dummies(df_customer, columns=categorical_cols, drop_first=True)

# Remove Duplicate Rows
df_customer.drop_duplicates(inplace=True)
df_policy.drop_duplicates(inplace=True)


# CREATE MASTER TABLE (MERGE BOTH DATASETS)

master_df = pd.merge(df_customer, df_policy, on="customer_id", how="inner")

print("\n Master Table Created Successfully!")
master_df.to_csv("cleaned_master_table.csv",index=False)
print("\nMaster Table Preview:\n")
print(master_df.head())
print("\nShape of Master Table:", master_df.shape)

print(f"All Columns : {master_df.columns}")

#  DATA ANALYSIS & BUSINESS INSIGHTS
import seaborn as sns
import matplotlib.pyplot as plt
import os


os.makedirs("visuals", exist_ok=True)

# --- Clean Gender column to only MALE/FEMALE ---
df_customer["Gender"] = df_customer["Gender"].replace({
    "M": "MALE", "F": "FEMALE", "MALE": "MALE", "FEMALE": "FEMALE"
})
df_customer = df_customer[df_customer["Gender"].isin(["MALE", "FEMALE"])]

# Merge again if needed
master_df = pd.merge(df_customer, df_policy, on="customer_id", how="inner")

# ------------------------------------------------------------
# Gender-wise average premium
# ------------------------------------------------------------
gender_premium = master_df.groupby("Gender")["annual_premium"].mean().reset_index()
print("\nGender-wise Average Premium:\n", gender_premium)

plt.figure(figsize=(6,4))
sns.barplot(data=gender_premium, x="Gender", y="annual_premium", hue="Gender", legend=False, palette="Set2")
plt.title("Gender-wise Average Annual Premium")
plt.xlabel("Gender")
plt.ylabel("Average Annual Premium (Rs)")
plt.savefig("visuals/gender_premium_barplot.png")
plt.show()

# ------------------------------------------------------------
# Age-wise premium
# ------------------------------------------------------------
age_premium = master_df.groupby("age")["annual_premium"].mean().reset_index()
print("\nAge-wise Average Premium:\n", age_premium)
plt.figure(figsize=(10,5))
sns.lineplot(data=age_premium, x="age", y="annual_premium", marker="o", color="blue")
plt.title("Age-wise Average Annual Premium")
plt.xlabel("Age")
plt.ylabel("Average Annual Premium (Rs)")
plt.savefig("visuals/age_premium_trend.png")
plt.show()

# ------------------------------------------------------------
# Vehicle age-wise premium
# ------------------------------------------------------------
vehicle_premium = master_df.groupby("vehicle_age")["annual_premium"].mean().reset_index()
print("\n-Vehicle age wise Average Premium:\n", vehicle_premium)
plt.figure(figsize=(6,4))
sns.barplot(data=vehicle_premium, x="vehicle_age", y="annual_premium", hue="vehicle_age", legend=False, palette="viridis")
plt.title("Vehicle Age-wise Average Annual Premium")
plt.xlabel("Vehicle Age")
plt.ylabel("Average Annual Premium (Rs)")
plt.savefig("visuals/vehicle_age_premium.png")
plt.show()

#--------------------------------------------------------------------
# Age vs Annual Premium
#--------------------------------------------------------------------

plt.figure(figsize=(6,4))
sns.heatmap(master_df[['age','annual_premium']].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation: Age vs Annual Premium")
plt.savefig("visuals/age_premium_correlation.png")
plt.show()


# RELATIONSHIP ANALYSIS: Age vs Annual Premium

# Calculate correlation coefficient
corr_value = master_df[["age", "annual_premium"]].corr().iloc[0,1]
print(f"\nCorrelation between Age and Annual Premium: {corr_value:.5f}")

# Interpret correlation





if corr_value < -0.5:
    interpretation = "Strong Negative Relationship"



elif corr_value > 0.5:
    interpretation = "Strong Positive Relationship"


else:
    interpretation = "No Significant Relationship"

print("Interpretation:", interpretation)


