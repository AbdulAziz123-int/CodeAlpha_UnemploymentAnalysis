import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Dell\archivetempUnemployment in India.csv")

df.columns = df.columns.str.strip()

df.rename(columns={
    "Region": "State",
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate"
}, inplace=True)

df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

print("Dataset Shape:", df.shape)
print(df.info())
print(df.isnull().sum())

df.dropna(inplace=True)

plt.figure(figsize=(10, 5))
sns.histplot(df["Unemployment_Rate"], bins=20, kde=True)
plt.title("Distribution of Unemployment Rate")
plt.show()

plt.figure(figsize=(12, 6))
state_unemployment = df.groupby("State")["Unemployment_Rate"].mean().sort_values(ascending=False)
sns.barplot(x=state_unemployment.values, y=state_unemployment.index)
plt.title("Average Unemployment Rate by State")
plt.show()

plt.figure(figsize=(14, 6))
monthly_trend = df.groupby("Date")["Unemployment_Rate"].mean()
monthly_trend.plot()
plt.title("Monthly Unemployment Trend in India")
plt.ylabel("Unemployment Rate (%)")
plt.show()

covid_period = df[df["Date"] >= "2020-03-01"]

plt.figure(figsize=(14, 6))
sns.lineplot(data=covid_period, x="Date", y="Unemployment_Rate")
plt.title("Impact of COVID-19 on Unemployment Rate")
plt.show()

plt.figure(figsize=(8, 6))
corr = df[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

top_states = df.groupby("State")["Unemployment_Rate"].mean().sort_values(ascending=False).head(10)
print("\nTop 10 States with Highest Average Unemployment Rate:")
print(top_states)

print("\nInsights:")
print("1. COVID-19 period shows a significant rise in unemployment.")
print("2. Some states consistently report higher unemployment rates.")
print("3. Labour participation rate influences unemployment trends.")
print("4. Seasonal fluctuations can be observed across months.")
