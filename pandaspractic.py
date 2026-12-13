import pandas as pd
import numpy as np



df = pd.read_csv("richest_people_2026.csv")


def categorize_years_in_power(series: pd.Series, labels: tuple[str, str, str], missing_label: str = "Unknown") -> pd.Series:
    """Categorize years in power into under 5, 5-10, above 10, and missing."""
    short_label, medium_label, long_label = labels
    conditions = [
        series.isna(),
        series < 5,
        (series >= 5) & (series <= 10),
        series > 10,
    ]
    choices = [missing_label, short_label, medium_label, long_label]
    return pd.Series(np.select(conditions, choices, default=missing_label), index=series.index)


# *************************************************************************
# 1. Extract only the first name of each political leader into leader_first_name
print(SEP)
df["leader_first_name"] = df["political_leader"].astype("string").str.strip().str.split().str[0]
print("1. Sample leader_first_name:")
print(df[["political_leader", "leader_first_name"]].head(), "\n")

# *************************************************************************
# 2. Extract the four-digit year from political_leader into power_start_year (preserve missing values safely)
print(SEP)
df["power_start_year"] = (
    pd.to_numeric(df["political_leader"].astype("string").str.extract(r"\((\d{4})\)")[0], errors="coerce")
    .astype("Int64")
)
print("2. Sample power_start_year:")
print(df[["political_leader", "power_start_year"]].head(), "\n")

# *************************************************************************
# 3. Calculate years_in_power using 2026
print(SEP)
df["years_in_power"] = 2026 - df["power_start_year"]
print("3. Sample years_in_power:")
print(df[["political_leader", "power_start_year", "years_in_power"]].head(), "\n")

# *************************************************************************
# 4. Create leader_experience: Beginner (<5), Intermediate (5-10), Experienced (>10), handling missing values
print(SEP)
df["leader_experience"] = categorize_years_in_power(
    df["years_in_power"],
    labels=("Beginner", "Intermediate", "Experienced"),
    missing_label="Unknown",
)
print("4. leader_experience value counts:")
print(df["leader_experience"].value_counts(), "\n")

# *************************************************************************
# 5. Display all billionaire records where country_long is India
print(SEP)
india_records = df[df["country_long"] == "India"]
print(f"5. Billionaire records where country_long is India ({len(india_records)} records):")
print(india_records[["billionaire_name", "country_long", "city", "political_leader"]], "\n")

# *************************************************************************
# 6. Count billionaire records in each continent
print(SEP)
continent_counts = df["continent"].value_counts()
print("6. Billionaire records per continent:")
print(continent_counts, "\n")

# *************************************************************************
# 7. Find the top 5 countries by billionaire record count
print(SEP)
top_5_countries = df["country_long"].value_counts().head(5)
print("7. Top 5 countries by billionaire record count:")
print(top_5_countries, "\n")

# *************************************************************************
# 8. Create is_top_10_military (1 for military rank 1-10, 0 otherwise; missing ranks treated as 0)
print(SEP)
df["is_top_10_military"] = df["military_power"].between(1, 10, inclusive="both").fillna(False).astype(int)
print("8. is_top_10_military value counts (missing ranks treated as 0):")
print(df["is_top_10_military"].value_counts(), "\n")

# *************************************************************************
# 9. Find leaders whose current tenure started after 2020
print(SEP)
leaders_after_2020 = df.loc[df["power_start_year"] > 2020, "political_leader"].dropna().unique()
print(f"9. Leaders whose current tenure started after 2020 ({len(leaders_after_2020)} unique):")
print(leaders_after_2020, "\n")

# *************************************************************************
# 10. Find the continent with the lowest average military rank
print(SEP)
avg_military_by_continent = df.groupby("continent")["military_power"].mean().sort_values()
lowest_avg_continent = avg_military_by_continent.idxmin()
print("10. Average military rank by continent:")
print(avg_military_by_continent)
print(f"Continent with the lowest average military rank: {lowest_avg_continent}\n")

# *************************************************************************
# 11. Create city_country by joining city and country_long with a comma and space
print(SEP)
df["city_country"] = df["city"].astype("string") + ", " + df["country_long"].astype("string")
print("11. Sample city_country:")
print(df[["city", "country_long", "city_country"]].head(), "\n")

# *************************************************************************
# 12. Count the number of unique political leader names
print(SEP)
leader_names = df["political_leader"].astype("string").str.replace(r"\s*\(\d{4}\)$", "", regex=True).str.strip()
unique_leader_count = leader_names.nunique()
print(f"12. Number of unique political leader names: {unique_leader_count}\n")

# *************************************************************************
# 13. Display all records where currency is USD, ignoring case differences
print(SEP)
usd_records = df[df["currency"].astype("string").str.strip().str.upper() == "USD"]
print(f"13. Records where currency is USD ({len(usd_records)} records):")
print(usd_records[["billionaire_name", "country_long", "currency"]].head(10), "\n")

# *************************************************************************
# 14. Create leader_tenure_group: Short (<5), Medium (5-10), Long (>10), Unknown for missing
print(SEP)
df["leader_tenure_group"] = categorize_years_in_power(
    df["years_in_power"],
    labels=("Short", "Medium", "Long"),
    missing_label="Unknown",
)
print("14. leader_tenure_group value counts:")
print(df["leader_tenure_group"].value_counts(), "\n")

# *************************************************************************
# 15. Export the final engineered dataset to a new CSV file without the DataFrame index
print(SEP)
df.to_csv(OUTPUT_PATH, index=False)
print(f"15. Exported engineered dataset to: {OUTPUT_PATH}")
