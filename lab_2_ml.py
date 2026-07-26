import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity


# ---------- A1 ----------
def get_rank(X):
    return np.linalg.matrix_rank(X)


def get_product_costs(X, y):
    return np.linalg.pinv(X) @ y


# ---------- A2 ----------
def classify_rich_poor(X, y, threshold):
    labels = np.where(y > threshold, "RICH", "POOR")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, labels)
    predictions = model.predict(X)
    accuracy = accuracy_score(labels, predictions)
    return labels, accuracy


# ---------- A3 ----------
def my_mean(data):
    total = 0.0
    for x in data:
        total += x
    return total / len(data)


def my_variance(data):
    m = my_mean(data)
    total = 0.0
    for x in data:
        total += (x - m) ** 2
    return total / len(data)


def time_function(func, data, runs=10):
    start = time.perf_counter()
    for _ in range(runs):
        func(data)
    return (time.perf_counter() - start) / runs


def sample_vs_population_mean(df, column, value, pop_mean):
    sample_mean = df[df["Day"] == value]["Price"].mean() if column == "Day" \
        else df[df["Month"] == value]["Price"].mean()
    return sample_mean, sample_mean - pop_mean


def stock_probabilities(df):
    loss_prob = len(list(filter(lambda x: x < 0, df["Chg%"]))) / len(df)
    wed_df = df[df["Day"] == "Wed"]
    profit_and_wed = len(wed_df[wed_df["Chg%"] > 0]) / len(df)
    profit_given_wed = len(wed_df[wed_df["Chg%"] > 0]) / len(wed_df)
    return loss_prob, profit_and_wed, profit_given_wed


def plot_chg_vs_day(df, path):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="Day", y="Chg%", hue="Day", legend=False)
    plt.title("Chg% vs Day of Week")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# ---------- A4 / A8 ----------
def explore_and_impute(df):
    df = df.replace("?", np.nan)
    numeric_cols = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    stats = []
    for c in numeric_cols:
        col = df[c]
        stats.append({
            "Attribute": c,
            "Mean": col.mean(),
            "Variance": col.var(),
            "Missing": col.isna().sum(),
        })
    stats_df = pd.DataFrame(stats)

    for c in df.columns:
        if c in numeric_cols:
            fill_value = df[c].mean() if c == "age" else df[c].median()
            df[c] = df[c].fillna(fill_value)
        else:
            mode = df[c].mode()
            df[c] = df[c].fillna(mode[0] if not mode.empty else "f")

    return stats_df, df


# ---------- A5 / A6 ----------
def get_binary_columns(df):
    binary_cols = []
    for c in df.columns:
        values = set(df[c].dropna().unique())
        if values.issubset({"t", "f", "F", "M", 0, 1}):
            binary_cols.append(c)
    return binary_cols


def jaccard_and_smc(a, b):
    f11 = np.sum((a == 1) & (b == 1))
    f10 = np.sum((a == 1) & (b == 0))
    f01 = np.sum((a == 0) & (b == 1))
    f00 = np.sum((a == 0) & (b == 0))
    jc = f11 / (f01 + f10 + f11)
    smc = (f11 + f00) / len(a)
    return jc, smc


def cosine_sim(vec_a, vec_b):
    return cosine_similarity(vec_a, vec_b)[0][0]


# ---------- A7 ----------
def plot_similarity_heatmaps(df, n, path):
    subset = df.iloc[:n].copy()
    binary_cols = get_binary_columns(subset)
    for c in binary_cols:
        subset[c] = subset[c].map({"t": 1, "f": 0, "F": 1, "M": 0})
    binary_matrix = subset[binary_cols].fillna(0).astype(int).values

    encoded = pd.get_dummies(subset.drop(columns=["Record ID", "Condition"], errors="ignore"))
    full_matrix = encoded.astype(float).values

    jc_matrix = np.zeros((n, n))
    smc_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            jc_matrix[i, j], smc_matrix[i, j] = jaccard_and_smc(binary_matrix[i], binary_matrix[j])
    cos_matrix = cosine_similarity(full_matrix)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.heatmap(jc_matrix, ax=axes[0]).set_title("Jaccard")
    sns.heatmap(smc_matrix, ax=axes[1]).set_title("SMC")
    sns.heatmap(cos_matrix, ax=axes[2]).set_title("Cosine")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# ---------- A9 ----------
def normalize_data(df):
    df = df.copy()
    cols = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]
    df[cols] = MinMaxScaler().fit_transform(df[cols])
    return df


# ---------- O1 ----------
def square_submatrix_costs(X, y):
    costs_1 = np.linalg.solve(X[:3], y[:3])
    costs_2 = np.linalg.solve(X[3:6], y[3:6])
    return costs_1, costs_2


def main():
    excel_file = r"C:\Users\imcha\Downloads\Lab Session Data (1) (1).xlsx"# keep the file in the same folder as this script
    xls = pd.ExcelFile(excel_file)

    print("A1: Rank and Product Costs")
    df_purchase = pd.read_excel(xls, "Purchase data")
    X = df_purchase[["Candies (#)", "Mangoes (Kg)", "Milk Packets (#)"]].values
    y = df_purchase["Payment (Rs)"].values
    print("Rank of X:", get_rank(X))
    print("Product costs:", np.round(get_product_costs(X, y), 2))
    # A1 loads the purchase sheet into X (features) and y (payment).
    # matrix_rank tells us how many features are truly independent.
    # pinv() solves Xc = y even when X isn't square, giving the per-unit cost of each item.

    print("\nA2: RICH vs POOR Classification")
    labels, accuracy = classify_rich_poor(X, y, threshold=200)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    # A2 labels each customer RICH/POOR based on payment > 200,
    # then trains a Decision Tree to learn that split from candies/mangoes/milk data.

    print("\nA3: IRCTC Stock Analysis")
    df_stock = pd.read_excel(xls, "IRCTC Stock Price")
    prices = df_stock["Price"].values
    print("NumPy mean/var:", np.mean(prices), np.var(prices))
    print("Custom mean/var:", my_mean(prices), my_variance(prices))
    print("Time (numpy mean):", time_function(np.mean, prices))
    print("Time (custom mean):", time_function(my_mean, prices))
    pop_mean = np.mean(prices)
    wed_mean, wed_diff = sample_vs_population_mean(df_stock, "Day", "Wed", pop_mean)
    apr_mean, apr_diff = sample_vs_population_mean(df_stock, "Month", "Apr", pop_mean)
    print("Wednesday mean/diff:", wed_mean, wed_diff)
    print("April mean/diff:", apr_mean, apr_diff)
    loss_p, wed_profit_p, cond_p = stock_probabilities(df_stock)
    print("P(loss):", loss_p, "P(profit & Wed):", wed_profit_p, "P(profit|Wed):", cond_p)
    plot_chg_vs_day(df_stock, r"C:\Users\imcha\Downloads\irctc_scatter_plot.png")
    # A3 compares hand-written mean/variance functions against NumPy's versions,
    # for both correctness and speed (average over 10 runs).
    # It then checks if Wednesday/April prices behave differently from the overall average,
    # calculates loss/profit probabilities from Chg%, and plots Chg% by weekday.

    print("\nA4/A8: Thyroid Data Exploration and Imputation")
    df_thyroid = pd.read_excel(xls, "thyroid0387_UCI")
    stats_df, df_imputed = explore_and_impute(df_thyroid)
    print(stats_df)
    print("Missing values left:", df_imputed.isna().sum().sum())
    # A4 replaces '?' with NaN, converts numeric columns properly, and reports
    # mean/variance/missing count per numeric attribute.
    # A8 fills missing values: mean for age, median for the other (skewed) numeric
    # columns, and mode for categorical columns.

    print("\nA5/A6: Similarity Between First Two Records")
    binary_cols = get_binary_columns(df_imputed)
    v0 = df_imputed.iloc[0][binary_cols].map({"t": 1, "f": 0, "F": 1, "M": 0}).values.astype(int)
    v1 = df_imputed.iloc[1][binary_cols].map({"t": 1, "f": 0, "F": 1, "M": 0}).values.astype(int)
    jc, smc = jaccard_and_smc(v0, v1)
    print("JC:", jc, "SMC:", smc)
    encoded = pd.get_dummies(df_imputed.drop(columns=["Record ID", "Condition"]))
    cos = cosine_sim(encoded.iloc[[0]].astype(float).values, encoded.iloc[[1]].astype(float).values)
    print("Cosine similarity:", cos)
    # A5 uses only the binary (t/f, M/F) attributes of records 0 and 1 to compute
    # Jaccard and Simple Matching coefficients.
    # A6 one-hot encodes all attributes of the same two records and compares them
    # with cosine similarity instead.

    print("\nA7: Heatmaps for First 20 Records")
    plot_similarity_heatmaps(df_imputed, 20, r"C:\Users\imcha\Downloads\similarity_heatmaps.png")
    # A7 repeats the JC/SMC/Cosine calculation for every pair among the first
    # 20 records and visualizes the three similarity matrices as heatmaps.

    print("\nA9: Normalization")
    df_normalized = normalize_data(df_imputed)
    print(df_normalized[["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]].head(3))
    # A9 scales the wide-range numeric columns (age, TSH, T3, TT4, T4U, FTI, TBG)
    # to a 0-1 range using Min-Max normalization.

    print("\nO1: Square Submatrix Check")
    costs_1, costs_2 = square_submatrix_costs(X, y)
    print("Costs from rows 0-2:", np.round(costs_1, 2))
    print("Costs from rows 3-5:", np.round(costs_2, 2))
    # O1 picks two different 3x3 slices of the purchase data and solves them
    # directly (np.linalg.solve). Both slices give the same item costs as the
    # full pseudo-inverse solution in A1, confirming the system is consistent.


if __name__ == "__main__":
    main()