"""
HW1 — Foundations of Data Science
Theme: Data preprocessing, EDA, PCA
Dataset: hotel_bookings.csv

SUBMISSION NOTES
- Implement functions exactly as named.
- Do NOT rename columns, and do NOT drop duplicates (beyond Task 1 rules).
- Expected cleaned shape on the official dataset: (119210, 33).
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ============================ CONSTANTS ============================
# Exact feature list for PCA. Do NOT change order or names.
PCA_FEATURES: List[str] = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "total_guests",
]


# ============================ TASK 1 ============================
def load_and_clean(csv_path: str) -> pd.DataFrame:
    """
    Task 1 — Load & Light Clean (simple instructions)

    What you will do:
    - Turn the reservation status date into a real date type.
    - Turn obvious numeric columns into real numbers (bad values become NaN).
    - Create a new column total_guests = adults + children + babies.
    - Remove rows where total_guests == 0 (bookings must have guests).
    - If adr (average daily rate) is negative, set it to NaN (do not drop the row).

    Why this matters:
    These steps make sure dates are real dates, numbers are real numbers,
    bookings make sense (no zero guests), and errors are marked as missing values.

    Expected shape on the official dataset:
    - (119210, 33) after cleaning.

    Return:
    - DataFrame with all original columns PLUS 'total_guests'.
    - Do NOT drop duplicates. Do NOT fill other missing values here.
    """

    # TODO 1 — Read the CSV file into a DataFrame

    #CSV_PATH = "HW1/hotel_bookings.csv" ??? Maybe not needed

    
    df = pd.read_csv(csv_path)    
    
        
    # TODO 2 — Convert reservation_status_date into a proper datetime (invalid -> NaT)
    
    
    if "reservation_status_date" in df.columns:
        df["reservation_status_date"] = pd.to_datetime(df["reservation_status_date"], errors = "coerce")

        #The coerce option will convert any invalid parsing into NaT (Not a Time)

    
    # TODO 3 — Convert obvious numeric columns to numbers (invalid -> NaN)
    numeric_cols = [
        "is_canceled", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies",
        "previous_cancellations", "previous_bookings_not_canceled",
        "booking_changes", "days_in_waiting_list", "adr",
        "required_car_parking_spaces", "total_of_special_requests",
        "arrival_date_year", "arrival_date_day_of_month",
    ]

    # loop through the columns you want to treat as numeric and -
    # keep the variable cols only if that column actually exists
    # existing_numeric = [cols for cols in numeric_cols if cols in df.columns]

    existing_numeric = []
    
    for cols in numeric_cols:
        if cols in df.columns:
            existing_numeric.append(cols) # same as above?


    # runs pd.to_numeric on each selected column
    # it tries to convert values to numbers.
    # anything not parsable becomes NaN
    
    df[existing_numeric] = df[existing_numeric].apply(pd.to_numeric, errors="coerce")
    
    
    # TODO 4 — Create total_guests = adults + children + babies (row-wise sum)

    # tries to fetch data columns e.g. "adults", if it exists get that column
    # fillna(0) replaces missing values with 0
    # index = df.index ensures addition aligns row by row
    # writes all of this into a new column called "total_guests"
    df["total_guests"] = (df.get("adults", pd.Series(np.nan, index=df.index)).fillna(0) + df.get("children", pd.Series(np.nan, index= df.index)).fillna(0) + df.get("babies", pd.Series(np.nan, index=df.index)).fillna(0))
    
    # cols = ["adults", "children", "babies"]
    # df["total_guests"] = df.filter(cols).fillna(0).sum(axis=1)



    
    # TODO 5 — Keep only rows where total_guests > 0

    # create a copy of the total_guest column where the total_guest variable is more than 0
    df = df[df["total_guests"] > 0].copy()
    
    # TODO 6 — Handle negative prices: if adr < 0, set it to NaN (do NOT drop the row)

    # uses a boolean to find rows where adr is negative, sets those entries to NaN
    if "adr" in df.columns:
        df.loc[df["adr"] < 0, "adr"] = np.nan

    
    # TODO 7 — Return the cleaned DataFrame

    return df
   
    
# ============================ TASK 2 ============================
def numeric_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """
    Task 2 — Basic Numeric KPIs (simple instructions)

    What you will do:
    - Take the cleaned DataFrame from Task 1.
    - Compute a few key numbers (no plotting/printing).
    - Return them in a small dictionary.

    KPIs to compute:
    - rows          -> number of rows in the cleaned data
    - cols          -> number of columns
    - cancel_rate   -> mean of is_canceled
    - adr_p95       -> 95th percentile of adr
    - avg_stay_len  -> mean of total nights
                       (stays_in_week_nights + stays_in_weekend_nights)
    """

    # TODO 1 — rows
    
    # len() method counts the rows in df and then parse the length into a
    # int value and stores it in rows (float returned nothing?? didn't work)
    
    rows = int(df.shape[0])

    # TODO 2 — cols
    
    # same as above but it counts the columns by indexing to 1 (0 = rows, 1 = columns) (same as above? float didn't work, returned nothing)
    
    cols = int(df.shape[1])

    # TODO 3 — cancel_rate
    
    # uses the mean() method to compute the mean of is_canceled
    
    cancel_rate = float(df["is_canceled"].mean())

    # TODO 4 — adr_p95
    
    # same as above, it uses a built-in method quantile() to return the 95th quantile of adr in df
    
    adr_p95 = float(df["adr"].quantile(0.95))

    # TODO 5 — avg_stay_len
    
    # creates a new df where you add rows, axis = 1 makes sure that it is row-wise
    # min_count=1 ensures that if both are missing, the rows total is NaN.
    
    total_nights = df[["stays_in_week_nights", "stays_in_weekend_nights"]].sum(axis=1, min_count=1)
    
    avg_stay_len = float(total_nights.mean())


    # TODO 6 — package & return
    
    return {"rows": rows, "cols": cols, "cancel_rate": cancel_rate,"adr_p95": adr_p95, "avg_stay_len": avg_stay_len}

    

# ============================ TASK 3 ============================
def categorical_cancel_stats(df: pd.DataFrame) -> Dict[str, object]:
    """
    Task 3 — Categorical EDA (simple instructions)

    What you will do:
    - Use the cleaned DataFrame from Task 1.
    - Compute cancellation rates (mean of is_canceled) by:
        * hotel        -> hotel_rates (dict)
        * deposit_type -> deposit_rates (dict)
    - Find the market segment with the highest cancel rate among
      segments with at least 500 rows -> ('segment', rate_float).
    """

    # TODO 1 — hotel_rates
    
    # grouping together the entry "hotel" with the mean of the entry "is_canceled"
    # then using the built in method to_dict() to write over the result to the dictionary hotel_rate_series
        
    hotel_rates_series = df.groupby("hotel")["is_canceled"].mean().to_dict()

    # TODO 2 — deposit_rates
    
    # the same steps as done above, with hotel_rates using dataframe.groupby method
    
    deposit_rates_series = df.groupby("deposit_type")["is_canceled"].mean().to_dict()

    # TODO 3 — top_segment_500
    
    # the steps below groups the rows by market_segment, looks only at the is_canceled column, and calculates two summaries per group:
    # mean, the average of is_canceled.
    # count, how many non-missing is_canceled values there are in each segment.
    # The result is a DataFrame indexed by market_segment with two columns: mean and count.
    
    stats = df.groupby("market_segment")["is_canceled"].agg(["mean", "count"])
    stats = stats[stats["count"] >= 500]
    
    # the code below checks if stats is empty, if it is not empty it finds the index label (segment name) where the mean column is largest.
    
    
    if len(stats) == 0:
        top_segment_500 = (None, np.nan)
    else:
        top_name = stats["mean"].idxmax()
        top_segment_500 = (top_name, float(stats.loc[top_name, "mean"])) # returns a tuple of (segment_name, cancellation_rate), where the rate is a float in [0, 1].

    # TODO 4 — return dict
    
    # loop over each key value pair in the pandas series to build a plain python dictionary
    # where: the keys are the series index labels aka "City Hotel" and the values are the 
    # numeric rates.
    # and in the end, include the top_segment in the return statement, which is the answer to
    # the initial question: Find the market segment with the highest cancel rate among segments with at least 500 rows -> ('segment', rate_float).
    
    return {
        "hotel_rates": {key: float(value) for key, value in hotel_rates_series.items()},
        "deposit_rates": {key: float(value) for key, value in deposit_rates_series.items()},
        "top_segment_500": top_segment_500
    }
    

# ============================ TASK 4 ============================
def build_pca_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Task 4 — Build PCA-ready Matrix (simple instructions)

    What you will do:
    - Use the cleaned DataFrame from Task 1.
    - Select EXACTLY the 14 numeric features in PCA_FEATURES (in order).
    - Median-impute missing values, then standardize (z-score).
    - Return a NumPy array with shape (n_samples, 14), no NaNs.
    """

    # TODO 1 — select columns in order
    
    x_df = df[PCA_FEATURES].copy()
    
    # TODO 2 — median imputation
    
    imputer = SimpleImputer(strategy='median')
    
    x_df_imputed = imputer.fit_transform(x_df)
    
    # TODO 3 — standardize
    
    scaler = StandardScaler()
    
    x_df_scaled = scaler.fit_transform(x_df_imputed)

    
    # TODO 4 — return array
    
    return x_df_scaled

# ============================ TASK 5 ============================
def run_pca(X: np.ndarray, n_components: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Task 5 — Run PCA (simple instructions)

    What you will do:
    - Take the PCA-ready matrix X from Task 4 (no NaNs, standardized; shape: (n_samples, 14)).
    - Fit PCA with n_components=3.
    - Return TWO arrays:
        1) explained_variance_ratio_ -> shape (3,)
        2) components_               -> shape (3, 14)
    """

    # TODO 1 — init PCA
    
    # Sets up a PCA model. This says: “I want to find the top n_components directions (patterns) in the data that capture the most variation.”
    
    pca = PCA(n_components=n_components)
        
    # TODO 2 — fit
    
    # Learns the decomposition from X: directions of maximum variance (components) and how much variance each explains. 
    
    # Look at all the rows of X and figure out those main directions.

    pca.fit(X)
    
    # TODO 3 — grab arrays
    
    # evr  = (explained variance ratio) :
    # A 1D array of length 3 (if n_components=3).
    # Tells you how much of the data’s information each component keeps.
    # Example: [0.45, 0.25, 0.10] means PC1 explains 45%, PC2 explains 25%, PC3 explains 10%.
    
    # comps (components) : 
    # A 2D array shaped (3, 14).
    # Each row is one principal component (PC1, PC2, PC3).
    # Each column shows how much one of the original 14 features contributes to that component.
    
    evr = pca.explained_variance_ratio_
    comps = pca.components_
    
    # TODO 4 — return'
    
    return evr, comps
   
# ============================ END OF FILE ============================


