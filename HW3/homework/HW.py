from sklearn.impute import KNNImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt 
#import seaborn as sns

from matplotlib.colors import ListedColormap

from HW import *

RSEED = 8

"""
HW.py

This file contains the skeleton for the functions you need to implement as part of your homework.
Each function corresponds to a specific task and includes instructions on what is expected.
"""
    
#cleveland = pd.read_csv("/Users/theodorgyllner/Prog Projekt/Python/data-science-folder/myvenv/HW3/homework/datasets/cleveland.csv")
    
#test = pd.read_csv("/Users/theodorgyllner/Prog Projekt/Python/data-science-folder/myvenv/HW3/homework/datasets/hungary.csv")

# Task 2: Data Cleaning
def clean_data(df: pd.DataFrame):
    """
    Task: Data Cleaning
    --------------------
    This function should take a pandas DataFrame as input and return a cleaned DataFrame.
    
    Instructions:
    - Handle missing values in categorical and numerical columns separately.
    - Handle incorrect data points (e.g., negative or null weight values) (I know that there is no weight column!).
    - Ensure that in the cleaned dataframe all the missing or incorrect values are encoded as NaN.
    
    Parameters:
    df (pd.DataFrame): The input DataFrame to clean.

    Returns:
    pd.DataFrame: The cleaned DataFrame.
    missing_values_count (dict): A dictionary with the count of missing values per column after cleaning.
    """
    #create a copy of the dataframe recieved through argument, to not alter the original
    cleaned_dataframe = df.copy()
    
    #fram what I could tell, the missing values are only denoted with "?"
    #this above did not work, so this time we try every missing value label we can think of
    missing_value = ["", " ", "NA", "N/A", "na", "n/a", "NaN", "nan", "NULL", "Null", "null", "?", "*", "-"]
    
    #replace the missing values with NaN
    cleaned_dataframe.replace(missing_value, np.nan)
    
    #create a list consisting of the object types within the dataframe, aiming to target the strings and turning them into a number type, since the dataset contains both numeric numbers and numbers in string format
    object_columns = cleaned_dataframe.select_dtypes(include=["object"]).columns.to_list()
    
    for cols in object_columns:
        cleaned_dataframe[cols] = cleaned_dataframe[cols].astype("string").replace(missing_value, np.nan)
    
    #turn the string "numbers" into numeric numbers which can be used later on
    for cols in cleaned_dataframe.columns:
        if cols in object_columns:
            number = pd.to_numeric(cleaned_dataframe[cols])
            cleaned_dataframe[cols] = number

    #if this raises errors, try: include=[np.number]
    
    #create a numeric list to clean the negative numbers
    numeric_columns = cleaned_dataframe.select_dtypes(include="number")
    
    s = numeric_columns.min(axis=0) #axis=0 looks only at the columns and not the rows.
    negative_columns = list(s[s < 0].keys()) #gives us the names of the columns where the lowest number is negative
    
    #make the negative values NaN
    for col in negative_columns:
        cleaned_dataframe.loc[cleaned_dataframe[col] < 0, col] = np.nan
        
    
    #rewritten code to be more effective and not loop all over the place, jesus that was bad
    #this is slightly better although i am convinced there is a better way to do this... just not sure how
    #anyways, this follows the rules laid out in the jupyter notebook, if the values deviate, they are set to NaN
        

    # Age: under 18 or over 100 = NaN
    if "Age" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            cleaned_dataframe["Age"].between(18, 100) == False, "Age"
        ] = np.nan

    # Sex: {0,1}
    if "Sex" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["Sex"].isin([0, 1]), "Sex"
        ] = np.nan

    # ChestPainType: 1..4
    if "ChestPainType" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["ChestPainType"].isin([1, 2, 3, 4]),
            "ChestPainType"
        ] = np.nan

    # Chol: 1..600
    if "Chol" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["Chol"].between(1, 600),
            "Chol"
        ] = np.nan

    # RestECG: 0..4
    if "RestECG" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["RestECG"].between(0, 4),
            "RestECG"
        ] = np.nan

    # MaxHR: 1..250
    if "MaxHR" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["MaxHR"].between(1, 250),
            "MaxHR"
        ] = np.nan

    # ExAng: {0,1}
    if "ExAng" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["ExAng"].isin([0, 1]),
            "ExAng"
        ] = np.nan

    # Slope: 1..3
    if "Slope" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["Slope"].between(1, 3),
            "Slope"
        ] = np.nan

    # Ca: 0..3  
    if "Ca" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["Ca"].between(0, 3),
            "Ca"
        ] = np.nan

    # Thal: {3,6,7}
    if "Thal" in cleaned_dataframe.columns:
        cleaned_dataframe.loc[
            ~cleaned_dataframe["Thal"].isin([3, 6, 7]),
            "Thal"
        ] = np.nan
    
    #count the number of NaN variables in the dataframe
    missing_counts = cleaned_dataframe.isna().sum().to_dict()
    
    return cleaned_dataframe, missing_counts
    

# Task 3: Categorical Features Imputation
def impute_missing_categorical(df_train, df_val, df_test, categorical_columns):
    """
    Task: Categorical Features Imputation
    --------------------------------------
    This function should handle missing values in categorical columns using appropriate techniques.
    We will skip scaling and encoding to keep things simple.
    
    Instructions:
    - Create subsets of the input DataFrames (train, validation, test) with only the categorical columns.
    - Use KNNImputer with k=5 and weights set to 'distance' to fill missing values in the categorical columns.
    - Ensure that the imputed values are approximated to the nearest value in the original dataset for each column, to avoid artifacts like decimal values.
    - If any "new value" is equidistant from two original values, choose the smaller one.
    - Add the column names to the resulting DataFrames after imputation.
    - The imputed dataframes should only contain the categorical columns.

    Parameters:
    df_train (pd.DataFrame): The training DataFrame.
    df_val (pd.DataFrame): The validation DataFrame.
    df_test (pd.DataFrame): The test DataFrame.
    categorical_columns (list): A list of column names corresponding to categorical features.

    Returns:
    pd.DataFrame: The training DataFrame with imputed categorical features.
    pd.DataFrame: The validation DataFrame with imputed categorical features.
    pd.DataFrame: The test DataFrame with imputed categorical features.
    """

    #create the subsets specified in the instructions
    train_subset = df_train[categorical_columns].copy()
    validation_subset = df_val[categorical_columns].copy()
    test_subset = df_test[categorical_columns].copy()
    
    #check for values that are not numeric, if they are not numeric, 
    #we need to convert them. This is because KNN imputer only works with numeric values. 
    # KNN imputer will be used in the following steps.
    # https://numpy.org/doc/2.1/reference/generated/numpy.issubdtype.html
    for cols in categorical_columns:
        
        if not np.issubdtype(train_subset[cols].dtype, np.number):
            train_subset[cols] = pd.to_numeric(train_subset[cols])
        
        if not np.issubdtype(validation_subset[cols].dtype, np.number):
            train_subset[cols] = pd.to_numeric(validation_subset[cols])
        
        if not np.issubdtype(test_subset[cols].dtype, np.number):
            train_subset[cols] = pd.to_numeric(test_subset[cols])
        
    
    #with all the values being set to numeric, we can now use KNN
    #imputer according to the instructions specified in this file
    
    knn_imputer = KNNImputer(n_neighbors=5, weights="distance")
    
    train_subset_imputer = pd.DataFrame(knn_imputer.fit_transform(train_subset), index=train_subset.index, columns=categorical_columns)
    validation_subset_imputer = pd.DataFrame(knn_imputer.fit_transform(validation_subset), index=validation_subset.index, columns=categorical_columns)
    test_subset_imputer = pd.DataFrame(knn_imputer.fit_transform(test_subset), index=test_subset.index, columns=categorical_columns)
    
    #"Ensure that the imputed values are approximated to the 
    # nearest value in the original dataset for each column, 
    # to avoid artifacts like decimal values."
    #"f any "new value" is equidistant from two original values, 
    # choose the smaller one."
    
    #looping over the categorical columns
    for col in categorical_columns:
        #creating a sorted list without the NaN values (missing)
        #aka the "allowed columns"
        allowed = sorted([v for v in train_subset[col].dropna()])
        #getting the imputed columns from the KNNImputer
        #we want to map the decimal values from the Imputer results
        #to the nearest category in the "allowed" list.
        list_of_columns = train_subset_imputer[col].to_list()
        #looping over the row index (i) and the values (x)
        for i, x in enumerate(list_of_columns):
            #skip the values that are missing (NaN)
            if pd.isna(x):
                continue
            #choosing the closest allowed category to the value x
            #if two categories are equidistant we choose the smallest
            closest_allowed_category = min(allowed, key=lambda a: (abs(x - a), a))
            list_of_columns[i] = closest_allowed_category
        #putting the updated list back in the df column
        train_subset_imputer[col] = list_of_columns
    
    #repeat for validation and test
    
    for col in categorical_columns:
        allowed = sorted([v for v in validation_subset[col].dropna()])
        list_of_columns = validation_subset_imputer[col].to_list()
        for i, x in enumerate(list_of_columns):
            if pd.isna(x):
                continue
            closest_allowed_category = min(allowed, key=lambda a: (abs(x - a), a))
            list_of_columns[i] = closest_allowed_category
        validation_subset_imputer[col] = list_of_columns
    
    for col in categorical_columns:
        allowed = sorted([v for v in test_subset[col].dropna()])
        list_of_columns = test_subset_imputer[col].to_list()
        for i, x in enumerate(list_of_columns):
            if pd.isna(x):
                continue
            closest_allowed_category = min(allowed, key=lambda a: (abs(x - a), a))
            list_of_columns[i] = closest_allowed_category
        test_subset_imputer[col] = list_of_columns
        
    #Add the column names to the resulting DataFrames after imputation.
    
    train_subset_imputer = train_subset_imputer[categorical_columns]
    validation_subset_imputer = validation_subset_imputer[categorical_columns]
    test_subset_imputer = test_subset_imputer[categorical_columns]
    
    return train_subset_imputer, validation_subset_imputer, test_subset_imputer


# Task 4: Numerical Features Imputation
def impute_numerical_features(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, numerical_columns: list[str]):
    """
    Task: Numerical Features Imputation
    ------------------------------------
    This function should handle missing values in numerical columns using appropriate techniques.
    Again, we will skip scaling to keep things simple.
    
    Instructions:
    - The function should take three datasets as input: df_train, df_val, and df_test.
    - The function should return three datasets as output: train_imputed_lasso, val_imputed_lasso, and test_imputed_lasso.
    - Use LassoRegressor in an iterative fashion to impute missing values in numerical columns.
    - Ensure that the imputation process is consistent and does not use any other imputer.
    - Follow these steps:
        1. Create a subset of the train dataset with only the numerical columns. Call this subset train_num.
        2. Create a subset of the val dataset with only the numerical columns. Call this subset val_num.
        3. Create a subset of the test dataset with only the numerical columns. Call this subset test_num.
        4a. Create a subset of train_num containing the rows with missing values. Call this subset train_num_missing.
        4b. Create a subset of train_num containing the rows without missing values. Call this subset train_num_not_missing.
        5a. Create a subset of val_num containing the rows with missing values. Call this subset val_num_missing.
        5b. Create a subset of val_num containing the rows without missing values. Call this subset val_num_not_missing.
        6a. Create a subset of test_num containing the rows with missing values. Call this subset test_num_missing.
        6b. Create a subset of test_num containing the rows without missing values. Call this subset test_num_not_missing.
        7a. Train a Lasso regression model on the correct subset (I am not telling you which one it is).
        7b. Using a Lasso regression, "predict" the missing values in the subsets that have missing values. Only predict the values in the column with the fewest missing values.
        8. Repeat steps 4-7 until all the missing values are imputed.
        9. Save the results in train_num_imputed_lasso, val_num_imputed_lasso, and test_num_imputed_lasso.
        10. Concatenate the imputed subsets with the subsets that did not contain missing values.
        11. Save the resulting datasets in train_imputed_lasso, val_imputed_lasso, and test_imputed_lasso.
        12. Ensure that the order of the rows in the final datasets matches the order in the original datasets.

    Parameters:
    df_train (pd.DataFrame): The training DataFrame.
    df_val (pd.DataFrame): The validation DataFrame.
    df_test (pd.DataFrame): The test DataFrame.
    numerical_columns (list): A list of column names corresponding to numerical features.

    Returns:
    pd.DataFrame: The training DataFrame with imputed numerical features.
    pd.DataFrame: The validation DataFrame with imputed numerical features.
    pd.DataFrame: The test DataFrame with imputed numerical features.
    """

    #much like the previous function, we need to create subsets:
    #1. Create a subset of the train dataset with only the numerical columns. Call this subset train_num.
    #2. Create a subset of the val dataset with only the numerical columns. Call this subset val_num.
    #3. Create a subset of the test dataset with only the numerical columns. Call this subset test_num.
    
    train_num = df_train[numerical_columns].copy()
    val_num = df_val[numerical_columns].copy()
    test_num = df_test[numerical_columns].copy()
    
    #make sure the dtype is numeric
    for c in numerical_columns:
        train_num[c] = pd.to_numeric(train_num[c], errors="coerce")
        val_num[c] = pd.to_numeric(val_num[c],   errors="coerce")
        test_num[c] = pd.to_numeric(test_num[c],  errors="coerce")
    
    
    #create subsets both containing NaN and not containing NaN:
    #4a. Create a subset of train_num containing the rows with missing
    #values. Call this subset train_num_missing.
    #4b. Create a subset of train_num containing the rows without
    #missing values. Call this subset train_num_not_missing.
    #5a. Create a subset of val_num containing the rows with missing
    #values. Call this subset val_num_missing.
    #5b. Create a subset of val_num containing the rows without
    #missing values. Call this subset val_num_not_missing.
    #6a. Create a subset of test_num containing the rows with
    #missing values. Call this subset test_num_missing.
    #6b. Create a subset of test_num containing the rows without
    #missing values. Call this subset test_num_not_missing.
    
    
    #sort the columns so that they are in line with the instructions
    #in 7b "fewest first" using the same strategy as in the previous task
    missing_counts_train = train_num.isna().sum()
    cols_in_order = sorted(numerical_columns, key=lambda c: (missing_counts_train[c], c))
    
    # it seems like this "one-time" pass does not work
    # we will need to iterate multiple times over this foor loop
    # i will try to create a roof and then loop over the existing loop multiple times
    
    
    
    max_loops = len(numerical_columns) * 8 #just a random number of passes (the roof)
    
    #use this for loop to train a Lasso regression model for each column
    for passes in range(max_loops):
        filled_anything_this_pass = False
        for cols in cols_in_order:
        
            #make use of the inverted bitwise operation "~"
            #https://stackoverflow.com/questions/7278779/bit-wise-operation-unary-invert 
        
            train_num_missing     = train_num[ train_num[cols].isna() ]
            train_num_not_missing = train_num[~train_num[cols].isna() ]

            val_num_missing       = val_num[   val_num[cols].isna() ]
            val_num_not_missing   = val_num[  ~val_num[cols].isna() ]

            test_num_missing      = test_num[  test_num[cols].isna() ]
            test_num_not_missing  = test_num[ ~test_num[cols].isna() ]
    
            features = [] #all correct numeric columns (used for input to the model) (not containing NaN)
            for c in numerical_columns:
                if c != cols: #skip/drop all the columns containing NaN
                    features.append(c)
        
            #X_train contains the columns and data we use to predict (cols)
            X_train = train_num_not_missing[features]
            #Y_train contains the actual target column (cols)
            Y_train = train_num_not_missing[cols]
        
            #making sure that the input rows does not contain missing values:
            #since Lasso cannot handle NaN values
            rows_complete_data = X_train.notna().all(axis=1)
        
            #using the boolean values from the code above to filter away the rows containing missing values
            #loc[rows_complete_data] ensures that only the rows returning True gets added
        
            #X and Y also gets synced with the same rows
            X_train = X_train.loc[rows_complete_data]
            Y_train = Y_train.loc[rows_complete_data]
            
            #choose only the features that are complete (within X_train)
            complete_features = []
            for feature in X_train.columns:
                if X_train[feature].notna().all():
                    complete_features.append(feature)
        
        
            #in the Regression lab, LassoCV was used to pick alpha, we are going to try to do it here:
            # that didn't work, didn't follow through because the LassoCV library wasn't needed according to the skeleton of this file
            
            if (X_train.shape[0] == 0) or (len(complete_features) == 0):
                continue
            
            #add a bias term so the model can always fit an intercept even with few features
            #this allows the model to make predictions even when no useful features are present/available using the average 
            #using this to add a constant column to the matrix later on (only containing values of "1.0")
            X_train["bias"] = 1.0
            complete_features.append("bias")

            lasso = Lasso(alpha=1.0, fit_intercept=True, max_iter=10000)
            lasso.fit(X_train[complete_features], Y_train)
        
            #predict missing for the target column, cols
            #X_fill is used to fill the model with data, aka input
        
            #after testing to evaluate, it seems like we need to make sure that the arrays aren't empty when inputted into the Lasso model
        
            base_feats = []
            
            for f in complete_features:
                if f != "bias":
                    base_feats.append(f)

            X_fill = train_num_missing[base_feats].copy()
            if "bias" not in X_fill.columns:
                X_fill["bias"] = 1.0 #adding the bias to the matrix
            not_empty = X_fill.notna().all(axis=1)
            if not_empty.any(): #checks if not_empty has contains True
                predictions = lasso.predict(X_fill.loc[not_empty, complete_features]) #running the lasso model and getting an estimate of where the missing cols should be
                train_num.loc[X_fill.loc[not_empty].index, cols] = predictions #filling back the predicted values in the main table (train_num)
                #the (hopefully) missing values get replaced with the values in "predicted"
                filled_anything_this_pass = True
            
        
            #repeat for the others
            X_fill = val_num_missing[base_feats].copy()
            if "bias" not in X_fill.columns:
                X_fill["bias"] = 1.0
            not_empty = X_fill.notna().all(axis=1)
            if not_empty.any():
                predictions = lasso.predict(X_fill.loc[not_empty, complete_features]) 
                val_num.loc[X_fill.loc[not_empty].index, cols] = predictions 
                filled_anything_this_pass = True
        
        
            X_fill = test_num_missing[base_feats].copy()
            if "bias" not in X_fill.columns:
                X_fill["bias"] = 1.0
            not_empty = X_fill.notna().all(axis=1)
            if not_empty.any():
                predictions = lasso.predict(X_fill.loc[not_empty, complete_features]) 
                test_num.loc[X_fill.loc[not_empty].index, cols] = predictions 
                filled_anything_this_pass = True
                
        if not filled_anything_this_pass:
            break

    # 9. Save the results in train_num_imputed_lasso, val_num_imputed_lasso, and test_num_imputed_lasso.
    # 10. Concatenate the imputed subsets with the subsets that did not contain missing values.
    # 11. Save the resulting datasets in train_imputed_lasso, val_imputed_lasso, and test_imputed_lasso.
    # 12. Ensure that the order of the rows in the final datasets matches the order in the original datasets.
    
    #final fallback
    #check if there are still any missing values left in any of the datasets
    still_missing = (train_num.isna().any().any() or val_num.isna().any().any() or test_num.isna().any().any())

    if still_missing:
        #go through each numeric column one by one
        for col in numerical_columns:

            # check if this column still has missing values anywhere
            col_missing = (train_num[col].isna().any() or val_num[col].isna().any() or test_num[col].isna().any())

            if col_missing:
                #get all the non-missing values from the train set
                y_obs = train_num[col].dropna()

                #create a simple "bias" feature (a column of ones)
                X_obs = np.ones((len(y_obs), 1))

                #train a Lasso model that basically learns the average
                lasso_model = Lasso(alpha=1.0, fit_intercept=True, max_iter=10000)
                lasso_model.fit(X_obs, y_obs.values)

                #now fill in missing values for this column in all datasets
                for df_num in [train_num, val_num, test_num]:
                    missing_rows = df_num[df_num[col].isna()].index
                    if len(missing_rows) > 0:
                        X_pred = np.ones((len(missing_rows), 1))
                        preds = lasso_model.predict(X_pred)
                        df_num.loc[missing_rows, col] = preds
                        
    #this code above, the fallback, might come back and bite me in the ass in the later steps, which will result in me having to pull an all nighter
    #may the code gods be with me
    

    train_imputed_lasso = train_num.loc[df_train.index]
    val_imputed_lasso   = val_num.loc[df_val.index]
    test_imputed_lasso  = test_num.loc[df_test.index]

    
    return train_imputed_lasso, val_imputed_lasso, test_imputed_lasso
        

def merge_imputed(df_cat: pd.DataFrame, df_num: pd.DataFrame):
    """
    Task: Merge Imputed DataFrames
    -------------------------------
    This function should merge the imputed categorical and numerical DataFrames.
    
    Instructions:
    - Merge the imputed categorical and numerical DataFrames on their indexes.
    - Ensure that the resulting DataFrame contains all columns from both input DataFrames.
    
    Parameters:
    df_cat (pd.DataFrame): The DataFrame with imputed categorical features.
    df_num (pd.DataFrame): The DataFrame with imputed numerical features.

    Returns:
    pd.DataFrame: The merged DataFrame containing both categorical and numerical features.
    """
    
    cat_copy = df_cat.copy()
    num_copy = df_num.copy()

    #https://www.geeksforgeeks.org/python/pandas-concat-function-in-python/ 
    merged = pd.concat([cat_copy, num_copy], axis=1, join="outer", ignore_index=False)

    return merged

# seems like the tests want me to add a couple of arguments to the function in order to pass, so I will try it here
# Task 5: Classification Using a Single Split
def train_and_evaluate_single_split(X_train: pd.DataFrame, X_val: pd.DataFrame, y_train: pd.Series, y_val: pd.Series, cat_cols, num_cols, model, hp):
    """
    Task: Classification Using a Single Split
    ------------------------------------------
    This function should train a classification pipeline on the training set and evaluate it on the validation set, using the provided parameters.

    Instructions:
    - Create a classification pipeline. It should include:
        - A OneHotEncoder for categorical features (handle_unknown='ignore').
        - A StandardScaler for numerical features.
        - The provided classification model.
    - Use ColumnTransformer to apply the appropriate transformations to categorical and numerical features.
    - Set the model parameters using the provided parameters dictionary.
    - Train the model using the training data (X_train, y_train).
    - Evaluate the model on the validation data (X_val, y_val) using F1 score.
    - Return the evaluation results (F1 score) for the given parameters combination.
    
    Parameters:
    X_train (pd.DataFrame): The training feature set.
    X_val (pd.DataFrame): The validation feature set.
    y_train (pd.Series): The training labels.
    y_val (pd.Series): The validation labels.
    model: The classification model to train.
    hp (dict): A dictionary of hyperparameters to set for the model.

    Returns:
    dict: A dictionary containing two keys: 'params' (training parameters) and 'F1 scores' (F1 score). Each key should have the correct value.
    """
    
    
    #get the categorical columns and the numerical columns:
    #categorical_columns = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    #numerical_columns = X_train.select_dtypes(include=["number"]).columns.tolist() #if this raises errors, try include=[np.number]
    
    """ This above is not neede anymore due to the new arguments being passed in"""

    #use the column transformer to preprocess columns, with refrence to the classification_lab.
    #- Create a classification pipeline. It should include:
    #- A OneHotEncoder for categorical features (handle_unknown='ignore').
    #- A StandardScaler for numerical features.
    #- The provided classification model.
    #- Use ColumnTransformer to apply the appropriate transformations to categorical and numerical features.
    #https://www.geeksforgeeks.org/machine-learning/using-columntransformer-in-scikit-learn-for-data-preprocessing/
        
    #OneHotEncoder -> converts each categorical column into 0/1 indicator columns, one for each category
    #StandardScaler scales each numerical column by its standard deviation so each has unit variance.
    #remider = "drop" throws columns not listed in any transformer.
    #sparse_threshold=0.3: unsure if we need this, but this controls wether the returned output is a matrix (sparse) or converted to a np arrray.
    preprocess = ColumnTransformer(transformers=[("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols), ("numerical", StandardScaler(with_mean=False), num_cols)], remainder="drop", sparse_threshold=0.3)
    
    #to prevent a type error, use the unpacking operator "**" when using model.set_params(hp)
    #https://stackoverflow.com/questions/50950690/python-unpacking-operator
    
    model.set_params(**hp)
    
    #build the pipeline, preprocessing + model
    pipeline = Pipeline([("preprocessor", preprocess), ("classifier", model)])
    
    #fit the pipeline on the training data
    pipeline.fit(X_train, y_train)
    
    #- Train the model using the training data (X_train, y_train).
    #- Evaluate the model on the validation data (X_val, y_val) using F1 score.
    
    #https://www.geeksforgeeks.org/machine-learning/f1-score-in-machine-learning/
    
    #predict and compute on validation set
    y_prediction = pipeline.predict(X_val)
    
    score = f1_score(y_val, y_prediction, average="binary")
    
    return {'params': hp,'F1 scores': score}

#seems like the same arguments has to be passed in here as well
# Task 6: Classification Using Cross-Validation
def train_and_evaluate_cross_validation(X: pd.DataFrame, y: pd.DataFrame, cat_cols, num_cols, model, hp, cv: int):
    """
    Task: Classification Using Cross-Validation
    --------------------------------------------
    This function should train and evaluate a classification model using cross-validation.
    
    Instructions:
    - Use cross-validation to train and evaluate the model, with shuffle set to True and using the specified number of folds (cv).
    - For each fold, create a classification pipeline similar to the one in Task 5.
    - Evaluate the model on each fold using F1 score.
    - Return the average F1 score across all folds for each parameter combination.
    - Ensure that the cross-validation process is reproducible (use random_state = 8).
    
    Parameters:
    X (pd.DataFrame): The feature set.
    y (pd.Series): The labels.
    model: The classification model to train.
    hp (dict): A dictionary of hyperparameters to set for the model.
    cv (int): The number of cross-validation folds.

    Returns:
    dict: A dictionary containing two keys: 'params' (training parameters) and 'Average F1 scores' (F1 score). Each key should have the correct value.
    """
    #repeat the steps completed in task 5:
    
    preprocess = ColumnTransformer(transformers=[("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols), ("numerical", StandardScaler(with_mean=False), num_cols)], remainder="drop", sparse_threshold=0.3)
    
    model.set_params(**hp)
    
    pipeline = Pipeline([("preprocessor", preprocess), ("classifier", model)])
    
    #https://www.geeksforgeeks.org/machine-learning/stratified-k-fold-cross-validation/
    
    #the StratifiedKFold splits and preserves the distribution (ratio of each label) in every fold, balancing imbalanced datasets
    #use the split count passed in as a argument and the random state specified in the instructions:
    
    stratified_kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=8)
    
    #since we need to compute the average of all the f1 scores
    #we need to gather the f1 scores in some sort of data structure
    #we will try a list.
    
    f1_score_list = []
    
    #specify the type of data as in the previous task, binary. (maybe not needed??)
    #we may need to turn the data in the matrix (dataframe) into 
    #a 1D list or array, if the tests raise errors, we will try this.
    
    #training and validation for each fold (thanks geeksforgeeks lol)
    
    #for train_index, test_index in skf.split(x, y):
    #   x_train_fold, x_test_fold = x_scaled[train_index], x_scaled [test_index]
    #   y_train_fold, y_test_fold = y[train_index], y[test_index]
    #   lr.fit(x_train_fold, y_train_fold)
    #   lst_accu_stratified.append(lr.score(x_test_fold, y_test_fold))
    
    #use iloc to acces more than one row
    #https://www.w3schools.com/python/pandas/ref_df_iloc.asp
    
    #StratifiedKFold is not a function but an object
    #previous code: for train, validation in stratified_kf(X, y)
    
    #from geeksforgeeks:
    #for train_index, test_index in skf.split(x, y):
	#   x_train_fold, x_test_fold = x_scaled[train_index], x_scaled[test_index]
	#   y_train_fold, y_test_fold = y[train_index], y[test_index]
	#   lr.fit(x_train_fold, y_train_fold)
	#   lst_accu_stratified.append(lr.score(x_test_fold, y_test_fold))
 
    #we might need to split the StratifiedKFold
    
    #now that i think about it i had the split in the comments a few tries back..
    #bruh moment
    
    for train, validation in stratified_kf.split(X, y):
        X_train, X_val = X.iloc[train], X.iloc[validation]
        y_train, y_val = y[train], y[validation]

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)

        score = f1_score(y_val, y_pred, average="binary")
        f1_score_list.append(score)
    
    #- Return the average F1 score across all folds for each parameter combination.
    average_f1_score = np.mean(f1_score_list)
    
    return {'params': hp, 'Average F1 scores': average_f1_score}






