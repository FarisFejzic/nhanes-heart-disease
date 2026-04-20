import pandas as pd
import numpy as np
import os
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import warnings

warnings.filterwarnings("ignore")

def apply_rounding_rules(df, dataset_type="base"):
    base_integers = [
        'High_Chol_Hist', 'High_BP_Hist', 'Has_Diabetes', 'Is_Prediabetic', 
        'Takes_Insulin', 'Takes_Diabetic_Pills', 'Smoked_100_Cigs', 
        'Current_Smoker', 'Cigs_Per_Day', 'Years_Smoked', 'Years_with_Diabetes'
    ]
    
    for col in base_integers:
        if col in df.columns:
            df[col] = df[col].round().clip(lower=0) 
            
    if dataset_type == "full":
        full_integers = ['Depression_Score', 'Depression_Impact']
        for col in full_integers:
            if col in df.columns:
                df[col] = df[col].round().clip(lower=0)
                
    binary_cols = [
        'High_Chol_Hist', 'High_BP_Hist', 'Has_Diabetes', 'Is_Prediabetic', 
        'Takes_Insulin', 'Takes_Diabetic_Pills', 'Smoked_100_Cigs', 'Current_Smoker'
    ]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].clip(upper=1)
            
    return df

def run_imputation():
    print("Initializing Iterative Imputer (MICE)...")
    
    imputer = IterativeImputer(max_iter=10, random_state=42)
    
    # 1. IMPUTE THE BASE DATASET

    print("\nLoading Base Dataset...")
    df_base = pd.read_csv('../data/processed/base_dataset2.csv')
    
    print(f"Imputing Base Dataset ({df_base.isna().sum().sum()} missing values)...")
    base_cols = df_base.columns
    base_imputed_array = imputer.fit_transform(df_base)

    df_base_imputed = pd.DataFrame(base_imputed_array, columns=base_cols)
    df_base_imputed = apply_rounding_rules(df_base_imputed, dataset_type="base")
    

    # 2. IMPUTE THE FULL DATASET

    print("\nLoading Full Dataset...")
    df_full = pd.read_csv('../data/processed/full_dataset2.csv')
    
    print(f"Imputing Full Dataset ({df_full.isna().sum().sum()} missing values)...")
    full_cols = df_full.columns
    
    full_imputed_array = imputer.fit_transform(df_full)
    
    df_full_imputed = pd.DataFrame(full_imputed_array, columns=full_cols)
    df_full_imputed = apply_rounding_rules(df_full_imputed, dataset_type="full")

    # 3. EXPORT FINAL DATASETS

    print("\nSaving final imputed datasets...")
    out_base = '../data/processed/base_dataset_imputed.csv'
    out_full = '../data/processed/full_dataset_imputed.csv'
    
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    df_base_imputed.to_csv(out_base, index=False)
    df_full_imputed.to_csv(out_full, index=False)
    
    print(f"Base Imputed shape: {df_base_imputed.shape[0]} rows | Remaining Missing: {df_base_imputed.isna().sum().sum()}")
    print(f"Full Imputed shape: {df_full_imputed.shape[0]} rows | Remaining Missing: {df_full_imputed.isna().sum().sum()}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    run_imputation()