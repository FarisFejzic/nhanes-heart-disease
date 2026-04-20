import pandas as pd
import numpy as np
import os

def preprocess_data(input_path, output_base_path, output_full_path):
    df = pd.read_csv(input_path)
    
    # 1. THE TARGET VARIABLE (Heart Disease)

    print("Engineering Target Variable...")
    target_cols = ['MCQ160B', 'MCQ160C', 'MCQ160D', 'MCQ160E']
    df[target_cols] = df[target_cols].replace({7: np.nan, 9: np.nan})
    for col in target_cols:
        df[col] = df[col].replace({1: 1.0, 2: 0.0})
    df['Heart_Disease'] = df[target_cols].max(axis=1)
    df = df.dropna(subset=['Heart_Disease'])

    
    # 2. DEMOGRAPHICS
    
    print("Engineering Demographics...")
    df['Is_Male'] = df['RIAGENDR'].replace({1: 1.0, 2: 0.0})
    df['Born_in_US'] = df['DMDBORN4'].replace({1: 1.0, 2: 0.0, 77: np.nan, 99: np.nan})
    df['Race_Grouped'] = df['RIDRETH3'].replace({2: 1})
    df['Is_Hispanic'] = (df['Race_Grouped'] == 1).astype(float)
    df['Is_White'] = (df['Race_Grouped'] == 3).astype(float)
    df['Is_Black'] = (df['Race_Grouped'] == 4).astype(float)
    df['Is_Asian'] = (df['Race_Grouped'] == 6).astype(float)

    
    # 3. BLOOD PRESSURE (Exams)
 
    print("Engineering Blood Pressure Exams...")
    df['Mean_Systolic'] = df[['BPXOSY1', 'BPXOSY2', 'BPXOSY3']].mean(axis=1)
    df['Mean_Diastolic'] = df[['BPXODI1', 'BPXODI2', 'BPXODI3']].mean(axis=1)
    df['Mean_Pulse'] = df[['BPXOPLS1', 'BPXOPLS2', 'BPXOPLS3']].mean(axis=1)

    
    # 4. MEDICAL HISTORY (Questionnaires)
    
    print("Engineering Medical History & Diabetes...")
    df['High_BP_Hist'] = df['BPQ020'].replace({1: 1.0, 2: 0.0, 7: np.nan, 9: np.nan})
    df['High_Chol_Hist'] = df['BPQ080'].replace({1: 1.0, 2: 0.0, 7: np.nan, 9: np.nan})
    
    df['DIQ010'] = df['DIQ010'].replace({7: np.nan, 9: np.nan})
    df['Has_Diabetes'] = df['DIQ010'].apply(lambda x: 1.0 if x == 1.0 else 0.0)
    df['Is_Prediabetic'] = df['DIQ010'].apply(lambda x: 1.0 if x == 3.0 else 0.0)
    
    df['Years_with_Diabetes'] = np.where(
        df['Has_Diabetes'] == 1.0, 
        df['RIDAGEYR'] - df['DID040'].replace({999: np.nan}), 
        0.0
    )
    df['Years_with_Diabetes'] = df['Years_with_Diabetes'].clip(lower=0)
    
    df['Takes_Insulin'] = df['DIQ050'].replace({1: 1.0, 2: 0.0, 7: np.nan, 9: np.nan}).fillna(0.0)
    df['Takes_Diabetic_Pills'] = df['DIQ070'].replace({1: 1.0, 2: 0.0, 7: np.nan, 9: np.nan}).fillna(0.0)

    
    # 5. SMOKING (Status & Duration)
   
    print("Engineering Smoking Features...")
    df['Smoked_100_Cigs'] = df['SMQ020'].replace({1: 1.0, 2: 0.0, 7: np.nan, 9: np.nan})
    df['Current_Smoker'] = df['SMQ040'].replace({1: 1.0, 2: 1.0, 3: 0.0, 7: np.nan, 9: np.nan})
    df.loc[df['Smoked_100_Cigs'] == 0.0, 'Current_Smoker'] = 0.0
    
    df['Cigs_Per_Day'] = df['SMD650'].replace({777: np.nan, 999: np.nan})
    df.loc[df['Current_Smoker'] == 0.0, 'Cigs_Per_Day'] = 0.0
    
    df['Years_Smoked'] = 0.0
    df['Age_Started_Smoking'] = df['SMD030'].replace({777: np.nan, 999: np.nan})
    
    df['SMQ050Q'] = df['SMQ050Q'].replace({66666: 50.0, 77777: np.nan, 99999: np.nan})
    df['Years_Since_Quit'] = 0.0
    df.loc[df['SMQ050U'] == 4, 'Years_Since_Quit'] = df['SMQ050Q'] 
    df.loc[df['SMQ050U'] == 3, 'Years_Since_Quit'] = df['SMQ050Q'] / 12.0 
    df.loc[df['SMQ050U'] == 2, 'Years_Since_Quit'] = df['SMQ050Q'] / 52.0 
    df.loc[df['SMQ050U'] == 1, 'Years_Since_Quit'] = df['SMQ050Q'] / 365.0 
    
    df.loc[df['Current_Smoker'] == 1.0, 'Years_Smoked'] = df['RIDAGEYR'] - df['Age_Started_Smoking']
    df.loc[(df['Smoked_100_Cigs'] == 1.0) & (df['Current_Smoker'] == 0.0), 'Years_Smoked'] = df['RIDAGEYR'] - df['Age_Started_Smoking'] - df['Years_Since_Quit']
    df['Years_Smoked'] = df['Years_Smoked'].clip(lower=0)

    
    # 6. PSYCHOBEHAVIORAL FEATURES
   
    print("Engineering Psychobehavioral Features...")
    df['Average_Sleep'] = ((df['SLD012'] * 5) + (df['SLD013'] * 2)) / 7.0
    df['Sleep_Jetlag'] = df['SLD013'] - df['SLD012']
    
    phq_cols = ['DPQ010', 'DPQ020', 'DPQ030', 'DPQ040', 'DPQ050', 'DPQ060', 'DPQ070', 'DPQ080', 'DPQ090']
    df[phq_cols] = df[phq_cols].replace({7: np.nan, 9: np.nan})
    df['Depression_Score'] = df[phq_cols].sum(axis=1, min_count=1)
    df['Depression_Impact'] = df['DPQ100'].replace({7: np.nan, 9: np.nan})
    
    df['Sedentary_Minutes'] = df['PAD680'].replace({7777: np.nan, 9999: np.nan})
    
    days_cols = ['PAQ610', 'PAQ625', 'PAQ640', 'PAQ655', 'PAQ670']
    mins_cols = ['PAD615', 'PAD630', 'PAD645', 'PAD660', 'PAD675']
    for col in days_cols + mins_cols:
        df[col] = df[col].replace({77: np.nan, 99: np.nan, 7777: np.nan, 9999: np.nan}).fillna(0)
        
    df['Total_MET_Score'] = (
        (df['PAQ610'] * df['PAD615'] * 8.0) +
        (df['PAQ625'] * df['PAD630'] * 4.0) +
        (df['PAQ640'] * df['PAD645'] * 4.0) +
        (df['PAQ655'] * df['PAD660'] * 8.0) +
        (df['PAQ670'] * df['PAD675'] * 4.0)
    )

    
    # 7. STRUCTURAL MISSING DATA FIXES
    
    print("Applying structural missing data fixes...")
    
    # A. Fix floating point computational zeros
    df['Depression_Score'] = df['Depression_Score'].apply(lambda x: 0.0 if pd.notna(x) and x < 1e-10 else x)
    df['Depression_Impact'] = df['Depression_Impact'].apply(lambda x: 0.0 if pd.notna(x) and x < 1e-10 else x)
    
    # B. Fix PHQ-9 Skip Pattern (If Score is 0, Impact is 0)
    df.loc[df['Depression_Score'] == 0.0, 'Depression_Impact'] = 0.0

    
    # 8. FINAL OUTLIER CLEANING & WINSORIZATION
    
    # A. Fix the floating point "ghost zero" in Sedentary Minutes
    df['Sedentary_Minutes'] = df['Sedentary_Minutes'].apply(lambda x: 0.0 if pd.notna(x) and x < 1e-10 else x)
    
    # B. Winsorize extreme labs, the extreme smoker, AND the MET score (99th Percentile)
    skewed_columns = ['URDACT', 'LBXCOT', 'LBXHSCRP', 'Cigs_Per_Day', 'Total_MET_Score']
    
    for col in skewed_columns:
        cutoff_99 = df[col].quantile(0.99)
        df[col] = df[col].clip(upper=cutoff_99)
        

    # 9. DROPING INCOMPLETE HEALTHY PATIENTS
  
    # Define Base Features (Scenario 1)
    base_columns = [
        'SEQN', 'Heart_Disease',
        'RIDAGEYR', 'Is_Male', 'Is_Hispanic', 'Is_White', 'Is_Black', 'Is_Asian', 'Born_in_US',
        'BMXBMI', 'BMXWAIST',
        'Mean_Systolic', 'Mean_Diastolic', 'Mean_Pulse',
        'LBDHDD', 'LBXTC', 'LBXGH', 'URDACT', 'LBXHSCRP', 'LBXCOT',
        'High_BP_Hist', 'High_Chol_Hist', 'Has_Diabetes', 'Is_Prediabetic', 
        'Years_with_Diabetes', 'Takes_Insulin', 'Takes_Diabetic_Pills',
        'Smoked_100_Cigs', 'Current_Smoker', 'Cigs_Per_Day', 'Years_Smoked'
    ]
    
    # Define Psychobehavioral Features
    psycho_columns = [
        'Average_Sleep', 'Sleep_Jetlag', 
        'Depression_Score', 'Depression_Impact', 
        'Sedentary_Minutes', 'Total_MET_Score'
    ]
    
    all_export_cols = list(set(base_columns + psycho_columns))
    
    initial_healthy_count = (df['Heart_Disease'] == 0.0).sum()
    is_healthy = df['Heart_Disease'] == 0.0
    has_missing = df[all_export_cols].isna().any(axis=1)
    
    df = df[~(is_healthy & has_missing)]
    
    final_healthy_count = (df['Heart_Disease'] == 0.0).sum()
    dropped_count = initial_healthy_count - final_healthy_count
    print(f"--> Dropped {dropped_count} healthy patients due to missing data.")
    print(f"--> Remaining dataset: {df.shape[0]} total patients.")

    
    # 10. EXPORTING SEPARATE DATASETS
    
    
    
    df_base = df[base_columns]
    df_full = df[base_columns + psycho_columns] 
    
    os.makedirs(os.path.dirname(output_base_path), exist_ok=True)
    df_base.to_csv(output_base_path, index=False)
    
    os.makedirs(os.path.dirname(output_full_path), exist_ok=True)
    df_full.to_csv(output_full_path, index=False)
    
    print("Preprocessing Complete!")
    print(f"Base Dataset shape: {df_base.shape[0]} patients x {df_base.shape[1]} features")
    print(f"Full Dataset shape: {df_full.shape[0]} patients x {df_full.shape[1]} features")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    INPUT_FILE = os.path.join(script_dir, '../data/interim/raw_master_dataset.csv')
    OUTPUT_BASE = os.path.join(script_dir, '../data/processed/base_dataset2.csv')
    OUTPUT_FULL = os.path.join(script_dir, '../data/processed/full_dataset2.csv')
    
    preprocess_data(INPUT_FILE, OUTPUT_BASE, OUTPUT_FULL)