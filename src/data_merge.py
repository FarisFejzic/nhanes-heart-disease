import pandas as pd
import os

def merge_nhanes_data(raw_data_dir, output_file_path):
    
    xpt_files = [f for f in os.listdir(raw_data_dir) if f.endswith('.xpt')]
    
    if not xpt_files:
        print(f"Error: No .xpt files found in {raw_data_dir}")
        return
        
    if not any('MCQ' in f for f in xpt_files):
        print("\n[WARNING] P_MCQ.xpt not found! Your target variables will be missing!\n")
    
    first_file = os.path.join(raw_data_dir, xpt_files[0])
    master_df = pd.read_sas(first_file, format='xport')
    print(f"Loaded base file: {xpt_files[0]} ({len(master_df)} rows)")
    
    for file in xpt_files[1:]:
        file_path = os.path.join(raw_data_dir, file)
        try:
            temp_df = pd.read_sas(file_path, format='xport')
            
            master_df = pd.merge(master_df, temp_df, on='SEQN', how='outer')
        except Exception as e:
            print(f"Failed to merge {file}: {e}")
            
    target_cols = [col for col in master_df.columns if col.startswith('MCQ160')]
     
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    master_df.to_csv(output_file_path, index=False)

    print("Merge Complete!")
    print(f"Target columns found: {target_cols}")
    print(f"Master dataset saved to: {output_file_path}")
    print(f"Final shape: {master_df.shape[0]} rows × {master_df.shape[1]} columns")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    RAW_DIR = os.path.join(script_dir, '../data/raw/')
    OUTPUT_FILE = os.path.join(script_dir, '../data/interim/raw_master_dataset.csv')
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    merge_nhanes_data(RAW_DIR, OUTPUT_FILE)