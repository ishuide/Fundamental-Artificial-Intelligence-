import pandas as pd

drop_cols = [
    "mfg_month", "cylinders", "guarantee_period", "radio", 
    "radio_cassette", "sport_model", "backseat_divider", "metallic_rim"
]

def load_and_clean(csv_path):
    df=pd.read_csv(csv_path) # reads the csv path
    print(f"Initial shape: {df.shape}")
    
    df.drop(columns=drop_cols,inplace=True,errors='ignore')# drop the mentioned columns
    #if any duplicates rows are found, only one original row is kept, if any cols are not found, error not raised
    
    bool_cols = [
    'met_color', 'automatic', 'mfr_guarantee', 'bovag_guarantee',
    'abs', 'airbag_1', 'airbag_2', 'airco', 'automatic_airco',
    'boardcomputer', 'cd_player', 'central_lock', 'powered_windows',
    'power_steering', 'mistlamps', 'parking_assistant', 'tow_bar'
]
    for col in bool_cols:
        df[col]=df[col].fillna(0).astype(int)
        #in the cols, fill missing values as 0 and values as integer
        
        num_cols=df.select_dtypes(include='number').columns
        df[num_cols]=df[num_cols].fillna(df[num_cols].median())
        
        