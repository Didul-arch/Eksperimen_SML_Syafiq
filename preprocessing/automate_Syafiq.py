import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

def load_data(filepath):
    """Memuat data dari file CSV."""
    print("Loading data...")
    return pd.read_csv(filepath)

def handle_missing_values(df):
    """Menangani missing values."""
    print("Handling missing values...")
    # Isi umur dengan median
    df['Age'].fillna(df['Age'].median(), inplace=True)
    # Isi Embarked dengan modus
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    # Drop kolom Cabin karena terlalu banyak missing value
    df.drop(columns=['Cabin'], inplace=True)
    # Drop missing values pada Fare jika ada
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    return df

def feature_engineering(df):
    """Ekstraksi dan transformasi fitur."""
    print("Feature engineering...")
    # Drop kolom yang tidak relevan
    cols_to_drop = ['PassengerId', 'Name', 'Ticket']
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    
    # Encoding categorical variables
    le = LabelEncoder()
    df['Sex'] = le.fit_transform(df['Sex'])
    df['Embarked'] = le.fit_transform(df['Embarked'].astype(str))
    
    return df

def run_preprocessing(input_path, output_path):
    """Fungsi utama untuk menjalankan pipeline preprocessing."""
    # Pastikan output directory ada
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df = load_data(input_path)
    df = handle_missing_values(df)
    df = feature_engineering(df)
    
    # Save the processed data
    print(f"Saving preprocessed data to {output_path}")
    df.to_csv(output_path, index=False)
    print("Preprocessing selesai!")
    return df

if __name__ == "__main__":
    # Menjalankan fungsi dengan path relatif terhadap direktori project
    input_file = os.path.join("..", "titanic_raw", "titanic.csv")
    output_file = os.path.join("..", "titanic_preprocessing", "titanic_preprocessing.csv")
    
    # Jika dijalankan dari luar direktori preprocessing, atur path
    if not os.path.exists(input_file):
        input_file = os.path.join("SMSML_Syafiq", "Eksperimen_SML_Syafiq", "titanic_raw", "titanic.csv")
        output_file = os.path.join("SMSML_Syafiq", "Eksperimen_SML_Syafiq", "titanic_preprocessing", "titanic_preprocessing.csv")
        
    run_preprocessing(input_file, output_file)
