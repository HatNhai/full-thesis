from pathlib import Path
import pandas as pd

# Lấy đúng thư mục chứa file nhap.py
BASE_DIR = Path(__file__).resolve().parent

# Đi lên 1 cấp -> FullThesis1
ROOT_DIR = BASE_DIR.parent

# Trỏ đúng file
file_path = ROOT_DIR / '01_dataset' / 'filtered_images_index.csv'

print("PATH:", file_path)
print("EXISTS:", file_path.exists())

df = pd.read_csv(file_path)

print(df.head())