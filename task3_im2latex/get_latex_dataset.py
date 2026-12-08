from datasets import load_dataset
from data import LOCAL_DATA

ds = load_dataset("yuntian-deng/im2latex-100k")
print("Splits:", ds.keys())
ds.save_to_disk(str(LOCAL_DATA))
print("Dataset loaded successfully!")
