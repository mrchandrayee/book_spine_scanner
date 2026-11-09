import csv
import hashlib
from pathlib import Path

class BookCatalog:
    def __init__(self, output_dir):
        self.root=Path(output_dir)
        self.crop_dir=self.root/"crops"
        self.crop_dir.mkdir(parents=True,exist_ok=True)
        self.entries=[]
        self.seen=set()

    @staticmethod
    def key(text):
        return " ".join(text.lower().split())

    def add(self, text, crop_path=None):
        text=" ".join(text.split()).strip()
        if len(text)<3:
            return False
        key=self.key(text)
        if key in self.seen:
            return False
        self.seen.add(key)
        self.entries.append({"index":len(self.entries)+1,"text":text,"crop":str(crop_path or "")})
        return True

    def save_csv(self):
        path=self.root/"books.csv"
        with path.open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=["index","text","crop"])
            writer.writeheader()
            writer.writerows(self.entries)
        return path
