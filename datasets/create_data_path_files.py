from pathlib import Path
from sklearn.model_selection import train_test_split
import json

# can be both dir or previously generated json file
sources = [
   "/home/cerdur/unibrain/datasets/bratsmets_paths_train.json",
   "/home/cerdur/unibrain/datasets/glioma_paths_train.json"
]
train_split = 1.0

target_filename = "brats_paths_train.json"


if __name__ == '__main__':
    target_dir = "./"
    target_dir = Path(target_dir).expanduser().resolve()

    patients = []
    for src in sources:
        src = Path(src)
        if src.is_file():
            patients.extend(json.load(open(src,"r")))
        elif src.is_dir():
            patients.extend([str(p) for p in src.glob("*/*") if p.is_dir()])

    if train_split < 1.0:
        patients_train, patients_val = train_test_split(patients, train_size=train_split, random_state=42)
        train_filename = target_filename.replace(".json", "_train.json")
        val_filename = target_filename.replace(".json", "_val.json")

        json.dump(patients_train, open(target_dir / target_filename,"w"))
        json.dump(patients_val, open(target_dir / val_filename,"w"))
    else:
        json.dump(patients, open(target_dir / target_filename,"w"))