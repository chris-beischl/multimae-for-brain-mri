from pathlib import Path
from sklearn.model_selection import train_test_split
import json

# can be both dir or previously generated json file
sources = [
    "/vol/aimspace/projects/bratsmets/Validation",
    "/u/home/erdur/aimspace-data/AURORA/Test_Set",
    "/vol/aimspace/datasets/glioma/glioma_public/tcga",
    "/vol/aimspace/datasets/glioma/glioma_public/tum_glioma",
    "/vol/aimspace/datasets/glioma/glioma_public/rembrandt"
    # "/vol/aimspace/datasets/glioma/glioma_public/ucsf_glioma",
    # "/u/home/erdur/aimspace-data/AURORA/Training_Set",

#    "/vol/aimspace/datasets/glioma/glioma_public/brats_2021_train",
#    "/vol/aimspace/datasets/glioma/glioma_public/brats_2021_valid",
#    "/vol/aimspace/datasets/glioma/glioma_public/erasmus",
#    "/vol/aimspace/datasets/glioma/glioma_public/lumiere",
#    "/vol/aimspace/datasets/glioma/glioma_public/upenn_gbm",
#    "/vol/aimspace/projects/bratsmets/Training_new",
    
]
train_split = 1.0

target_filename = "paths_all_test.json"


if __name__ == '__main__':
    target_dir = "./"
    target_dir = Path(target_dir).expanduser().resolve()

    patients = []
    for src in sources:
        print("Processing source: ", src)
        src = Path(src)
        if src.is_file():
            files = json.load(open(src,"r"))
            print("Found ", len(files), " patients")
            patients.extend(files)
        elif src.is_dir():
            files = [str(p) for p in src.glob("*/*") if p.is_dir()]
            print("Found ", len(files), " patients")
            patients.extend(files)

    print("Total patients: ", len(patients))

    if train_split < 1.0:
        patients_train, patients_val = train_test_split(patients, train_size=train_split, random_state=42)
        train_filename = target_filename.replace(".json", "_train.json")
        val_filename = target_filename.replace(".json", "_val.json")

        json.dump(patients_train, open(target_dir / target_filename,"w"))
        json.dump(patients_val, open(target_dir / val_filename,"w"))
    else:
        json.dump(patients, open(target_dir / target_filename,"w"))