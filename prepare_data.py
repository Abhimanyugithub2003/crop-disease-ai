"""Split a PlantVillage folder (one subfolder per class) into train/val/test.
usage: python prepare_data.py dataset/raw dataset/processed --crops Tomato Potato Pepper"""
import argparse, random, shutil, pathlib
a = argparse.ArgumentParser(); a.add_argument("src"); a.add_argument("dst"); a.add_argument("--crops", nargs="*", default=["Tomato", "Potato", "Pepper"]); a = a.parse_args()
random.seed(0)
for cls in sorted(pathlib.Path(a.src).iterdir()):
    if not cls.is_dir() or not any(cls.name.startswith(c) for c in a.crops): continue
    fs = sorted(cls.glob("*.*")); random.shuffle(fs); n = len(fs)
    for split, part in (("train", fs[:int(.7*n)]), ("val", fs[int(.7*n):int(.85*n)]), ("test", fs[int(.85*n):])):
        out = pathlib.Path(a.dst, split, cls.name); out.mkdir(parents=True, exist_ok=True)
        for f in part: shutil.copy(f, out / f.name)
    print(cls.name, n)
