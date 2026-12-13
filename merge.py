import csv

KEEP = {"A", "C", "D", "G", "L", "V", "W","Z"}   # only letters you've verified

with open("data_merged.csv", "w", newline="") as out:
    writer = csv.writer(out)
    for path in ["data_isl.csv", "data_kaggle.csv"]:
        with open(path) as f:
            for row in csv.reader(f):
                if not row:
                    continue
                # keep all of your own rows, but only verified Kaggle letters
                if path == "data_isl.csv" or row[0] in KEEP:
                    writer.writerow(row)
print("done")