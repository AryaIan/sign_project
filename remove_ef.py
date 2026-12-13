import csv, shutil
shutil.copy("data_isl.csv", "data_isl_backup.csv")
with open("data_isl_backup.csv") as f:
    rows = [r for r in csv.reader(f) if r and r[0] not in ("E", "F")]
with open("data_isl.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("Kept", len(rows), "rows")