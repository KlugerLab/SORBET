"""Cell coordinates of the IMC NSCLC cohort: {roi id: {cell id: (x, y) centroid}}, pickled to --output_file (default
data/IMC/cell_locations.p). Read by the fit (--locations: partitions, --graph edges) and the
spatial plots. Input: the ROI CSVs of the IMC graphs (DCB/, NDB/; centroid columns 44 / 45).

Usage: python3 scripts/0_preprocess_imc_locations.py [--processed_data_dir data/IMC/raw_data/] [--output_file data/IMC/cell_locations.p]
"""
import os
import csv, pickle

CENTROID_COLUMNS = (44, 45) # as for the graphs

def load_c1_locations(fpath: str) -> dict:
    """cell id -> (x, y) centroid of one ROI CSV
    """
    cell_locations = dict()
    with open(fpath, 'r') as ifile:
        reader = csv.reader(ifile, delimiter=',')
        next(reader)
        for row in reader:
            cell_locations[int(row[1])] = (float(row[CENTROID_COLUMNS[0]]), float(row[CENTROID_COLUMNS[1]]))
    return cell_locations

def main(opts):
    """Collects and writes the locations of every ROI in DCB/ and NDB/
    """
    cell_locations = dict()
    for subdir in ("DCB", "NDB"):
        dirpath = os.path.join(opts.processed_data_dir, subdir)
        for ifile in sorted(f for f in os.listdir(dirpath) if f.lower().endswith('.csv')): # the ROI cell tables only
            roi = os.path.splitext(ifile)[0]
            assert roi not in cell_locations, f'{roi}: in both DCB/ and NDB/'
            cell_locations[roi] = load_c1_locations(os.path.join(dirpath, ifile))
    with open(opts.output_file, 'wb+') as ofile:
        pickle.dump(cell_locations, ofile)
    print(f'{len(cell_locations)} ROIs -> {opts.output_file}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed_data_dir", default="data/IMC/raw_data/")
    parser.add_argument("--output_file", default="data/IMC/cell_locations.p")
    main(parser.parse_args())
