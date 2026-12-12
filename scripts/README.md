# Scripts

These command-line utilities are kept outside the importable Python package:

- build_manifest.py: read the FF++ metadata ZIP and create a source-grouped full manifest. Example: python scripts/build_manifest.py PATH_TO_METADATA_ZIP --output data/processed/ff_c23_manifest.csv
- create_pilot_manifest.py: create and validate a pilot manifest from a full manifest. Run python scripts/create_pilot_manifest.py --help for the supported arguments.
- package_csvs.py: package the named metadata CSVs without video files. Example: python scripts/package_csvs.py PATH_TO_DATASET_FOLDER

Generated manifests and archives should be stored outside Git or in ignored data/ paths. The video and crop dataset is never committed.
