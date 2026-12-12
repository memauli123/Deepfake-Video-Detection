# Configuration

config.json is a legacy/general-purpose project configuration example. The current train_spatial.py and train_fusion.py scripts define active defaults through command-line arguments and do not load this file. For a reproducible run, preserve the exact command, seed, manifest/crop-index identity, checkpoint, and output metrics together.

Keep local dataset paths, secrets, and machine-specific paths out of tracked configuration. Use ignored .env files or command-line arguments for local paths.
