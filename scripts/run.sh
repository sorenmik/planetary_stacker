#!/usr/bin/env bash
# Start the program from its source code: scripts/run.sh
exec bash "$(dirname "$0")/py.sh" -m planetary_stacker "$@"
