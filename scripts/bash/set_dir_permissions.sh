#!/bin/bash

# Usage: ./set_permissions.sh <DIR_PATH> <READ_ONLY>
# <DIR_PATH>: Target directory path for setting permissions.
# <READ_ONLY>: Set to "true" for read-only permissions (555 for directories, 444 for files),
#              or "false" for read-write permissions (2775 for directories, 664 for files).

DIR_PATH=$1
READ_ONLY=$2
# DIR_PATH="/proj/sml_waldorf/projects/mechanistic_topic_models/"

echo "Setting permissions for $DIR_PATH"

if [[ "$2" == "true" ]]; then
    echo "Setting read-only permissions"
    find $DIR_PATH -type d -exec chmod 555 {} +
    find $DIR_PATH -type f -exec chmod 444 {} +
else
    echo "Setting read-write permissions"
    find $DIR_PATH -type d -exec chmod 2775 {} +
    find $DIR_PATH -type f -exec chmod 664 {} +
fi
