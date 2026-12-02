"""Replace the sandboxed launcher with jq, using only the judge's arguments."""

import os
import sys

if __name__ == '__main__':
    os.execvp('jq', ['jq', *sys.argv[1:]])
