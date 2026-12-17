"""Allow ``python -m judgemeter`` as well as the ``judgemeter`` command."""

import sys

from judgemeter.cli import main

sys.exit(main())
