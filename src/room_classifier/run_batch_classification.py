"""Run batch classification.

Originally written as a one-off operational job and kept as it ran, with
the module-level work moved into ``main()`` so that importing this file
no longer opens a connection. Exit code 0 on success.
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

LOGGER = logging.getLogger("run-batch-classification")


def main(argv: list[str] | None = None) -> int:
    """Run the script. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        type=int,
        default=1000,
        help="how many batches to run (default: %(default)s)",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=2.0,
        help="seconds to wait between batches (default: %(default)s)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="log every record",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    # The original looped to 200000000000, which is not a batch count
    # but a stand-in for "keep going", and shelled out through the
    # shell to a file that no longer exists under that name.
    script = Path(__file__).with_name("classify_room_type.py")
    for iterate in range(1, args.batches + 1):
        LOGGER.info("Batch number in process: %s", iterate)
        subprocess.run([sys.executable, str(script)], check=True)
        LOGGER.info(
            "Batch number image classification process completed: %s",
            iterate,
        )
        time.sleep(args.pause)

    return 0


if __name__ == "__main__":
    sys.exit(main())
