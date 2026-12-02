# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Train KineGS with a 3DGS-style command line and progress bar."""
from argparse import ArgumentParser
from collections.abc import Iterator

from tqdm import tqdm

from kinegs.__main__ import add_train_arguments, cmd_train


def training_progress(iterations: range) -> Iterator[int]:
    total = len(iterations)
    with tqdm(total=total, desc='Training progress', mininterval=0, miniters=1) as progress:
        for step, iteration in enumerate(iterations, start=1):
            yield iteration
            if step % 10 == 0 or step == total:
                progress.update(step - progress.n)


def main() -> int:
    parser = ArgumentParser(description='Train a KineGS scene.')
    add_train_arguments(parser)
    return cmd_train(parser.parse_args(), wrap_iterations=training_progress)


if __name__ == '__main__':
    raise SystemExit(main())
