# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import pytest

from kvcached.cli.kvctl import _parse_size


@pytest.mark.parametrize(
    ("size", "expected"),
    [("512M", 512 * 1024**2), ("1g", 1024**3), ("1.5kb", 1536), ("100_000", 100_000), ("0", 0)],
)
def test_parses_sizes(size, expected):
    assert _parse_size(size) == expected


@pytest.mark.parametrize("size", ["g", "MB", "  b ", "-1g", "-5", "inf", "infgb", "nan", "abc"])
def test_rejects_invalid_sizes(size):
    # A bare suffix used to parse as 0 bytes, which set a 0-byte limit.
    with pytest.raises(ValueError):
        _parse_size(size)
