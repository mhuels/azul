# SPDX-License-Identifier: GPL-3.0-or-later

SOURCE_COLOR_SHORTS = frozenset({"B", "Y", "R", "K", "W"})


def parse_source_token(token: str, num_factories: int) -> tuple[int, str] | None:
    value = token.strip().upper()
    if len(value) < 2:
        return None
    source_part = value[:-1]
    color_short = value[-1]
    if color_short not in SOURCE_COLOR_SHORTS:
        return None
    if not source_part.isdigit():
        return None
    source_id = int(source_part)
    if source_id < 0 or source_id > num_factories:
        return None
    return (source_id, color_short)


def parse_destination_token(token: str, min_dest: int = 0, max_dest: int = 5) -> int | None:
    value = token.strip()
    if not value.isdigit():
        return None
    destination = int(value)
    if destination < min_dest or destination > max_dest:
        return None
    return destination
