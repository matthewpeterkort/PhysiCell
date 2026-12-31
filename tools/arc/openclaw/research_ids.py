"""Assignment and batch IDs are opaque labels. Only storage keys become paths."""

LABEL_HELP = "Use 1–64 printable characters starting with a letter or digit, without /, backslash or .."


def valid_label(value):
    return (isinstance(value, str) and 1 <= len(value) <= 64 and value[0].isalnum()
            and value.isprintable() and value == value.strip()
            and all(fragment not in value for fragment in ("/", "\\", "..")))
