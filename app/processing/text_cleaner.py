
import re
import unicodedata


def clean_text(text):
    """
    Cleans extracted document text while preserving
    meaningful paragraphs and code formatting.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Normalize Unicode characters.
    text = unicodedata.normalize("NFKC", text)

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unwanted control characters.
    text = "".join(
        character
        for character in text
        if character == "\n"
        or character == "\t"
        or unicodedata.category(character)[0] != "C"
    )

    # Remove trailing spaces from each line.
    lines = [
        line.rstrip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Replace excessive blank lines with at most two.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove unnecessary spaces at document boundaries.
    text = text.strip()

    return text
