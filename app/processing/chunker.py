
import re

from app.config import settings


def split_long_paragraph(paragraph, chunk_size, chunk_overlap):
    """
    Splits a paragraph that is larger than the allowed
    chunk size.

    It uses overlap to preserve context between chunks.
    """

    chunks = []

    start = 0

    while start < len(paragraph):

        end = min(
            start + chunk_size,
            len(paragraph)
        )

        # Prefer splitting at a space instead of
        # cutting a word in the middle.
        if end < len(paragraph):

            boundary = paragraph.rfind(
                " ",
                start,
                end
            )

            if boundary > start + chunk_size // 2:
                end = boundary

        chunk = paragraph[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when the entire paragraph has been processed.
        if end >= len(paragraph):
            break

        # Move backwards to create overlap.
        start = max(
            start + 1,
            end - chunk_overlap
        )

    return chunks


def chunk_document(
    text,
    chunk_size=None,
    chunk_overlap=None
):
    """
    Divides cleaned document text into meaningful chunks.

    Strategy:
    1. Separate paragraphs.
    2. Combine paragraphs while respecting chunk size.
    3. Preserve overlap between neighboring chunks.
    4. Split exceptionally long paragraphs separately.

    Returns a list of text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("Document text must be a string.")

    if not text.strip():
        return []

    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE

    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    # Separate paragraphs using one or more blank lines.
    paragraphs = re.split(
        r"\n\s*\n",
        text
    )

    paragraphs = [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]

    chunks = []

    current_chunk = ""

    for paragraph in paragraphs:

        # Handle paragraphs that are too large.
        if len(paragraph) > chunk_size:

            # Save the previously accumulated content.
            if current_chunk:
                chunks.append(current_chunk)

            current_chunk = ""

            # Split the oversized paragraph.
            long_chunks = split_long_paragraph(
                paragraph,
                chunk_size,
                chunk_overlap
            )

            chunks.extend(long_chunks)

            continue

        # Check whether the next paragraph fits.
        if not current_chunk:

            current_chunk = paragraph

        else:

            combined_text = (
                current_chunk
                + "\n\n"
                + paragraph
            )

            if len(combined_text) <= chunk_size:

                current_chunk = combined_text

            else:

                # Save the current chunk.
                chunks.append(current_chunk)

                # Carry a small portion of the previous
                # chunk into the next one.
                overlap_text = current_chunk[-chunk_overlap:]

                current_chunk = (
                    overlap_text
                    + "\n\n"
                    + paragraph
                )

                # If overlap makes the chunk too large,
                # keep the paragraph intact instead.
                if len(current_chunk) > chunk_size:
                    current_chunk = paragraph

    # Save the final remaining chunk.
    if current_chunk:
        chunks.append(current_chunk)

    return chunks

