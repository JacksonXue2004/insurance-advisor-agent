"""Text normalisation shared by the index builder and the runner."""

import re
import unicodedata

HTML_TAG = re.compile(r"</?(table|thead|tbody|tr|td|th|br|p|span|div|sup|sub)\b[^>]*>", re.I)


def normalize(text: str) -> str:
    """Make clause text comparable across the PDF, MinerU output and the cleaned Markdown:
    NFKC (full-width to half-width), no table tags, no whitespace or Markdown markup."""
    text = unicodedata.normalize("NFKC", text)
    text = HTML_TAG.sub("", text)
    text = text.replace("\\times", "×").replace("\\%", "%").replace("$", "")
    return re.sub(r"[\s|*#`]", "", text)
