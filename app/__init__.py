import sys

from dotenv import load_dotenv

load_dotenv()

# Debug prints throughout the pipeline log raw OCR text, which can contain
# Devanagari (Hindi) -- on Windows consoles using a legacy codepage (cp1252)
# this crashes with UnicodeEncodeError. Force UTF-8 with lossy fallback
# instead of erroring, since this is a required part of Hindi-chargesheet
# support, not an edge case.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
