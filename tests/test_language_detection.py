import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag_service import detect_query_language


def test_english_queries_stay_english():
    assert detect_query_language("I have a question about my account", "en-in") == "en-in"
    assert detect_query_language("what is the FD rate", "en-in") == "en-in"


def test_romanised_hindi_and_marathi():
    assert detect_query_language("mera balance kitna hai", "en-in") == "hi-in"
    assert detect_query_language("maza balance kiti aahe", "en-in") == "mr-in"


def test_devanagari_hindi_and_marathi():
    assert detect_query_language("मेरा बैलेंस कितना है", "en-in") == "hi-in"
    assert detect_query_language("माझी शिल्लक किती आहे", "en-in") == "mr-in"


def test_ambiguous_devanagari_honors_requested_indic_language():
    assert detect_query_language("नमस्ते", "hi-in") == "hi-in"
    assert detect_query_language("नमस्ते", "mr-in") == "mr-in"
    assert detect_query_language("नमस्ते", "en-in") == "hi-in"
