"""Gate for v5/data/tokenizer_p1536.py (the byte table of the frozen tokenizer). CPU. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_tokenizer_p1536_bytes.py
The first tests need no file; the last one needs the frozen tokenizer.json (set V5_TOKENIZER) and is skipped without it."""
import os, sys, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.data import tokenizer_p1536 as tk


def test_byte_to_unicode_is_a_bijection_on_256_bytes():
    m = tk._bytes_to_unicode()
    assert sorted(m) == list(range(256)) and len(set(m.values())) == 256
    assert all(m[b] == chr(b) for b in range(ord("!"), ord("~") + 1))        # printable ASCII maps to itself


def test_constants():
    assert tk.VOCAB == 131072 and 0 <= tk.EOS < tk.VOCAB and len(tk.P1536_SHA256) == 64


def test_wrong_file_is_refused(tmp_path):
    p = tmp_path / "tokenizer.json"; p.write_text("{}")
    with pytest.raises(ValueError, match="not the frozen p1536"):
        tk.token_bytes(str(p))


@pytest.mark.skipif(not (os.environ.get("V5_TOKENIZER") and os.path.exists(os.environ["V5_TOKENIZER"])), reason="V5_TOKENIZER not set")
def test_table_of_the_frozen_tokenizer():
    tb = tk.token_bytes()
    assert len(tb) == tk.VOCAB and min(len(b) for b in tb) >= 1
    rows, lens = tk.kas_rows()
    assert rows.shape[0] == tk.VOCAB and int(lens.max()) <= rows.shape[1] and all(bytes(rows[i, :lens[i]]) == tb[i] for i in range(0, tk.VOCAB, 997))
