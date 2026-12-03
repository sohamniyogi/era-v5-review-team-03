"""The frozen G3 tokenizer p1536 as the byte table KAS and KE-gram need (rows [V, P] uint8, lengths [V]).  [v5prod/v5/data/tokenizer_p1536.py]
New file. Source: teams/03-tokenizer/release/README.md (p1536, frozen 16 Nov; tokenizer.json sha256 e6b93a93...; 131,072 ids; 356 special tokens; eos 130822).
The file is read only and verified by sha256 before use. Byte-level BPE (decoder ByteLevel): a vocab string maps to its bytes through the inverse of the GPT-2
bytes_to_unicode table; a special (added) token is the UTF-8 of its content. Path: $V5_TOKENIZER, else the job-host copy $V5_LAB/inputs/tokenizer_p1536.json."""
from __future__ import annotations
import hashlib, json, os
from typing import List, Optional, Tuple
import numpy as np

P1536_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
DEFAULT = os.environ.get("V5_TOKENIZER") or os.path.expandvars("$V5_LAB/inputs/tokenizer_p1536.json")
VOCAB, EOS = 131072, 130822


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def token_bytes(path: Optional[str] = None, verify: bool = True) -> List[bytes]:
    path = path or DEFAULT
    raw = open(path, "rb").read()
    if verify and hashlib.sha256(raw).hexdigest() != P1536_SHA256:
        raise ValueError(f"{path}: not the frozen p1536 tokenizer (sha256 {hashlib.sha256(raw).hexdigest()[:12]} != {P1536_SHA256[:12]})")
    t = json.loads(raw); inv = {u: b for b, u in _bytes_to_unicode().items()}
    out: List[Optional[bytes]] = [None] * VOCAB
    for s, i in t["model"]["vocab"].items(): out[i] = bytes(inv[c] for c in s)
    for a in t["added_tokens"]: out[a["id"]] = a["content"].encode("utf-8")
    missing = [i for i, b in enumerate(out) if b is None]
    if missing: raise ValueError(f"{len(missing)} ids without a token, first {missing[:5]}")
    return out


def kas_rows(path: Optional[str] = None, max_pos: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """rows [V, P] uint8 (zero padded), lengths [V] int64, P = the longest token (must fit KAS MAX_POS)."""
    tb = token_bytes(path)
    from v5.model.embedding_head import MAX_POS
    P = max(len(b) for b in tb); lim = max_pos or MAX_POS
    if P > lim: raise ValueError(f"a p1536 token has {P} bytes, more than KAS MAX_POS {lim}")
    if min(len(b) for b in tb) < 1: raise ValueError("a token with 0 bytes")
    rows = np.zeros((VOCAB, P), dtype=np.uint8); lens = np.array([len(b) for b in tb], dtype=np.int64)
    for i, b in enumerate(tb): rows[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)
    return rows, lens
