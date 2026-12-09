"""Regressions fixed in 0.8.4.

1. An unclosed Vault lost every pending record at interpreter exit -- including
   the README's own first example, which left a 256-byte file with 0 records.
2. A one-member tagged group was REPLACED by the cosine window instead of being
   unioned with it, so a superseded record that had already been hoisted ranked
   above its group's current value.
3. The MCP server never told the assistant that the embedding endpoint was down
   and text was being encoded with the lexical fallback.
4. `nanomem_stats` handed the assistant ~3.3k characters of engine internals.
"""

import gc
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from conftest import ROOT
from nanomem import mcp as nm_mcp
from nanomem.vault import Vault

DAY = 86400.0
NOW = 1_765_000_000.0


class _HashEmbedder:
    """Deterministic, network-free; `last_backend` settable per test."""
    dim = 64
    last_backend = "model"

    def _v(self, t):
        seed = sum(ord(c) * (i + 1) for i, c in enumerate(t)) % (2 ** 32)
        x = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
        return x / np.linalg.norm(x)

    def embed(self, t):
        return self._v(t)

    def embed_batch(self, ts):
        return np.stack([self._v(t) for t in ts])


def _count(path):
    v = Vault(path, embedder=_HashEmbedder())
    try:
        return len(v.get_all_records(include_embeddings=False))
    finally:
        v.close()


def _run_child(code):
    prelude = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {ROOT!r}); sys.path.insert(0, {os.path.dirname(__file__)!r})
        from test_084_fixes import _HashEmbedder
        from nanomem.vault import Vault
    """)
    r = subprocess.run([sys.executable, "-c", prelude + textwrap.dedent(code)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr


# -- 1. pending writes survive a normal exit ---------------------------------

def test_unclosed_vault_is_flushed_at_interpreter_exit(vault_path):
    _run_child(f"""
        v = Vault({vault_path!r}, embedder=_HashEmbedder())
        for i in range(3):
            v.add(f"fact number {{i}}")
        # no close(), no flush(): the README example as first written
    """)
    assert _count(vault_path) == 3


def test_unclosed_vault_is_flushed_when_garbage_collected(vault_path):
    v = Vault(vault_path, embedder=_HashEmbedder())
    for i in range(3):
        v.add(f"fact number {i}")
    del v
    gc.collect()
    assert _count(vault_path) == 3


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_does_not_write_its_parents_pending_records(vault_path):
    _run_child(f"""
        import os
        v = Vault({vault_path!r}, embedder=_HashEmbedder())
        for i in range(3):
            v.add(f"fact number {{i}}")
        pid = os.fork()
        if pid == 0:
            sys.exit(0)            # runs atexit in the child
        os.waitpid(pid, 0)
        v.close()
    """)
    assert _count(vault_path) == 3


def test_a_hard_exit_keeps_flushed_records_and_loses_unflushed_ones(vault_path):
    """`os._exit` runs no atexit hook and no finalizer: the same as a kill -9
    for what reaches the file. What was flushed survives; what was not, is not."""
    _run_child(f"""
        import os
        v = Vault({vault_path!r}, embedder=_HashEmbedder())
        for i in range(3):
            v.add(f"flushed {{i}}")
        v.flush()
        for i in range(2):
            v.add(f"pending {{i}}")
        os._exit(0)
    """)
    assert _count(vault_path) == 3


def test_explicit_close_still_works_and_is_idempotent(vault_path):
    v = Vault(vault_path, embedder=_HashEmbedder())
    v.add("one")
    v.close()
    v.close()
    del v
    gc.collect()
    assert _count(vault_path) == 1


# -- 2. a hoisted superseded record no longer outranks its successor ---------

DATA = os.path.join(os.path.dirname(__file__), "data", "split_chain_nomic.npz")


class _TableEmbedder:
    """Looks texts up in vectors recorded once from nomic-embed-text."""
    dim = 768

    def __init__(self):
        z = np.load(DATA)
        V = z["V"].astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        self.table = dict(zip((str(t) for t in z["texts"]), V))

    def embed(self, t):
        return self.table[t]

    def embed_batch(self, ts):
        return np.stack([self.table[t] for t in ts])


def test_a_split_chain_ranks_the_current_value_first(vault_path):
    """No declared entity. The tagger files the middle record under `location`,
    the relevance floor drops Globex from the `career` group, and the cosine
    window (anchored on the `location` record) does not contain Acme. Through
    0.8.3 Acme kept its group hoist outside the resolved group and ranked first."""
    v = Vault(vault_path, embedder=_TableEmbedder())
    for text, age in (("I work at Acme Corp.", 300),
                      ("I moved jobs, I now work at Initech.", 155),
                      ("I switched again, I work at Globex now.", 10)):
        v.add(text, timestamp=NOW - age * DAY)
    hits = v.search("where do I work", top_k=3)
    order = [h["text"] for h in hits]
    assert order[0] == "I switched again, I work at Globex now.", order
    assert order.index("I work at Acme Corp.") > order.index(
        "I switched again, I work at Globex now.")
    acme = next(h for h in hits if h["text"] == "I work at Acme Corp.")
    assert acme["superseded"] is True
    v.close()


# -- 3. the MCP reply says when the lexical fallback was used ----------------

def test_mcp_add_and_search_warn_when_the_embedder_fell_back(vault_path):
    emb = _HashEmbedder()
    emb.last_backend = "offline-lexical"
    v = Vault(vault_path, embedder=emb)
    out = nm_mcp.dispatch(v, "nanomem_add", {"text": "My dog is called Biscuit."})
    assert out.startswith("Stored")
    assert "WARNING: the embedding model did not answer" in out
    assert "store this again" in out
    out = nm_mcp.dispatch(v, "nanomem_search", {"query": "what is my dog called"})
    assert "matched words, not meaning" in out
    v.close()


def test_mcp_replies_carry_no_warning_when_the_model_answered(vault_path):
    v = Vault(vault_path, embedder=_HashEmbedder())
    for tool, args in (("nanomem_add", {"text": "My dog is called Biscuit."}),
                       ("nanomem_search", {"query": "dog"}),
                       ("nanomem_history", {"query": "dog"})):
        assert "WARNING" not in nm_mcp.dispatch(v, tool, args)
    v.close()


# -- 4. nanomem_stats is short enough to hand to a model ---------------------

def test_mcp_stats_is_compact_and_reports_the_embedder(vault_path):
    v = Vault(vault_path, embedder=_HashEmbedder())
    nm_mcp.dispatch(v, "nanomem_add", {"text": "hello"})
    out = nm_mcp.dispatch(v, "nanomem_stats", {})
    s = json.loads(out)
    assert s["total_documents"] == 1
    assert s["embed_backend_last_call"] == "model"
    assert "active_heap_ram_method" not in s
    assert len(out) < 1200, len(out)
    v.close()
