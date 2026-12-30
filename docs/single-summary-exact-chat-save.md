# Exact-chat save after one in-place summary

This change has two separate parts. **3ASiC's [#653](https://github.com/stephenschoettler/hermes-lcm/pull/653)** delta preserves the ingest cursor and lifecycle owner when compression keeps the same physical session. Without it, preflight writes the fourth send and the post-compression ingest can write that send again. Legitimate equal-text sends are separate occurrences and must both remain. The follow-up carries the real append evidence across the host's preflight, worker snapshot and same-session adoption, so close can verify the ordered original rows, the one published summary leaf, the retained tail and the final reply. It does not treat successful finalization or a text match alone as a verified save.

**Host dependency.** The direct, offline host/LCM check used corrected Hermes Agent v0.23.5 at `d4dfbef8befa51c89f2de5bd467aee9be43ea125` (Eva / 100yenadmin's [#121378](https://github.com/NousResearch/hermes-agent/pull/121378) change). The corrected host keeps the context-engine session open during in-place compaction and supplies the preflight/snapshot/adoption sequence. The result does not qualify stock v0.23.5 or imply a new plugin installation dependency.

From the LCM repository root, with the normal test environment available:

```sh
python -m pytest -q tests/test_inplace_compaction_save.py \
  tests/test_inplace_compression_cursor.py tests/test_inplace_compression_ownership.py \
  tests/test_session_end_outcome.py tests/test_session_end_provenance.py
```

The first file supplies only synthetic host messages, scheduling metadata and a deterministic summary. It runs the real LCM preflight, worker compaction, adoption, writes and close against temporary SQLite stores. It checks the four sends and exact final reply, including equal-text sends, and refuses verification for an absent reply, reordered summary ancestry or a reply assigned to another conversation. These pytest cases do not execute the native host caller; the earlier direct host/LCM check is separate.

The demonstrated scope is one summary leaf in an automatic in-place compaction and close of that exact chat. A successful close here is not evidence for multiple leaves, cold reopen, a frontend or gateway acknowledgement, vanilla-host compatibility, installation or release readiness.
