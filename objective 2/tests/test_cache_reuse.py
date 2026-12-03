"""Tests for cache reuse: a cache from a sibling folder is used only when the
data-pipeline code that built it is identical here."""
import os

import pytest


def _make_folder(root, name, files):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    for rel, text in files.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    return d


def _sources(tag="same"):
    import main as o2main
    return {rel: f"# {rel} {tag}\n" for rel in o2main.CACHE_SOURCE_FILES}


def test_local_cache_wins(tmp_path):
    import main as o2main
    here = _make_folder(tmp_path, "objective 2 variant", _sources())
    open(os.path.join(here, "o2_sc_cache_v3.pt"), "wb").close()
    got = o2main.resolve_cache("o2_sc_cache_v3.pt", here=here, candidates=[])
    assert got == os.path.join(here, "o2_sc_cache_v3.pt")


def test_sibling_cache_is_used_when_the_pipeline_code_is_identical(tmp_path, capsys):
    import main as o2main
    here = _make_folder(tmp_path, "objective 2 variant", _sources())
    sib = _make_folder(tmp_path, "objective 2", _sources())
    open(os.path.join(sib, "o2_sc_cache_v3.pt"), "wb").close()
    got = o2main.resolve_cache("o2_sc_cache_v3.pt", here=here, candidates=[sib])
    assert got == os.path.join(sib, "o2_sc_cache_v3.pt")
    assert "reusing" in capsys.readouterr().out.lower()


def test_sibling_cache_is_refused_when_the_pipeline_code_differs(tmp_path):
    import main as o2main
    here = _make_folder(tmp_path, "objective 2 variant", _sources("new"))
    sib = _make_folder(tmp_path, "objective 2", _sources("old"))
    open(os.path.join(sib, "o2_sc_cache_v3.pt"), "wb").close()
    with pytest.raises(SystemExit) as e:
        o2main.resolve_cache("o2_sc_cache_v3.pt", here=here, candidates=[sib])
    assert "differ" in str(e.value)


def test_missing_everywhere_falls_back_to_the_local_name(tmp_path):
    import main as o2main
    here = _make_folder(tmp_path, "objective 2 variant", _sources())
    sib = _make_folder(tmp_path, "objective 2", _sources())
    got = o2main.resolve_cache("o2_sc_cache_v3.pt", here=here, candidates=[sib])
    assert got == os.path.join(here, "o2_sc_cache_v3.pt")


def test_fingerprint_covers_the_cache_relevant_config_values(tmp_path):
    """Identical source files but a different max_chunks must not share a cache."""
    import main as o2main
    here = _make_folder(tmp_path, "a", _sources())
    fp1 = o2main.cache_fingerprint(here, config_values={"max_chunks": 24, "max_length": 512})
    fp2 = o2main.cache_fingerprint(here, config_values={"max_chunks": 16, "max_length": 512})
    fp3 = o2main.cache_fingerprint(here, config_values={"max_chunks": 24, "max_length": 512})
    assert fp1 != fp2 and fp1 == fp3


def test_this_folder_never_reuses_the_sibling_24_chunk_caches():
    """This folder builds its own 48-chunk caches: the default names carry the
    _c48 suffix and the fingerprint differs from the sibling's."""
    import main as o2main
    from utils.config import Config
    here = os.path.dirname(os.path.abspath(o2main.__file__))
    assert Config.max_chunks == 48
    assert o2main.default_cache_names() == ("o2_sc_cache_v3_c48.pt",
                                            "o2_delhi_cache_v3_c48.pt")
    sib = os.path.join(os.path.dirname(here), "objective 2")
    if not os.path.isdir(sib):
        pytest.skip("sibling objective 2 folder not present")
    assert o2main.cache_fingerprint(here) != o2main.cache_fingerprint(sib)
