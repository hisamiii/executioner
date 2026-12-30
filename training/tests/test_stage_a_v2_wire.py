"""Unit tests for Stage A v2 live-V6E1-verified whole_lm recipe & HF cache persistence."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import run_v6e_stage_a_v2 as v2  # noqa: E402
import run_v6e_stage_a_v2_pipeline as pipe  # noqa: E402
import stage_a_data as sad  # noqa: E402
import train_executioner as te  # noqa: E402


def _mock_safetensors():
    try:
        import safetensors.torch  # noqa: F401
        return False
    except ImportError:
        store: dict[str, dict[str, torch.Tensor]] = {}
        st_pkg = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.save_file = lambda sd, path: (
            store.__setitem__(str(path), {k: v.clone() for k, v in sd.items()}),
            Path(path).write_bytes(b"ST"),
        )
        st_torch.load_file = lambda path, device="cpu": {
            k: v.to(device=device) for k, v in store[str(path)].items()
        }
        st_pkg.torch = st_torch
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch
        return True


def _unmock_safetensors(installed: bool) -> None:
    if installed:
        sys.modules.pop("safetensors.torch", None)
        sys.modules.pop("safetensors", None)


class _FakeOptimizedModule(nn.Module):
    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        self._orig_mod = mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


class _DummyVLInner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.multi_modal_projector = nn.Linear(8, 8)
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(16, 8)
        self.language_model.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])


class _DummyVLBase(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _DummyVLInner()
        self.config = types.SimpleNamespace(save_pretrained=lambda d: (Path(d) / "config.json").write_text("{}"))
        self.saved_sd: dict[str, torch.Tensor] | None = None

    def save_pretrained(self, out_dir, safe_serialization=True, state_dict=None):
        assert state_dict is not None
        assert not any("_orig_mod" in k for k in state_dict), f"leaked _orig_mod: {list(state_dict)}"
        assert all(v.device.type == "cpu" for v in state_dict.values())
        self.saved_sd = {k: v.clone() for k, v in state_dict.items()}
        (Path(out_dir) / "config.json").write_text("{}")


def test_whole_lm_compile_wrapping_export_strip_and_reload_parity(tmp_path, monkeypatch):
    installed = _mock_safetensors()
    try:
        compiled_calls: list[tuple[int, bool]] = []

        def _fake_compile(mod, dynamic=False, **kwargs):
            compiled_calls.append((id(mod), dynamic))
            return _FakeOptimizedModule(mod)

        monkeypatch.setattr(torch, "compile", _fake_compile)

        base = _DummyVLBase()
        expected_keys = set(base.state_dict().keys())
        proj_id = id(base.model.multi_modal_projector)
        lm_id = id(base.model.language_model)
        vt_ids = [id(layer) for layer in base.model.vision_tower.layers]

        applied = v2.apply_stage_a_v2_compile(base.model, "whole_lm")
        assert applied == "whole_lm"
        # Exact V6E1 whole_lm topology: each vision_tower layer compiled, whole language_model compiled, projector eager.
        assert isinstance(base.model.language_model, _FakeOptimizedModule)
        assert all(isinstance(layer, _FakeOptimizedModule) for layer in base.model.vision_tower.layers)
        assert not isinstance(base.model.multi_modal_projector, _FakeOptimizedModule)
        assert (lm_id, False) in compiled_calls
        assert all((vid, False) in compiled_calls for vid in vt_ids)
        assert all(cid != proj_id for cid, _ in compiled_calls)

        # Confirm raw state_dict actually contains _orig_mod markers before stripping.
        raw_keys = list(base.state_dict().keys())
        assert any("model.language_model._orig_mod." in k for k in raw_keys)
        assert any("model.vision_tower.layers.0._orig_mod." in k for k in raw_keys)

        ecfg = te.ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
        head = te.ExecutionerActionHeads(ecfg)
        rep = v2.export_stage_a_v2_bundle(
            base,
            head,
            ecfg,
            tmp_path / "whole_lm_export",
            verify_reload=True,
            reload_fn=lambda _: {k: v.clone() for k, v in base.saved_sd.items()},
        )
        assert base.saved_sd is not None
        assert set(base.saved_sd.keys()) == expected_keys
        assert all("_orig_mod" not in k for k in base.saved_sd)
        assert rep["reload_parity"]["checked"] is True
        assert rep["reload_parity"]["max_abs_diff"] == 0.0
        assert rep["reload_parity"]["passed"] is True

        # Nested ._orig_mod._orig_mod. keys must also strip cleanly without leaving markers.
        class _NestedMod(nn.Module):
            def state_dict(self, *args, **kwargs):
                return {"model.language_model._orig_mod._orig_mod.layers.0.weight": torch.ones(2, 2)}

        stripped_nested = v2.build_stripped_cpu_state_dict(_NestedMod())
        assert list(stripped_nested.keys()) == ["model.language_model.layers.0.weight"]

        # per_layer and none modes remain supported and invalid mode fails closed.
        base_pl = _DummyVLBase()
        assert v2.apply_stage_a_v2_compile(base_pl.model, "per_layer") == "per_layer"
        assert not isinstance(base_pl.model.language_model, _FakeOptimizedModule)
        assert all(isinstance(layer, _FakeOptimizedModule) for layer in base_pl.model.language_model.layers)

        base_none = _DummyVLBase()
        assert v2.apply_stage_a_v2_compile(base_none.model, "none") == "none"
        assert not isinstance(base_none.model.language_model, _FakeOptimizedModule)

        with pytest.raises(ValueError, match="unsupported compile_mode"):
            v2.apply_stage_a_v2_compile(base_none.model, "bogus")
    finally:
        _unmock_safetensors(installed)


def test_real_torch_compile_whole_lm_strip_if_available(tmp_path):
    """Verify real torch.compile produces ._orig_mod. keys stripped to 0 with exact parity."""
    installed = _mock_safetensors()
    try:
        base = _DummyVLBase()
        expected_keys = set(base.state_dict().keys())
        base.model.language_model = torch.compile(base.model.language_model, dynamic=False)
        assert any("model.language_model._orig_mod." in k for k in base.state_dict())

        ecfg = te.ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
        head = te.ExecutionerActionHeads(ecfg)
        rep = v2.export_stage_a_v2_bundle(
            base,
            head,
            ecfg,
            tmp_path / "real_compile_export",
            verify_reload=True,
            reload_fn=lambda _: {k: v.clone() for k, v in base.saved_sd.items()},
        )
        assert set(base.saved_sd.keys()) == expected_keys
        assert all("_orig_mod" not in k for k in base.saved_sd)
        assert rep["reload_parity"]["passed"] is True
        assert rep["reload_parity"]["max_abs_diff"] == 0.0
    finally:
        _unmock_safetensors(installed)




def _make_sig(sha_tag: str = "aaa") -> dict:
    idx = sad.ZeroLeakageIndex()
    idx.add_eval_item(filename="eval.png", sha256=sha_tag, dhash=1)
    return v2._leakage_index_signature(idx)


def test_hf_cache_manifest_verification_rejects_mismatch_and_handles_upload_download(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    ram_src = src_dir / "stage_a_v2_jpeg_packs.pt"
    eval_src = src_dir / "eval_pool_v2_lossless.pt"
    ram_src.write_bytes(b"RAM_CACHE_BYTES_V1")
    eval_src.write_bytes(b"EVAL_CACHE_BYTES_V1")
    sig_ok = _make_sig("111")
    sig_stale = _make_sig("222")

    manifest = pipe.build_cache_manifest(ram_src, eval_src, leakage_sig=sig_ok, pack_k=2, cache_target_rows=200_000)
    ok, reason = pipe.verify_cache_manifest(
        manifest, expected_leakage_sig=sig_ok, expected_pack_k=2, file_paths={"ram_cache": ram_src, "eval_cache": eval_src}
    )
    assert ok and reason == "ok"

    # Reject mismatched leakage signature (stale/leaked index).
    ok, reason = pipe.verify_cache_manifest(manifest, expected_leakage_sig=sig_stale, expected_pack_k=2)
    assert not ok and "leakage_index_sig" in reason

    # Reject mismatched pack_k.
    ok, reason = pipe.verify_cache_manifest(manifest, expected_leakage_sig=sig_ok, expected_pack_k=8)
    assert not ok and "pack_k" in reason

    # Reject path traversal filename.
    bad_name = json.loads(json.dumps(manifest))
    bad_name["files"]["ram_cache"]["filename"] = "../evil.pt"
    ok, reason = pipe.verify_cache_manifest(bad_name, expected_leakage_sig=sig_ok, expected_pack_k=2)
    assert not ok and "invalid filename" in reason

    # Reject corrupted sha256 (same size, flipped byte).
    bad_blob = tmp_path / "corrupt.pt"
    bad_blob.write_bytes(b"X" + ram_src.read_bytes()[1:])
    ok, reason = pipe.verify_cache_manifest(
        manifest, expected_leakage_sig=sig_ok, expected_pack_k=2, file_paths={"ram_cache": bad_blob, "eval_cache": eval_src}
    )
    assert not ok and "sha256 mismatch" in reason

    # Download hit copies & verifies cleanly.
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    (remote_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (remote_dir / ram_src.name).write_bytes(ram_src.read_bytes())
    (remote_dir / eval_src.name).write_bytes(eval_src.read_bytes())

    def _dl_ok(rel_path: str) -> Path:
        return remote_dir / Path(rel_path).name

    dst_dir = tmp_path / "dst"
    ram_dst = dst_dir / ram_src.name
    eval_dst = dst_dir / eval_src.name
    res_hit = pipe.maybe_download_hf_cache(
        repo_id="hisamiii/executioner-stagea-v2",
        subdir="cache",
        repo_type="model",
        ram_cache_path=ram_dst,
        eval_cache_path=eval_dst,
        expected_leakage_sig=sig_ok,
        expected_pack_k=2,
        download_fn=_dl_ok,
    )
    assert res_hit["status"] == "hit"
    assert ram_dst.read_bytes() == ram_src.read_bytes()
    assert eval_dst.read_bytes() == eval_src.read_bytes()

    # Download with stale leakage signature must be rejected and leave targets untouched.
    dst_stale = tmp_path / "dst_stale"
    res_rej = pipe.maybe_download_hf_cache(
        repo_id="hisamiii/executioner-stagea-v2",
        subdir="cache",
        repo_type="model",
        ram_cache_path=dst_stale / ram_src.name,
        eval_cache_path=dst_stale / eval_src.name,
        expected_leakage_sig=sig_stale,
        expected_pack_k=2,
        download_fn=_dl_ok,
    )
    assert res_rej["status"] == "rejected"
    assert not (dst_stale / ram_src.name).exists()

    # Download with corrupted remote blob must be rejected and clean up staging files.
    (remote_dir / eval_src.name).write_bytes(b"Z" + eval_src.read_bytes()[1:])
    dst_corrupt = tmp_path / "dst_corrupt"
    res_corrupt = pipe.maybe_download_hf_cache(
        repo_id="hisamiii/executioner-stagea-v2",
        subdir="cache",
        repo_type="model",
        ram_cache_path=dst_corrupt / ram_src.name,
        eval_cache_path=dst_corrupt / eval_src.name,
        expected_leakage_sig=sig_ok,
        expected_pack_k=2,
        download_fn=_dl_ok,
    )
    assert res_corrupt["status"] == "rejected" and "sha256 mismatch" in res_corrupt["reason"]
    assert not (dst_corrupt / ram_src.name).exists()
    assert not (dst_corrupt / f".{ram_src.name}.hf_tmp").exists()

    # Download miss when manifest absent.
    res_miss = pipe.maybe_download_hf_cache(
        repo_id="hisamiii/executioner-stagea-v2",
        subdir="cache",
        repo_type="model",
        ram_cache_path=dst_corrupt / ram_src.name,
        eval_cache_path=dst_corrupt / eval_src.name,
        expected_leakage_sig=sig_ok,
        expected_pack_k=2,
        download_fn=lambda _: (_ for _ in ()).throw(FileNotFoundError("404")),
    )
    assert res_miss["status"] == "miss"

    # Upload writes blobs first, manifest.json last, and enforces size cap.
    uploads: list[str] = []

    class _FakeHfApi:
        def __init__(self, existing_bytes: int = 0) -> None:
            self._existing = existing_bytes

        def repo_info(self, repo_id, repo_type, files_metadata=True):
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(size=self._existing)])

        def create_repo(self, repo_id, repo_type, private=True, exist_ok=True):
            assert private is True and exist_ok is True

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            uploads.append(path_in_repo)

    res_up = pipe.maybe_upload_hf_cache(
        repo_id="hisamiii/executioner-stagea-v2",
        subdir="cache",
        repo_type="model",
        ram_cache_path=ram_src,
        eval_cache_path=eval_src,
        leakage_sig=sig_ok,
        pack_k=2,
        cache_target_rows=200_000,
        hf_api=_FakeHfApi(existing_bytes=0),
    )
    assert res_up["status"] == "uploaded"
    assert uploads == [
        f"cache/{ram_src.name}",
        f"cache/{eval_src.name}",
        "cache/manifest.json",
    ]

    with pytest.raises(ValueError, match="exceeds cap"):
        pipe.maybe_upload_hf_cache(
            repo_id="hisamiii/executioner-stagea-v2",
            subdir="cache",
            repo_type="model",
            ram_cache_path=ram_src,
            eval_cache_path=eval_src,
            leakage_sig=sig_ok,
            pack_k=2,
            cache_target_rows=200_000,
            max_total_gib=1.0,
            hf_api=_FakeHfApi(existing_bytes=2 * (1024 ** 3)),
        )
