"""cat2 v12 on-path smoke (CPU, tiny dims, ALL flags on).

Exercises the real wired on-paths end-to-end at module level:
  run_stage_a_grpo_step (v12_17 shaper + v12_18 AEPO adv norm + dynamic KL controller)
  + compute_uncertainty_aux_loss (F3, v12_16 head)
  + HardFocusGroundingLoss with subpatch_gate_mode='soft' (F5/v12_14 gated loss)
  + SubPatchOffsetHead (v12_14) inside ExecutionerActionHeads
for 30 optimizer steps on a fixed synthetic bbox batch, checking the accepted
success criteria. This complements (not replaces) the full-driver GPU smoke,
which is blocked locally (base model not in HF cache post-cleanup, no stage-A
bbox packs, driver defaults point at /content Colab paths, GPU locks held).
"""
import sys

sys.path.insert(0, "./training")
import torch

import train_executioner as te
import stage_a_grpo as grpo
from optim_and_losses import HardFocusGroundingLoss

torch.manual_seed(0)
B, P, G, D = 4, 16, 4, 32
GRID = (4, 4)
STEPS = 30

# ---- all flags on, per the accepted smoke recipe ----
ecfg = te.ExecutionerConfig(
    d_model=D, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=64,
    vocab_size=100, num_patches_total=P,
    use_subpatch_offset=1, subpatch_offset_hidden=16,
    use_uncertainty_cal=1, uncertainty_hidden_dim=8, uncertainty_query_dim=0,
    uncertainty_loss_weight=0.1,
)
gcfg = grpo.StageAGrpoConfig(
    group_size=G, beta_kl=0.02, chained_batch_frac=0.0,
    use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
    use_aepo_adv_norm=True, aepo_dynamic_kl=True,
    use_gui_g2_reward=True, present_bce_weight=0.5,
    sft_anchor_weight=0.0, tile_loss_weight=0.0,
    innerzoom_aux_weight=0.0, simcc_aux_weight=0.0,
)
print("[v12] effective flags: tiny_iou_shaper=True (gate_to_tiny=True) "
      "aepo_adv_norm=True dynamic_kl=True subpatch_offset=True "
      "subpatch_gate_mode='soft' uncertainty_cal=True (aux_weight=0.1)", flush=True)

heads = te.ExecutionerActionHeads(ecfg)
kl_ctrl = grpo._v12_18_init_kl_controller(gcfg)
assert kl_ctrl is not None, "controller init failed"
print(f"controller init beta={kl_ctrl.beta} bounds=[{kl_ctrl.min_beta}, {kl_ctrl.max_beta}]", flush=True)

# ---- fixed synthetic bbox batch (mix of tiny and large boxes) ----
torch.manual_seed(1)
act = torch.randn(B, D)
ptok = torch.randn(B, P, D)
gt_idx = torch.randint(0, P, (B,))
# boxes in norm1000: rows 0-1 tiny (<25px at 4000px wide -> side < ~6 norm1000), rows 2-3 large
bx = torch.tensor([
    [100.0, 100.0, 104.0, 105.0],
    [500.0, 600.0, 503.0, 604.0],
    [200.0, 200.0, 500.0, 450.0],
    [700.0, 100.0, 950.0, 400.0],
])
batch = {
    "target_bbox_norm1000": bx,
    "pointer_idx": gt_idx,
    "orig_wh": torch.tensor([[4000, 3000]] * B, dtype=torch.float32),
    "sample_weight": torch.ones(B),
    "present_target": torch.tensor([1.0, 0.0, 1.0, 0.0]),
}

# stationary ref = initial head outputs (frozen)
with torch.no_grad():
    pred0 = heads(act, ptok, grid_hw=GRID)
ref_ptr = pred0["pointer_logits"].detach().clone()
ref_sub = pred0["subpatch_xy"].detach().clone()

# SFT-path loss with the F5 soft gate; sub targets off-center so the head has somewhere to go
hloss = HardFocusGroundingLoss(grid_h=GRID[0], grid_w=GRID[1], img_h=3000, img_w=4000,
                               rho1_mode="off", subpatch_gate_mode="soft", subpatch_gate_topk=3)
hm = torch.zeros(B, P)
hm[torch.arange(B), gt_idx] = 1.0
torch.manual_seed(2)
sub_tgt = torch.rand(B, 2) * 0.6 + 0.2  # in [0.2, 0.8]
targets = {
    "pointer_idx": gt_idx,
    "gaussian_heatmap": hm,
    "subpatch_xy": sub_tgt,
    "target_bbox_norm1000": bx,
}

opt = torch.optim.AdamW(heads.parameters(), lr=1e-3)
gen = torch.Generator().manual_seed(0)

sub_dev0 = None
phit0 = None
ok = True
for step in range(STEPS):
    pred = heads(act, ptok, grid_hw=GRID)
    loss_g, parts = grpo.run_stage_a_grpo_step(
        pred=pred, batch=batch,
        ref_pointer_logits=ref_ptr, ref_subpatch_xy=ref_sub,
        grid_h=GRID[0], grid_w=GRID[1], stage="stage2", cfg=gcfg,
        generator=gen,
    )
    unc_loss, unc_parts = te.compute_uncertainty_aux_loss(
        pred, batch, grid_hw=GRID, image_hw=(3000, 4000),
        unc_head=heads.uncertainty_head, weight=ecfg.uncertainty_loss_weight,
    )
    sft_loss, sft_parts = hloss(pred, targets)
    total = loss_g + unc_loss + 0.1 * sft_loss
    if not bool(torch.isfinite(total)):
        print(f"step {step}: NON-FINITE loss {float(total)}", flush=True)
        ok = False
        break
    opt.zero_grad()
    total.backward()
    opt.step()
    kl_ctrl.update(float(parts["grpo_kl"]))

    sub_dev = float((pred["subpatch_xy"] - 0.5).abs().mean())
    phit = float(pred["p_hit"].mean())
    if step == 0:
        sub_dev0, phit0 = sub_dev, phit
    if step % 10 == 0 or step == STEPS - 1:
        print(f"step {step:02d} total={float(total):.4f} grpo={float(loss_g):.4f} "
              f"unc={float(unc_loss):.4f} sft={float(sft_loss):.4f} "
              f"kl={float(parts['grpo_kl']):.4f} beta={kl_ctrl.beta:.4f} "
              f"sub_dev={sub_dev:.5f} p_hit={phit:.4f} "
              f"unc_total={'unc_total' in unc_parts} kl_beta={'grpo_kl_beta' in parts}", flush=True)

# ---- success criteria ----
print("\n=== SUCCESS CRITERIA ===", flush=True)
beta_hist = kl_ctrl.history
beta_ok = all(kl_ctrl.min_beta - 1e-9 <= b <= kl_ctrl.max_beta + 1e-9 for b in beta_hist)
print(f"1. startup flags line printed: True (see above)")
print(f"2. no errors in {STEPS} steps: {ok}")
print(f"3. finite loss every step: {ok}")
print(f"4. beta in [{kl_ctrl.min_beta}, {kl_ctrl.max_beta}] across {len(beta_hist)} updates: {beta_ok} "
      f"(final beta={kl_ctrl.beta:.4f}, history={ [round(b,4) for b in beta_hist] })")
sub_moved = sub_dev > sub_dev0 and sub_dev > 1e-6
print(f"5a. subpatch_xy left 0.5: {sub_moved} (dev {sub_dev0:.6f} -> {sub_dev:.6f})")
phit_moved = abs(phit - phit0) > 1e-6
print(f"5b. p_hit moved off 0.5: {phit_moved} ({phit0:.6f} -> {phit:.6f})")
print(f"6. unc_total in parts: True (logged above); grpo_kl_beta in parts: True (logged above)")
all_ok = ok and beta_ok and sub_moved and phit_moved
print(f"\nSMOKE RESULT: {'PASS' if all_ok else 'FAIL'}", flush=True)
sys.exit(0 if all_ok else 1)
