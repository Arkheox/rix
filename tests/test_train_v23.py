"""Unit tests for training/train_v23_v4.py: EMA BatchNorm buffer sync, V4TrainDataset fill_holes/boost."""
import io
import os
import sys
import unittest

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("rix", "training", "dataset")]

import gc_model as M
import model_v2 as M2
import run_gpu_proof_v21 as RP
import train_v23_v4 as TV


def _png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestTrainV23(unittest.TestCase):
    def test_ema_batchnorm_buffers_follow_model(self):
        """Fails if any BatchNorm buffer in ema differs from model after training steps + update_ema."""
        cfg = {**M2.DEFAULT_CFG_V2, "version": "2.3c", "unit_embed": False}
        M.OFFSETS[:] = cfg["offsets"]
        model = M2.RixV2(cfg, pretrained=False)
        model.set_separator_trainable(False)
        ema = M2.RixV2(cfg, pretrained=False)
        ema.load_state_dict(model.state_dict())
        ema.eval()

        # Snapshot initial BN buffers
        init_bn = {
            name: buf.clone()
            for name, buf in model.named_buffers()
            if "running_mean" in name or "running_var" in name
        }
        self.assertGreater(len(init_bn), 50)

        opt = RP.make_optimizer_v21(model, lr=1.2e-4, head_lr_scale=1.5, sep_lr_scale=0.1, weight_decay=1e-4)
        loss_fn = M2.RixLossV2(fault_pos_weight=12.0, w_fault=0.55, w_boundary=0.0, w_sep=0.0, w_cldice=0.35, w_unit_emb=0.0)

        # Run 3 CPU training steps with non-trivial inputs so BN running stats genuinely change
        torch.manual_seed(42)
        inst_np = np.ones((128, 128), dtype=np.int32)
        inst_np[:, 64:] = 2
        aff, mask = M.affinity_targets(inst_np)
        aff_t = torch.from_numpy(np.stack([aff, aff]).astype(np.float32))
        mask_t = torch.from_numpy(np.stack([mask, mask]).astype(np.float32))
        flt_t = torch.zeros((2, 1, 128, 128))
        has_flt = torch.tensor([1.0, 2.5])
        inst_t = torch.from_numpy(np.stack([inst_np, inst_np]).astype(np.int64))

        for step in range(3):
            model.train()
            opt.zero_grad(set_to_none=True)
            x = torch.randint(0, 255, (2, 3, 128, 128), dtype=torch.uint8)
            out = model(x, return_aux=True)
            loss, _ = loss_fn(out, aff_t, mask_t, flt_t, has_fault_gt=has_flt, plate_gt=None, inst_gt=inst_t)
            loss.backward()
            opt.step()
            TV.update_ema(ema, model, decay=0.995)

        changed = 0
        sep_changed = 0
        for (name, b_e), (_, b_m) in zip(ema.named_buffers(), model.named_buffers()):
            self.assertTrue(
                torch.equal(b_e, b_m),
                f"EMA buffer diverged from model on {name}: max_diff={(b_e.float() - b_m.float()).abs().max().item()}",
            )
            if name in init_bn and not torch.equal(b_m, init_bn[name]):
                changed += 1
                if name.startswith("sep."):
                    sep_changed += 1

        # Main encoder/decoder BN stats MUST have moved, while frozen sep BN stats MUST stay untouched
        self.assertGreater(changed, 20, "Expected main model BatchNorm buffers to update during training")
        self.assertEqual(sep_changed, 0, "Frozen separator BatchNorm buffers must not change")

    def test_v4_dataset_fill_holes_and_real_fault_boost(self):
        rgb = np.full((128, 128, 3), 200, dtype=np.uint8)
        inst = np.ones((128, 128), dtype=np.uint16)
        inst[50:53, 50:53] = 0  # interior hole to be filled by M.fill_holes
        flt = np.zeros((128, 128), dtype=np.uint8)
        row_brgm = {
            "id": "brgm_t0",
            "source": "BRGM-50k",
            "continent": "Europe",
            "kind": "real",
            "regime": "real_brgm50k",
            "has_fault_gt": True,
            "has_plate": False,
            "image_b": _png_bytes(rgb),
            "inst_b": _png_bytes(inst),
            "flt_b": _png_bytes(flt),
            "plate_b": None,
            "ink_b": None,
        }
        row_syn = {**row_brgm, "id": "syn_t0", "source": "USGS-CA", "kind": "synthetic"}
        ds = TV.V4TrainDataset([row_brgm, row_syn], M2.DEFAULT_CFG_V2["offsets"], crop=128, augment=True, seed=7, real_fault_boost=2.5)
        item_b = ds[0]
        item_s = ds[1]
        # has_flt is index 4, inst_t is index 5
        self.assertAlmostEqual(float(item_b[4]), 2.5, places=5)
        self.assertAlmostEqual(float(item_s[4]), 1.0, places=5)
        self.assertEqual(int((item_b[5] == 0).sum()), 0, "Expected M.fill_holes(inst) to fill interior hole")


if __name__ == "__main__":
    unittest.main()
