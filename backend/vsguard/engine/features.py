"""Frozen encoders: XLS-R truncated at the selected layer (mean+std pooled), ECAPA-TDNN, Praat prosody."""
import numpy as np
import torch

from .audio import SR

ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
# Hugging Face snapshots the system was tested with, so a fresh clone downloads the same weights.
REVISIONS = {
    "facebook/wav2vec2-xls-r-300m": "1a640f32ac3e39899438a2931f9924c02f080a54",
    ECAPA: "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
}


class FeatureExtractor:
    def __init__(self, encoder: str, layer: int, device: str, ecapa_dir: str | None = None):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import FetchConfig
        from transformers import AutoModel

        self.device, self.layer = device, layer
        m = AutoModel.from_pretrained(encoder, revision=REVISIONS.get(encoder))
        m.encoder.layers = m.encoder.layers[:layer]
        # stable-layer-norm encoders (XLS-R) normalise the last kept layer; the research features did not
        if hasattr(m.encoder, "layer_norm") and getattr(m.config, "do_stable_layer_norm", False):
            m.encoder.layer_norm = torch.nn.Identity()
        self.ssl_model = m.to(device).eval()
        self.ecapa_model = EncoderClassifier.from_hparams(ECAPA, savedir=ecapa_dir, run_opts={"device": device},
                                                          fetch_config=FetchConfig(revision=REVISIONS[ECAPA]))

    @torch.no_grad()
    def ssl(self, w: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(w, np.float32)).to(self.device)
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        h = self.ssl_model(x, output_hidden_states=True).hidden_states[self.layer]
        return torch.cat([h.mean(1), h.std(1)], 1).float().cpu().numpy()

    @torch.no_grad()
    def ecapa(self, w: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(w, np.float32)).to(self.device)
        e = self.ecapa_model.encode_batch(x).squeeze(1)
        return torch.nn.functional.normalize(e, dim=1).cpu().numpy()

    @staticmethod
    def prosody(w: np.ndarray) -> np.ndarray:
        import parselmouth

        out = []
        for x in w:
            snd = parselmouth.Sound(x.astype(np.float64), SR)
            f0 = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]
            v = f0[f0 > 0]
            st = 12 * np.log2(v / 100) if len(v) > 2 else np.zeros(3)
            inten = snd.to_intensity(minimum_pitch=60).values[0]
            inten = inten[np.isfinite(inten)]
            pk = 0
            if len(inten) > 3:
                thr = np.median(inten)
                pk = int(np.sum((inten[1:-1] > inten[:-2]) & (inten[1:-1] > inten[2:]) & (inten[1:-1] > thr)))
            out.append([st.mean(), st.std(), np.ptp(st), len(v) / max(1, len(f0)),
                        inten.std() if len(inten) else 0, pk / (len(x) / SR)])
        return np.nan_to_num(np.asarray(out, np.float32))
