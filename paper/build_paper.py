"""Build the revised paper: copy the original .docx, rewrite Sections III-D, IV, V and VI with the
measured results in results/, add tables and figures, and write a new .docx (the original is untouched).

usage: python paper/build_paper.py ORIGINAL.docx OUT.docx
"""
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from docx_build import equation, figure, heading, para, rich, table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
COL_EMU = 3017520  # one column, ~3.3 in

src, out = Path(sys.argv[1]), Path(sys.argv[2])
work = Path(tempfile.mkdtemp())
zipfile.ZipFile(src).extractall(work)
doc_p = work / "word" / "document.xml"
x = doc_p.read_text(encoding="utf8")

b0 = x.index("<w:body>") + len("<w:body>")
spans = [(m.start() + b0, m.end() + b0) for m in
         re.finditer(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>", x[b0:], flags=re.S)]
blocks = [x[a:b] for a, b in spans]


def text(i):
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)", blocks[i]))


# sanity: we are editing the document we think we are
assert text(84) == "Implementation" and text(96) == "Results and Discussion"
assert text(118) == "Conclusion and Future Scope" and text(80) == "Dataset"
assert text(144).startswith("R. Ardila") and "Rabiner" in text(146)

new = {}  # block index -> replacement xml ("" deletes)


def sub_in(i, old, rep):
    assert blocks[i].count(old) == 1, (i, old)
    return blocks[i].replace(old, rep)


# ------------------------------------------------------------------ figures
rels_p = work / "word" / "_rels" / "document.xml.rels"
rels = rels_p.read_text(encoding="utf8")
figs = {}
for k, (name, rid) in enumerate([("fig_conditions", "rId101"), ("fig_window_length", "rId102"),
                                  ("fig_speaker", "rId103"), ("fig_ablation", "rId104"),
                                  ("fig_timelines", "rId105")]):
    shutil.copy(FIG / f"{name}.png", work / "word" / "media" / f"{name}.png")
    rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/'
                        f'officeDocument/2006/relationships/image" Target="media/{name}.png"/></Relationships>')
    w, h = Image.open(FIG / f"{name}.png").size
    figs[name] = (rid, 101 + k, name, COL_EMU, int(COL_EMU * h / w))
rels_p.write_text(rels, encoding="utf8")


def fig(name, caption, alt):
    rid, did, nm, cx, cy = figs[name]
    return figure(rid, did, nm, cx, cy, caption, alt)


# ------------------------------------------------------------------ abstract & front matter
new[4] = sub_in(4, "split into short overlapping windows.Pre-trained auto-encoder coupled with a simple classifier can "
                "predict the likelihood of windows being artificial.",
                "split into short overlapping windows. A pre-trained self-supervised speech encoder coupled with a simple "
                "classifier predicts the likelihood that each window is synthetic.")
new[4] = new[4].replace(
    "On a speaker-disjoint test set the system reaches 94.6% accuracy with a per-window latency of 142 ms.",
    "On speaker-disjoint test speech the detector reaches 99.06% accuracy and a 0.36% equal error rate on 2 s windows, "
    "keeps 98.46% accuracy on a synthesiser unseen in training, and obtains a 2.75% equal error rate on ASVspoof 2019 "
    "logical access; a window is processed in 90.8 ms on a laptop CPU. The evaluation also exposes open problems: "
    "accuracy falls to 80.8% at 5 dB signal-to-noise ratio, a zero-shot cloner held out of training is detected in only "
    "29% of windows, and genuine speech from an unseen domain raises false alarms.")
assert "99.06%" in new[4]

new[32] = sub_in(32, "Pretrained models are fine-tuned, and several models may be ensembled.",
                 "Pretrained self-supervised encoders serve as frozen feature extractors under a trained classification "
                 "head, and several models may be ensembled.")

# ------------------------------------------------------------------ Table II (hardware/software)
new[78] = table("Hardware and Software Components", ["Component", "Specification"], [
    ["Training and extraction", "Kaggle notebook: NVIDIA Tesla T4 GPU (16 GB), 4 vCPU host"],
    ["Local inference", "Apple M4 laptop (CPU and Metal GPU), macOS"],
    ["Audio hardware", "Microphone or headset for live demonstration; internet access for setup and model downloads"],
    ["Machine learning", "Python 3; PyTorch 2.x with torchaudio; Hugging Face transformers; SpeechBrain; librosa; "
                         "parselmouth (Praat); noisereduce; Silero VAD; NumPy; pandas; scikit-learn"],
    ["Speech synthesis", "edge-tts, MMS-TTS (VITS), Coqui XTTS-v2, gTTS"],
    ["Channel simulation", "ffmpeg (G.711 μ-law, G.722, Opus)"],
    ["Backend", "FastAPI with WebSocket streaming"],
    ["Frontend", "React / Next.js dashboard with WebSocket live updates"],
    ["Database", "PostgreSQL (users, embeddings, metadata, alerts, incident history)"],
    ["Deployment", "Docker; optional edge or local inference"],
], [1500, 3300])
new[79] = ""
new[77] = para("The components used are summarised in Table II. Training, feature extraction and the experiments ran on a "
               "cloud notebook with one GPU; latency was additionally measured on a laptop to check that the pipeline "
               "runs in real time without a GPU. Edge or local inference avoids transmitting raw audio, which improves "
               "privacy.")

# ------------------------------------------------------------------ Dataset (III-D)
new[81] = (
    para("The corpus combines genuine and synthetic speech in English, Hindi and Marathi. Genuine speech comes from FLEURS "
         "[20], whose official training, development and test partitions are speaker-disjoint; clips of 3 to 15 s are "
         "drawn from them (700, 160 and up to 400 per language). Synthetic speech is generated from the transcripts of "
         "the same partitions with four open-source systems: Microsoft Edge neural voices (edge-tts), the MMS-TTS VITS "
         "models [24], XTTS-v2 zero-shot voice cloning [25] conditioned on a genuine clip of the same partition (English "
         "and Hindi only, as XTTS-v2 does not support Marathi), and Google TTS (gTTS). gTTS is never used for training: it "
         "appears only in the test set, as an unseen generator (150 clips per language), and the English edge-tts test "
         "voices differ from the training voices.")
    + para("For speaker verification and the call simulations, the 40 speakers of LibriSpeech test-clean [26] act as "
           "registered users (796 utterances), and 240 XTTS-v2 clones of them are produced, each from a single enrolment "
           "utterance. The 40 speakers of LibriSpeech dev-clean (400 utterances) are used only to calibrate the "
           "speaker-verification thresholds. ASVspoof 2019 logical access [9] and the In-the-Wild collection [8] serve as "
           "external benchmarks and are not part of the main training data. In total, the corpus contains 9,262 clips "
           "(23.6 h), broken down in Table III.")
    + table("Corpus Composition", ["Partition", "Genuine clips (h)", "Synthetic clips (h)", "Generators"], [
        ["FLEURS train", "2,100 (5.88)", "2,056 (5.08)", "edge, MMS, XTTS"],
        ["FLEURS validation", "480 (1.28)", "478 (1.18)", "edge, MMS, XTTS"],
        ["FLEURS test", "1,137 (3.14)", "1,575 (4.11)", "edge, MMS, XTTS, gTTS"],
        ["LibriSpeech test-clean", "796 (1.64)", "240 (0.50)", "XTTS clones"],
        ["LibriSpeech dev-clean", "400 (0.79)", "—", "—"],
        ["Total", "4,913 (12.73)", "4,349 (10.86)", ""],
    ], [1350, 1150, 1150, 1150],
        "FLEURS partitions cover English, Hindi and Marathi; LibriSpeech is English. 58 Hindi XTTS-v2 clips failed "
        "during synthesis and were dropped."))
new[82] = para("Every recording is resampled to 16 kHz mono and loudness-normalised. Silence at the beginning and end is "
               "removed by VAD, which stops the classifier from using silence length as a shortcut [14]. To resemble real "
               "calls, the training audio is augmented with additive noise at different SNR levels, room reverberation, "
               "telephone codecs (G.711, G.722 and Opus) and simulated packet loss; AMR-NB was not available in the "
               "codec library used. The noise used at test time comes from a different source than the training noise.")
new[83] = para("The FLEURS partitions give 4,156 training, 958 validation and 2,712 test clips. Because the partitions are "
               "speaker-disjoint, no speaker appears in more than one of them. Generalisation to cloning methods not seen "
               "before is tested with the held-out gTTS generator and by leaving each training generator out in turn. For "
               "speaker verification, every registered speaker contributes M = 3 genuine enrolment utterances.")

# ------------------------------------------------------------------ IV Implementation
L = lambda n, t: f"{n}) {t}:"  # noqa: E731
new[85] = para(
    "The detection, speaker-verification and risk modules were implemented in Python and evaluated with a reproducible "
    "four-stage pipeline: (1) corpus preparation and speech synthesis, (2) feature extraction under every test condition, "
    "(3) preparation of the external benchmarks, and (4) training, calibration and evaluation. All four stages ran on "
    "Kaggle notebooks with an NVIDIA Tesla T4 GPU; CPU and on-device latency was also measured on an Apple M4 laptop "
    "(Table II). The implementation follows the modules of Fig. 1 in the steps below.")
new[86] = para("A client captures microphone audio, or replays a recorded call to simulate a phone line, and streams short "
               "PCM chunks over a WebSocket connection to a FastAPI service. Integration with a telecom network is outside "
               "the scope of the prototype. For the experiments in Section V, a stream simulator replays each test "
               "utterance or simulated call through the same windowing code, so every reported score is produced by the "
               "streaming path.", lead=L(1, "Audio capture and streaming"))
new[87] = para("Incoming chunks are held in an in-memory ring buffer. Each chunk is resampled to 16 kHz mono and "
               "loudness-normalised to −23 dBFS; stationary noise is attenuated by spectral gating (noisereduce, reduction "
               "strength 0.6), and the Silero voice activity detector trims non-speech at the start and end. The service "
               "then emits overlapping windows of L = 2 s every H = 0.5 s, as illustrated in Fig. 2.",
               lead=L(2, "Preprocessing service"))
new[90] = (
    para("Synthetic speech is generated from the FLEURS transcripts of each partition (Section III-D). The generator "
         "shares are 40%, 30% and 30% (edge-tts, MMS-TTS, XTTS-v2) for English and Hindi, and 55% and 45% (edge-tts, "
         "MMS-TTS) for Marathi. XTTS-v2 runs on the GPU in a separate environment because of its pinned dependencies. "
         "gTTS is generated for the test partition only.", lead=L(3, "Synthetic speech generation"))
    + para("Each training clip is used twice: once clean and once with a random distortion. The distortion is one of: "
           "additive noise (white, pink, brown or synthetic babble at 5 to 20 dB SNR); reverberation with a synthetic "
           "exponentially decaying impulse response (RT60 of 0.2 to 0.7 s); a telephone codec applied with ffmpeg (G.711 "
           "μ-law at 8 kHz, G.722, or Opus at 12 kb/s, with 3% random packet loss in one third of the cases); or a codec "
           "followed by noise at 10 to 25 dB SNR. At test time, noise is taken from the ESC-50 environmental-sound "
           "collection [27], so the test noise types are never seen in training.", lead=L(4, "Channel augmentation"))
    + para("Each window is passed through a frozen XLS-R 300M encoder [23], run in half precision on the GPU. The hidden "
           "states of every transformer layer are mean- and standard-deviation-pooled over time, giving a "
           "2048-dimensional vector per layer. Two baselines are extracted the same way: wav2vec 2.0 base [12] (1536 "
           "dimensions per layer), and a 170-dimensional handcrafted vector holding the means and deviations of 20 MFCCs "
           "[21] and their deltas, 40 log-Mel bands and five spectral descriptors. Six prosodic statistics are computed "
           "with Praat through parselmouth [22]: pitch mean, deviation and range in semitones, voiced fraction, intensity "
           "deviation and a syllable-rate proxy. A 192-dimensional ECAPA-TDNN speaker embedding [16] is extracted with "
           "SpeechBrain. Four random windows are drawn from every training clip. Evaluation uses windows at a 1 s hop, at "
           "most eight per clip, giving 17,497 clean test windows (7,275 genuine and 10,222 synthetic).",
           lead=L(5, "Feature extraction"))
    + para("The classifier is a logistic-regression head on standardised features. It is trained full-batch with Adam "
           "(learning rate 0.01, 300 epochs) and a class-balanced binary cross-entropy loss. The encoder layer and the "
           "weight decay (10^{−4}, 10^{−3} or 10^{−2}) are chosen by validation EER over every layer of both encoders; "
           "the search selected XLS-R layer 6 with weight decay 10^{−2}. For comparison, a one-hidden-layer MLP head "
           "(256 units, dropout 0.2) is trained on the same features.", lead=L(6, "Detector head and layer selection"))
    + para("The temperature τ of (1) is fitted by minimising the negative log-likelihood of the validation windows, "
           "which gives τ = 0.794. The smoothing factor λ of (2) is chosen from {0.1, 0.2, …, 0.8, 1.0} by the window "
           "error rate on validation streams, which gives λ = 0.1. The clip-level decision is the smoothed probability "
           "after the clip's last window.", lead=L(7, "Calibration and aggregation"))
    + para("The reference embedding of a registered speaker is the normalised mean of M = 3 enrolment utterances. "
           "During a call, the running mean of S_{k} over the windows received so far is mapped to r_{spk} by (4). The "
           "thresholds are set on LibriSpeech dev-clean, whose speakers do not overlap the evaluation speakers: "
           "θ_{lo} = 0.354 is the 99th percentile of non-target 2 s window similarities, and θ_{hi} = 0.562 is the 10th "
           "percentile of target similarities. The prosodic reference mean and covariance are estimated on genuine "
           "training windows, and δ = d_{95}/ln 2 = 5.38, where d_{95} is the 95th percentile of the Mahalanobis "
           "distance of genuine validation windows; 95% of genuine windows therefore score r_{pro} ≤ 0.5. The context "
           "score adds 0.35 for an unregistered caller; 0.25, 0.8 or 1.0 for a request for information, an OTP or money; "
           "and 0.3 for high urgency, clipped to 1. The weights are w_{s} = 0.45, w_{v} = 0.30, w_{p} = 0.10 and "
           "w_{c} = 0.15, with the thresholds of Table I and β = 10. All of these values are read from a configuration "
           "file, so an administrator can change the sensitivity without amending code. For each hop, the engine "
           "outputs a risk score, a risk level and a suggested action.", lead=L(8, "Speaker verification and risk engine"))
)
new[91] = new[92] = ""
new[93] = para("User records, voice-profile embeddings, call data and alert or incident records are stored in a "
               "PostgreSQL database. Raw call audio is not persisted: once a window has been analysed, its buffer is "
               "released, and only embeddings and call metadata are kept. Enrolment requires explicit consent from the "
               "registered person, and a voice profile can be deleted on request.", lead=L(9, "Persistence and privacy"))
new[94] = para("A React / Next.js dashboard receives real-time updates over WebSocket: the risk score, the risk level, "
               "the history of window scores, suggested mitigations and the incident log.", lead=L(10, "Dashboard"))
new[95] = para("Services are packaged with Docker. Inference can also run locally or at the edge, which minimises the "
               "flow of audio data.", lead=L(11, "Deployment"))

# ------------------------------------------------------------------ V Results and Discussion
R = []
R.append(para(
    "This section reports measured results of the implementation described in Section IV. All numbers come from one run "
    "of the pipeline with fixed random seeds. Window-level figures refer to 2 s windows, and clip-level figures to the "
    "smoothed decision at the end of each clip. Section V-A gives the set-up; V-B to V-F evaluate the synthetic-speech "
    "detector; V-G compares it with published systems on public benchmarks; V-H and V-I evaluate speaker verification "
    "and the complete risk engine; V-J reports latency; and V-K discusses the findings."))

R.append(heading("Experimental Setup and Metrics", 2))
R.append(para(
    "The detector is trained on the FLEURS training partition (clean and augmented), every hyper-parameter is chosen "
    "on the validation partition, and the test partition is used once. The test conditions are: clean speech in each "
    "language; ESC-50 noise at SNRs of 20, 10 and 5 dB; reverberation; the G.711, G.722 and Opus codecs; Opus with 5% "
    "packet loss; and G.711 combined with 10 dB noise. Degraded conditions are applied to a stratified subset of 840 "
    "test clips (5,386 clean windows). Generalisation is tested with the unseen gTTS generator and by leaving each "
    "training generator out in turn.", lead="Experimental setup."))
R.append(para("Synthetic speech is the positive class. Accuracy, precision, recall, F1 score and the EER are reported:",
              lead="Evaluation metrics."))
R.append(equation("Accuracy = (TP + TN) / (TP + TN + FP + FN)", 8))
R.append(equation("Precision = TP / (TP + FP)", 9))
R.append(equation("F1 = 2 · Precision · Recall / (Precision + Recall)", 10))
R.append(para(
    "where TP, TN, FP and FN denote the counts of true positives, true negatives, false positives and false negatives; "
    "recall is TP / (TP + FN), and the false-positive rate (FPR) is FP / (FP + TN). These are measured at the fixed "
    "operating point p_{k} ≥ 0.5 of the calibrated detector. The EER is threshold-free: it is the error rate at the "
    "threshold θ_{EER} where the miss rate equals the false-alarm rate:"))
R.append(equation("P_{miss}(θ_{EER}) = P_{fa}(θ_{EER})", 11))
R.append(para(
    "On ASVspoof 2019 LA, the minimum tandem detection cost function (min t-DCF) is computed with the 2019 formulation "
    "and the official ASV scores. Calibration is measured by the expected calibration error (ECE, 15 bins). Speaker "
    "verification uses the spoofing-aware metrics of SASV 2022 [17]: SV-EER (targets against zero-effort impostors), "
    "SPF-EER (targets against spoofed trials) and SASV-EER (targets against both). Streaming performance is assessed "
    "with the real-time factor (RTF), defined as processing time divided by audio duration; for live use it has to "
    "remain under one:"))
R.append(equation("RTF = t_{proc} / t_{audio}", 12))
R.append(para(
    "Because a new window arrives every hop, t_{audio} = H = 0.5 s. Time to alert is also reported. It is approximately "
    "L + t_{proc}, since the first score needs one full window of speech. A call raises an alert when any of its windows "
    "reaches the High or Critical level."))

R.append(heading("Front-End Selection", 2))
R.append(para(
    "Table IV compares the three front-ends with the same head and training data. The layer search showed that "
    "intermediate XLS-R layers carry the most evidence of synthesis: layers 5 to 10 reach validation EERs below 1% "
    "(0.41% for layer 6), whereas the final layer 24 reaches 2.45%. For wav2vec 2.0 base, the best layer is the third "
    "(3.69%). Compared with the handcrafted and wav2vec 2.0 front-ends, XLS-R layer 6 reduces the clean test EER from "
    "11.68% and 4.42% to 0.35%, and the mean EER over the nine degraded conditions from 22.04% and 12.90% to 5.17%. The "
    "MLP head brings no gain over the linear head (0.45% against 0.35% EER), so the linear head is kept."))
R.append(table("Front-End Comparison", ["Front-end", "Val. EER", "Test EER", "Acc.", "Clip acc.", "Degr. EER"], [
    ["Handcrafted (MFCC, spectral)", "12.81", "11.68", "87.31", "86.95", "22.04"],
    ["wav2vec 2.0 base, layer 3", "3.76", "4.42", "95.43", "96.09", "12.90"],
    ["XLS-R 300M, layer 6 (proposed)", "0.38", "0.35", "99.07", "99.56", "5.17"],
    ["XLS-R 300M, layer 6, MLP head", "0.40", "0.45", "98.78", "99.37", "5.17"],
], [1560, 640, 640, 640, 640, 680],
    "Values in %. Feature dimensions are 170, 1536 and 2048. Test metrics are on the 17,497 clean test windows; Degr. EER is the mean window EER over the nine "
    "degraded conditions of Table VI. Heads are trained independently of the main run, so values can differ from "
    "Table V by 0.01 points."))

R.append(heading("Detection on Clean Speech", 2))
R.append(para(
    "Table V reports the proposed detector per language. Over all 17,497 clean test windows it misses only 4 of 10,222 "
    "synthetic windows but flags 160 of 7,275 genuine ones, so nearly all errors are false positives; the area under "
    "the ROC curve is 99.99% and the F1 score 99.20% (98.61%, 98.98% and 99.95% for English, Hindi and Marathi, and 97.50% for gTTS). English has the highest FPR (4.07%). Marathi, whose test set contains no XTTS-v2 clones, "
    "is almost error-free. At clip level, 12 of 1,137 genuine clips are flagged and no synthetic clip is missed (99.56% "
    "accuracy). Window recall is 100% for edge-tts, MMS-TTS and gTTS, and 99.70% for XTTS-v2; the English edge-tts "
    "voices that were not used in training are also detected in 100% of 936 windows. The unseen gTTS generator is "
    "detected as reliably as the seen ones (0.32% EER), so its lower precision comes only from the fixed number of false "
    "positives on genuine speech."))
R.append(table("Detection on Clean Test Speech",
               ["Test set", "Acc.", "Prec.", "Recall", "EER", "FPR", "Clip acc."], [
                   ["English", "98.33", "97.29", "99.97", "0.38", "4.07", "99.16"],
                   ["Hindi", "98.78", "98.06", "99.90", "0.55", "2.82", "99.51"],
                   ["Marathi", "99.94", "99.89", "100.00", "0.02", "0.14", "100.00"],
                   ["All languages", "99.06", "98.46", "99.96", "0.36", "2.20", "99.56"],
                   ["Unseen gTTS", "98.46", "95.13", "100.00", "0.32", "2.20", "—"],
               ], [1100, 600, 600, 680, 560, 560, 680],
               "Window-level metrics in % on 2 s windows; clip accuracy uses the smoothed decision at the end of each clip. "
               "The gTTS row scores gTTS windows against all genuine test windows."))

R.append(heading("Robustness to Channel Degradation", 2))
R.append(para(
    "Table VI and Fig. 3 show the detector under degraded conditions, with and without training augmentation. Telephone "
    "codecs barely affect it: G.711, G.722 and Opus keep the EER below 1%, and Opus with 5% packet loss gives 1.19%. "
    "Additive noise is the main weakness. With augmentation, the EER rises from 0.37% on the clean subset to 3.89%, "
    "7.83% and 11.12% at 20, 10 and 5 dB SNR, and accuracy falls to 80.80% at 5 dB. Precision stays above 98%, so "
    "almost every error under noise is a missed synthetic window (recall 67.37% at 5 dB). In a call, noise therefore "
    "hides attacks rather than raising false alarms. Augmentation roughly halves the EER under noise (15.90% to 7.83% "
    "at 10 dB) and cuts it threefold under reverberation (26.39% to 8.84%), although the ESC-50 noise types never "
    "occur in training. On the clean subset, the model trained without augmentation is marginally better (0.35% "
    "against 0.37%), so robustness costs almost nothing in the clean case."))
R.append(table("Detection Under Degraded Conditions",
               ["Condition", "Acc.", "Recall", "EER", "Clip acc.", "EER no aug.", "Acc. no aug."], [
                   ["Clean subset", "99.03", "99.97", "0.37", "—", "0.35", "99.41"],
                   ["Noise 20 dB", "94.55", "91.56", "3.89", "96.31", "7.85", "80.23"],
                   ["Noise 10 dB", "87.70", "79.13", "7.83", "88.69", "15.90", "66.88"],
                   ["Noise 5 dB", "80.80", "67.37", "11.12", "82.50", "21.31", "57.65"],
                   ["Reverberation", "90.87", "89.92", "8.84", "92.98", "26.39", "59.53"],
                   ["G.711", "98.77", "99.87", "0.71", "98.81", "0.93", "99.11"],
                   ["G.722", "98.55", "99.94", "0.49", "99.17", "0.63", "98.83"],
                   ["Opus 12 kb/s", "98.16", "99.87", "0.95", "99.05", "1.30", "96.53"],
                   ["Opus + 5% loss", "98.62", "99.61", "1.19", "99.52", "2.17", "97.74"],
                   ["G.711 + noise 10 dB", "86.22", "78.43", "11.21", "87.98", "20.55", "60.42"],
               ], [1280, 580, 600, 560, 600, 580, 600],
               "Window-level metrics in % on 840 test clips. Noise is ESC-50 environmental sound, unseen in training. "
               "The last two columns are for the same model trained without augmentation. Precision, not shown, ranges from 93.89% (reverberation) to 99.19% (noise 10 dB)."))
R.append(fig("fig_conditions", "Window-level EER under each test condition, with and without training augmentation.",
             "Horizontal bar chart of EER per condition; augmentation roughly halves EER under noise and reverberation."))

R.append(heading("Generalisation to Unseen Generators", 2))
R.append(para(
    "The gTTS result above shows that a conventional TTS system absent from training is detected without loss. To test "
    "this more strictly, each training generator was removed from the training data in turn and the detector was "
    "evaluated on that generator (Table VII). Removing edge-tts or MMS-TTS costs little: EERs of 0.63% and 1.91%, with "
    "recall of at least 99.43%. Removing XTTS-v2 is a different matter. Its EER rises from 0.73% to 18.57%, and at the "
    "fixed operating point only 29.07% of its windows are detected. A detector trained only on conventional TTS does "
    "not transfer to zero-shot voice cloning, the very attack this system targets. Cloning systems must therefore be "
    "represented in training, and new cloners have to be added as they appear."))
R.append(table("Leave-One-Generator-Out Evaluation",
               ["Generator", "EER held out", "Recall held out", "EER in training", "Recall in training"], [
                   ["edge-tts", "0.63", "100.00", "0.10", "100.00"],
                   ["MMS-TTS", "1.91", "99.43", "0.15", "100.00"],
                   ["XTTS-v2 (cloning)", "18.57", "29.07", "0.73", "99.70"],
               ], [1300, 860, 900, 860, 900],
               "Window-level metrics in %, on the generator's test windows against all genuine test windows."))

R.append(heading("Calibration, Smoothing and Window Length", 2))
R.append(para(
    "The fitted temperature τ = 0.794 is below one: the head was slightly under-confident, so scaling the logits up "
    "improves calibration. ECE falls from 1.39% to 1.10% and the negative log-likelihood from 0.0242 to 0.0223, with "
    "the Brier score unchanged at 0.0066. On validation streams, exponential smoothing lowers the window error rate "
    "from 1.06% without smoothing (λ = 1) to 0.60% at λ = 0.1, and the share of streams that are never classified "
    "correctly from 1.77% to 0.52%. In every case the decision is stable 2.0 s into the stream."))
R.append(para(
    "Fig. 4 shows the effect of the window length L. For this experiment, heads are trained on half of the training "
    "clips, so absolute values differ from Table V. The window EER falls from 2.12% at L = 1 s to 0.69%, 0.23% and "
    "0.17% at 2, 3 and 4 s, and the clip EER from 1.42% to 0.35%, 0.24% and 0.00%. Processing time grows roughly "
    "linearly with L (50.8, 90.8, 130.2 and 169.7 ms on the laptop CPU). Every extra second of window also delays the "
    "first decision by one second, and L = 2 s balances the two."))
R.append(fig("fig_window_length", "Effect of window length L: EER at window and clip level (left) and processing time "
             "per window on three devices (right).",
             "Two line charts: EER falls with window length; processing time rises linearly with window length."))

R.append(heading("Comparison with Published Methods", 2))
R.append(para(
    "To compare with published countermeasures, the same front-end and head were trained on the ASVspoof 2019 LA "
    "training partition and evaluated on the 71,237 LA evaluation utterances (Table VIII). The result is an EER of "
    "2.75% and a min t-DCF of 0.0754. This is better than the re-evaluated RawNet2 (3.15%, 0.078) but behind AASIST "
    "(0.83%, 0.0275), which is trained end to end. Per attack, the EER is below 0.5% for nine of the 13 attacks; the "
    "errors are concentrated in A10 (9.85%), A15 (2.92%), A12 (1.47%) and A11 (1.36%). The cross-dataset results "
    "confirm the generalisation gap reported in [8]. Trained on LA, the detector has an In-the-Wild EER of 29.51% over "
    "31,779 clips, compared with 37.82% for RawNet2. Trained on our multilingual corpus, it reaches 20.28%, and 19.70% "
    "when the LA training data are added, but the corpus-trained model has an EER of only 19.73% on LA itself. None of "
    "the training sets covers the others."))
R.append(table("Performance Comparison with Published Methods",
               ["Method", "LA 2019 EER (%)", "min t-DCF", "In-the-Wild EER (%)"], [
                   ["RawNet2 [6]", "—", "0.1175", "—"],
                   ["RawNet2, re-evaluated [8]", "3.15", "0.078", "37.82"],
                   ["AASIST [7]", "0.83", "0.0275", "—"],
                   ["AASIST-L [7]", "0.99", "0.0309", "—"],
                   ["Proposed, trained on LA", "2.75", "0.0754", "29.51"],
                   ["Proposed, trained on our corpus", "19.73", "0.5776", "20.28"],
                   ["Proposed, our corpus + LA", "—", "—", "19.70"],
               ], [1860, 980, 920, 1040],
               "LA 2019: ASVspoof 2019 logical-access evaluation set. Values for existing methods are as published; "
               "\"—\" means not reported or not evaluated. They come from different training protocols and are not "
               "strictly comparable. For RawNet2 [6], the best single system is shown."))

R.append(heading("Speaker Verification and Spoofing-Aware Fusion", 2))
R.append(para(
    "The trials use the 40 LibriSpeech test-clean speakers: 676 target, 26,364 non-target and 240 spoof trials (Table "
    "IX). ECAPA-TDNN alone separates speakers well, with an SV-EER of 0.35% (0.52% on single 2 s windows). The clones, "
    "however, are close to their targets (Fig. 5). Their mean cosine similarity to the enrolled reference is 0.567, "
    "against 0.787 for genuine target speech and 0.12 for other speakers, and 94.58% of them are accepted at the SV-EER "
    "threshold (SPF-EER 12.11%). Speaker verification alone therefore cannot stop a clone, which is why it is combined "
    "with synthetic-speech detection. Multiplying the ECAPA score by (1 − p) lowers the SPF-EER to 1.72%, and the fusion "
    "of (6) lowers it to 2.43%, but both raise the SV-EER, to 10.11% and 14.02%."))
R.append(para(
    "The cause is a domain shift. LibriSpeech is read English audiobook speech, unlike anything in the training corpus, "
    "and on it the detector flags 26.16% of genuine windows (specificity 73.84%), against an FPR of 2.20% on FLEURS. It "
    "still catches every clone window (window EER 3.92%). Because the pooled SASV-EER is dominated by the 26,364 "
    "zero-effort trials, ECAPA alone has the lowest SASV-EER (0.72%). The fused scores are far better on the spoof "
    "trials, which are the ones that matter for this application."))
R.append(table("Speaker Verification and Spoofing-Aware Evaluation", ["Score", "SV-EER", "SPF-EER", "SASV-EER"], [
    ["ECAPA-TDNN only", "0.35", "12.11", "0.72"],
    ["Detector only", "—", "2.51", "—"],
    ["ECAPA × (1 − p)", "10.11", "1.72", "10.34"],
    ["Risk fusion, (6) with w_{s}, w_{v}", "14.02", "2.43", "14.03"],
], [2100, 900, 900, 900], "Values in %, LibriSpeech test-clean, 40 speakers, M = 3 enrolment utterances."))
R.append(fig("fig_speaker", "Distribution of ECAPA-TDNN cosine similarity to the enrolled reference for other speakers, "
             "genuine target speech and XTTS-v2 clones, with the thresholds θlo and θhi.",
             "Histogram: clones sit between impostors and genuine targets, mostly between the two thresholds."))

R.append(heading("End-to-End Risk Engine", 2))
R.append(para(
    "The complete pipeline was run on 560 simulated calls. The genuine calls are: G1, a registered speaker making an "
    "information request (80 calls); G2, a registered speaker making an urgent money request (80); G3, an unregistered "
    "genuine caller (40); and G4, genuine Hindi or Marathi speech (100). The attack calls are: A1, a clone of a "
    "registered speaker urgently requesting money or an OTP (80); A2, a clone making a benign request (40); A3, an "
    "unknown synthetic voice requesting an OTP (40); and A4, synthetic Hindi or Marathi speech requesting money (100). "
    "LibriSpeech calls concatenate three utterances not used for enrolment, and FLEURS calls use one clip. Each call is "
    "streamed in 0.5 s hops through the four configurations of the ablation in Table X and Fig. 6."))
R.append(para(
    "Every configuration alerts on all 300 attack calls, with a median time to alert of 2.0 s, i.e. on the first "
    "window. The configurations differ in how they treat genuine callers. The per-window detector (i) alerts on 55.91% "
    "of benign genuine calls; nearly all of these are LibriSpeech calls affected by the domain shift of Section V-H, "
    "while only 6% of the in-domain Hindi and Marathi genuine calls raise an alert. Temporal smoothing (ii) halves the "
    "benign false alarms to 27.27% and reduces in-domain false alarms to 1%. Adding speaker verification and prosody "
    "(iii) lowers them further to 20.91%, as the registered speaker's match counteracts detector errors, but some clone "
    "calls now peak at High instead of Critical (89.23% reach Critical). Adding context (iv) restores Critical on 93.85% "
    "of attacks and sends 81.25% of genuine urgent money requests to secondary verification, as the context engine "
    "intends. The cost is slightly more benign false alarms (23.18%), mostly from unregistered genuine callers, whose "
    "context score lowers the thresholds. Fig. 7 shows a genuine call and an attack call of this kind.", lead=""))
R.append(para(
    "Over a G.711 channel, configurations (i) to (iv) give benign false-alarm rates of 54.55%, 20.00%, 27.27% and "
    "29.55%, and no in-domain false alarms from (ii) onwards; the full system still alerts on every attack and prompts "
    "verification on 91.25% of risky genuine requests. Contrary to our initial expectation, the full system does not "
    "have the lowest false-alarm rate. Its advantage lies in escalating attacks and risky requests, while the benign "
    "false-alarm rate is set by the detector's specificity on out-of-domain speech."))
R.append(table("Risk-Engine Ablation on Simulated Calls",
               ["Configuration", "Attacks alerted", "Attacks Critical", "Benign genuine FA", "Risky genuine verified",
                "Hi/Mr genuine FA"], [
                   ["(i) detector, per window", "100", "100", "55.91", "98.75", "6.0"],
                   ["(ii) + smoothing", "100", "100", "27.27", "53.75", "1.0"],
                   ["(iii) + speaker, prosody", "100", "89.23", "20.91", "27.50", "1.0"],
                   ["(iv) + context (full)", "100", "93.85", "23.18", "81.25", "1.0"],
               ], [1300, 680, 680, 700, 720, 720],
               "Percentage of calls, clean channel. An alert is any window at High or Critical. FA: false alarm. Benign "
               "genuine calls are G1, G3 and G4 (220 calls); risky genuine calls are G2 (80); attacks are A1 to A4 (300)."))
R.append(fig("fig_ablation", "Risk-engine ablation: attacks alerted, benign genuine calls alerted and genuine risky "
             "requests sent to verification, for configurations (i) to (iv).",
             "Grouped bar chart of call-level rates per configuration."))
R.append(fig("fig_timelines", "Risk score and smoothed detector probability over time for a genuine registered caller "
             "(top) and a clone of the same speaker (bottom), both urgently requesting money. Dotted lines show the "
             "level thresholds after the context adjustment of (7).",
             "Two time series: the genuine call stays near the High threshold; the clone stays in Critical."))

R.append(heading("Latency", 2))
R.append(para(
    "A new window is produced every H = 0.5 s, so the pipeline is real-time when one window takes less than 500 ms "
    "(RTF < 1). Table XI gives the per-window processing time. On the laptop CPU, a window takes 90.83 ms (RTF 0.18): "
    "60.80 ms for the XLS-R encoder truncated after layer 6, 16.88 ms for ECAPA-TDNN and 11.49 ms for preprocessing. "
    "On the laptop GPU, the total falls to 46.49 ms. On the T4, the encoder needs only 10.65 ms, but the total of "
    "95.30 ms is dominated by preprocessing (61.85 ms) on the notebook's slower host CPU. The notebook CPU alone is not "
    "real-time (796.78 ms, RTF 1.59). Truncating the encoder at the selected layer removes 18 of its 24 transformer "
    "layers from the computation. The first decision is available about L + t_{proc} ≈ 2.09 s after speech starts, "
    "consistent with the median time to alert of 2.0 s in Section V-I."))
R.append(table("Processing Time per 2 s Window",
               ["Device", "Encoder (ms)", "Total mean (ms)", "Total p95 (ms)", "RTF"], [
                   ["Apple M4, CPU", "60.80", "90.83", "92.25", "0.18"],
                   ["Apple M4, GPU (MPS)", "21.81", "46.49", "47.28", "0.09"],
                   ["NVIDIA T4 (Kaggle)", "10.65", "95.30", "98.61", "0.19"],
                   ["Kaggle CPU (4 vCPU)", "529.06", "796.78", "826.19", "1.59"],
               ], [1500, 800, 880, 860, 760],
               "Total includes preprocessing, prosody, encoder, head, ECAPA-TDNN and fusion; 50 (M4) or 100 (Kaggle) "
               "repetitions. RTF is the total divided by the hop H = 0.5 s."))

R.append(heading("Discussion", 2))
R.append(para(
    "Several design decisions were motivated by the weaknesses of existing methods, and the experiments measure their "
    "effect. VAD trimming removes the silence cue [14]. Channel augmentation halves the EER under unseen noise and cuts "
    "it threefold under reverberation (Table VI), at almost no cost on clean speech. Temporal smoothing (2) lowers the "
    "window error and halves the false alarms on simulated calls, without delaying any attack alert. Speaker "
    "verification adds identity evidence in the spirit of spoofing-aware verification [17], [18], but the clone "
    "experiment shows that it must not be used on its own: 94.58% of clones pass it. Call context does not depend on "
    "the quality of the clone, and in the full system it escalates 81.25% of risky genuine requests to a verification "
    "step.", lead="Design rationale."))
R.append(para(
    "A longer window L gives the classifier more evidence but delays the first alert (Fig. 4), whereas a shorter window "
    "or a larger smoothing factor λ reacts faster but is noisier; L, H and λ are therefore configurable. The results "
    "expose four limitations. First, specificity depends on the domain: the detector is accurate on FLEURS speech "
    "(FPR 2.20%) but flags 26% of LibriSpeech windows, which drives most false alarms in the call simulations, so "
    "genuine speech from the deployment channel must be added to training. Second, a cloner left out of training is "
    "largely missed (29.07% recall for XTTS-v2), so the generator pool must be kept up to date. Third, strong noise "
    "hides attacks (67.37% recall at 5 dB). Fourth, the evaluation uses 23.6 h of simulated calls with simulated "
    "channels, without AMR-NB and without live telecom traffic, and each number comes from a single run.",
    lead="Trade-offs and limitations."))

new[97] = "".join(R)
for i in range(98, 118):
    new[i] = ""

# ------------------------------------------------------------------ VI Conclusion
new[119] = para(
    "This paper has described a real-time voice security layer that protects against voice cloning impersonation. The "
    "system detects synthetic speech in streaming audio, verifies the caller against a registered trusted person, and "
    "fuses these signals with prosody and call context into a 0–100 risk score. This score drives a four-level warning "
    "and a recommended action, and only embeddings and metadata are retained. With a frozen XLS-R encoder and a linear "
    "head, the detector reaches 99.06% accuracy and 0.36% EER on speaker-disjoint English, Hindi and Marathi test "
    "speech, detects an unseen synthesiser at 0.32% EER, and obtains 2.75% EER and a min t-DCF of 0.0754 on ASVspoof "
    "2019 LA. Channel augmentation halves the EER under unseen noise. On 560 simulated calls, the full risk engine "
    "alerted on every attack within 2 s and sent 81.25% of risky genuine requests to secondary verification, while "
    "processing a window in 90.8 ms on a laptop CPU.")
new[120] = para(
    "The work also has some limitations. First, the prototype is not connected to a telecommunications network, and "
    "the calls and channels in the evaluation are simulated. Second, it supports only English, Hindi and Marathi, "
    "with a corpus of 23.6 h. Third, the detector misses most clones from a cloning system left out of training, and "
    "its false-alarm rate rises on genuine speech from an unseen domain. Finally, it has not been tested against "
    "adversarial inputs crafted to evade detection.")
new[121] = para(
    "Future work will add genuine speech from real telephone channels and more cloning systems to training, extend the "
    "datasets to more Indian languages and accents, improve robustness to strong noise, move inference onto edge "
    "devices, integrate with SIP and telephony platforms, localise partially cloned speech, improve adversarial "
    "robustness, add explainable alerts, and explore federated or on-device learning for stronger privacy.")

# ------------------------------------------------------------------ references
new[144] = sub_in(144, 'R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," in Proc. 12th Lang. '
                  'Resour. Eval. Conf. (LREC), Marseille, France, 2020, pp. 4218-4222.',
                  'A. Conneau et al., "FLEURS: Few-shot learning evaluation of universal representations of speech," in '
                  'Proc. IEEE Spoken Lang. Technol. Workshop (SLT), Doha, Qatar, 2023, pp. 798-805.')
last = blocks[146]
sect = re.search(r"<w:sectPr .*?</w:sectPr>", last, flags=re.S).group(0)
ref_tpl = last.replace(sect, "")
body_txt = "L. R. Rabiner and R. W. Schafer, Theory and Applications of Digital Speech Processing. Upper Saddle River, NJ, USA: Pearson, 2010."
assert body_txt in ref_tpl
added = [
    'A. Babu et al., "XLS-R: Self-supervised cross-lingual speech representation learning at scale," in Proc. '
    'Interspeech, Incheon, Korea, 2022, pp. 2278-2282.',
    'V. Pratap et al., "Scaling speech technology to 1,000+ languages," J. Mach. Learn. Res., vol. 25, no. 97, '
    'pp. 1-52, 2024.',
    'E. Casanova et al., "XTTS: A massively multilingual zero-shot text-to-speech model," in Proc. Interspeech, '
    'Kos, Greece, 2024, pp. 4978-4982.',
    'V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, "LibriSpeech: An ASR corpus based on public domain audio '
    'books," in Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP), Brisbane, Australia, 2015, '
    'pp. 5206-5210.',
    'K. J. Piczak, "ESC: Dataset for environmental sound classification," in Proc. 23rd ACM Int. Conf. Multimedia, '
    'Brisbane, Australia, 2015, pp. 1015-1018.',
]
from xml.sax.saxutils import escape  # noqa: E402
refs = [ref_tpl] + [ref_tpl.replace(body_txt, escape(t)) for t in added]
refs[-1] = refs[-1].replace("</w:pPr>", sect + "</w:pPr>", 1)
new[146] = "".join(refs)

# ------------------------------------------------------------------ assemble
parts, pos = [], 0
for i, (a, b) in enumerate(spans):
    parts.append(x[pos:a])
    parts.append(new.get(i, blocks[i]))
    pos = b
parts.append(x[pos:])
doc_p.write_text("".join(parts), encoding="utf8")

out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
    names = zin.namelist()
    for n in names:
        zout.write(work / n, n)
    for name in figs:
        zout.write(work / "word" / "media" / f"{name}.png", f"word/media/{name}.png")
print("wrote", out)
