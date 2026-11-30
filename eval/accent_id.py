"""Accent classifier used only for measuring (Jzuluaga/accent-id-commonaccent_ecapa, MIT).

Know its limits before trusting a score. On real VCTK recordings with a known accent it was right for:
    English 92% (24 clips) · North American, counting "us" and "canada" together, 100% (24) · Indian 88% (8)
    Scottish 46% (24) · Irish 4% (24)   <- unusable; it has no South African label; Australian was not checked
It also gave one of the two Indian test speakers a low Indian score on their full recording, so only use
"heard as Indian" for speakers whose own recording it recognises. So: use it for British and American
only, and judge other accents by listening.

Only the weights are loaded: the model's YAML file, which can run code, is never used.

SpeechBrain is needed, but a normal install replaces the PyTorch build Spasht uses. Install it without
its dependencies, inside Spasht's environment:
    pip install --no-deps speechbrain==1.1.2 hyperpyyaml==1.2.3 ruamel-yaml==0.18.17 ruamel-yaml-clib==0.2.15 sentencepiece==0.2.3
"""
import ast

REPO, REVISION = "Jzuluaga/accent-id-commonaccent_ecapa", "14bebf44b7e7a34204d0acc2c897935945fb5c51"
# Spasht accent id -> the classifier labels that count as correct. Only accents it was shown to recognise.
TARGETS = {"uk": ("england",), "us": ("us", "canada")}


def _file(name: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name, revision=REVISION)


def read_labels(text: str) -> dict[int, str]:
    """'england' => 0 ... The file also holds a 'starting_index' setting, which is not a label."""
    labels = {}
    for line in text.splitlines():
        key, arrow, value = (part.strip() for part in line.partition("=>"))
        if arrow and value.isdigit() and "starting_index" not in key:
            labels[int(value)] = str(ast.literal_eval(key))
    return labels


class AccentID:
    def __init__(self):
        import torch
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN, Classifier
        from speechbrain.processing.features import InputNormalization
        self.features = Fbank(n_mels=80)
        self.normalise = InputNormalization(norm_type="sentence", std_norm=False)
        self.embed = ECAPA_TDNN(input_size=80, activation=torch.nn.LeakyReLU, channels=[1024] * 4 + [3072],
                                kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1], attention_channels=128,
                                lin_neurons=192)
        self.classify = Classifier(input_size=192, out_neurons=16)
        for module, name in ((self.embed, "embedding_model.ckpt"), (self.classify, "classifier.ckpt")):
            module.load_state_dict(torch.load(_file(name), map_location="cpu", weights_only=True))
            module.eval()
        with open(_file("accent_encoder.txt"), encoding="utf-8") as f:
            self.labels = read_labels(f.read())

    def __call__(self, path: str) -> dict[str, float]:
        """Audio file -> {accent: probability}."""
        import librosa
        import torch
        samples, _ = librosa.load(path, sr=16000)
        with torch.inference_mode():
            wav, length = torch.from_numpy(samples).float()[None], torch.ones(1)
            scores = self.classify(self.embed(self.normalise(self.features(wav), length), length)).squeeze()
            probs = torch.softmax(scores * 30, -1)
        return {name: float(probs[i]) for i, name in self.labels.items()}
