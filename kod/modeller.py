"""EKG sınıflandırma için iki model.

CNN1D  : yerel şekilleri (QRS biçimi, ST/T dalgası) yakalar.
GRUNet : çift yönlü GRU; zaman içindeki sırayı ve ritmi hatırlar.

Girdi her iki model için de (batch, 12 derivasyon, 1000 örnek) boyutundadır (100 Hz x 10 sn).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1D(nn.Module):
    def __init__(self, n_classes=5, width=32, dropout=0.3, in_ch=12):
        super().__init__()
        chs = [width, width * 2, width * 4, width * 8]
        layers, c = [], in_ch
        for i, o in enumerate(chs):
            k = 15 if i == 0 else 7
            layers += [
                nn.Conv1d(c, o, k, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True),
                nn.Conv1d(o, o, 5, padding=2, bias=False), nn.BatchNorm1d(o), nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            ]
            c = o
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c * 2, n_classes)

    def forward(self, x):
        h = self.features(x)                       # (B, C, T')
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)  # global ortalama + maksimum havuzlama
        return self.fc(self.drop(h))


class GRUNet(nn.Module):
    def __init__(self, n_classes=5, hidden=128, layers=2, dropout=0.3, downsample=2, in_ch=12):
        super().__init__()
        self.ds = downsample
        self.hidden = hidden
        self.gru = nn.GRU(in_ch, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 4, n_classes)

    def forward(self, x):
        if self.ds > 1:
            x = F.avg_pool1d(x, self.ds)           # 1000 -> 500 adım (eğitimi hızlandırır)
        x = x.transpose(1, 2)                       # (B, T, 12)
        out, _ = self.gru(x)                        # (B, T, 2H)
        H = self.hidden
        h = torch.cat([out[:, -1, :H], out[:, 0, H:], out.mean(1)], 1)  # ileri son durum + geri son durum + ortalama
        return self.fc(self.drop(h))


def build_model(cfg):
    if cfg["model"] == "cnn":
        return CNN1D(n_classes=cfg.get("n_classes", 5), width=cfg["width"], dropout=cfg["dropout"])
    if cfg["model"] == "gru":
        return GRUNet(n_classes=cfg.get("n_classes", 5), hidden=cfg["hidden"], layers=cfg["layers"],
                      dropout=cfg["dropout"], downsample=cfg.get("downsample", 2))
    raise ValueError(cfg["model"])


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
