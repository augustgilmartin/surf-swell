"""SpecDA-Linear: a linear model that receives exactly SpecDA's inputs (the matched linear baseline).

"Matched" means it sees the same tensors as SpecDA, built by the same `prep_station` /
`batch_tensors` code, and is trained by the same loop, loss (Gaussian CRPS on top of frozen EMOS),
optimizer and epochs (`python -m src.models.specda --arch linear`):
  * NOAA's 25-bin log ensemble-mean and log spread spectrum at every lead, plus the EMOS mean and
    spread features (per lead: one shared linear map, the same weights at every lead);
  * all buoy innovations (9 steps x 6 bands) and their mask, through one linear map whose output
    is lead-specific (a rank-32 factorisation, so it has about as many weights as SpecDA);
  * the station (a learned bias per station, lead and band) and day of year (sin/cos, linear per lead);
  * a learned bias per lead and band, and the same error-persistence skip path as SpecDA.
Every output is a linear function of the inputs, and the output layers start at zero, so the
model starts exactly at EMOS like SpecDA.

What it still lacks compared with SpecDA: the CNN's nonlinearity across frequency, and the
transformer's input-dependent mixing across leads (here a lead only sees its own spectrum, never
the spectrum at other leads). The gap between the two models therefore measures nonlinearity and
cross-lead mixing together, not extra information.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpecDALinear(nn.Module):
    def __init__(self, n_freq, n_lead, n_band, n_inn, n_station, d=32, layers=1, use_inn=True, use_spec=True):
        super().__init__()
        self.use_inn, self.use_spec = use_inn, use_spec
        self.L, self.B = n_lead, n_band
        out = 2 * n_band
        self.lead_map = nn.Linear(2 * n_freq + 2 * n_band, out)          # same map at every lead
        self.inn_low = nn.Linear(2 * n_inn * n_band, d, bias=False)      # innovations -> rank-d code
        self.inn_lead = nn.Parameter(torch.zeros(n_lead, d, out))        # lead-specific read-out
        self.st_bias = nn.Embedding(n_station, n_lead * out)
        self.doy = nn.Linear(2, n_lead * out, bias=False)
        self.bias = nn.Parameter(torch.zeros(n_lead, out))
        self.skip = nn.Parameter(torch.zeros(n_lead, n_band, 2, 2))
        for m in (self.lead_map, self.doy):
            nn.init.zeros_(m.weight)
        nn.init.zeros_(self.lead_map.bias)
        nn.init.zeros_(self.st_bias.weight)

    def forward(self, spec, emos_feat, inn, inn_mask, sid, doy):
        Bn, L, _, Fq = spec.shape
        sp = spec.reshape(Bn, L, 2 * Fq) if self.use_spec else torch.zeros(Bn, L, 2 * Fq)
        out = self.lead_map(torch.cat([sp, emos_feat], -1)) + self.bias[None]
        out = out + self.st_bias(sid).reshape(Bn, L, -1)
        out = out + self.doy(torch.stack([doy.sin(), doy.cos()], -1)).reshape(Bn, L, -1)
        if self.use_inn:
            code = self.inn_low(torch.cat([inn.flatten(1), inn_mask.flatten(1)], -1))      # (Bn, d)
            out = out + torch.einsum("bd,ldo->blo", code, self.inn_lead)
            last = inn[:, -1]
            mean = (inn[:, :-1] * inn_mask[:, :-1]).sum(1) / inn_mask[:, :-1].sum(1).clamp(min=1)
            sk = torch.einsum("bnk,lnko->blno", torch.stack([last, mean], -1), self.skip)
            out = out + torch.cat([sk[..., 0], sk[..., 1]], -1)
        return out
