"""Generative heads on the team's one-layer SpecDA backbone."""
import torch
from torch import nn

from src.models.f7_generator import CondLayerNorm, afcrps
from src.models.specda import SpecDA


class GenerativeSpecDA(SpecDA):
    """Predict six band heights in standardized, station-specific EMOS coordinates."""

    def __init__(self, n_freq, n_lead, n_band, n_inn, n_station, head):
        width = 32
        super().__init__(n_freq, n_lead, n_band, n_inn, n_station, d=width, layers=1)
        self.head = head
        self.n_band = n_band
        self.latent_dim = 8
        if head == "flow":
            self.velocity = nn.Sequential(
                nn.Linear(width + n_band + 1, width), nn.GELU(), nn.Linear(width, n_band)
            )
            nn.init.zeros_(self.velocity[-1].weight)
            nn.init.zeros_(self.velocity[-1].bias)
        elif head in ("noise", "cvae"):
            self.condition = CondLayerNorm(width, self.latent_dim)
            self.decoder = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, n_band))
            nn.init.zeros_(self.decoder[-1].weight)
            nn.init.zeros_(self.decoder[-1].bias)
            if head == "cvae":
                self.posterior = nn.Sequential(
                    nn.Linear(width + 2 * n_band, width), nn.GELU(),
                    nn.Linear(width, 2 * self.latent_dim),
                )
        else:
            raise ValueError(f"Unknown generative head {head}")

    def encode(self, batch):
        # Same convolution, context, attention, and direct innovation path as SpecDA.forward.
        spec = batch["spec"]
        n, leads, _, freq = spec.shape
        inn, mask, doy = batch["inn"], batch["inn_mask"], batch["doy"]
        encoded = self.spec_enc(spec.reshape(n * leads, 2, freq)).reshape(n, leads, -1)
        x = self.spec_proj(torch.cat((encoded, batch["emos_feat"]), -1))
        x = x + self.lead_emb + self.st_emb(batch["sid"])[:, None]
        x = x + self.doy(torch.stack((doy.sin(), doy.cos()), -1))[:, None]
        x = x + self.inn_proj(torch.cat((inn.flatten(1), mask.flatten(1)), -1))[:, None]
        x = self.mixer(x)
        mean = (inn[:, :-1] * mask[:, :-1]).sum(1) / mask[:, :-1].sum(1).clamp_min(1)
        innovations = torch.stack((inn[:, -1], mean), -1)
        skip = torch.einsum("bnk,lnko->blno", innovations, self.skip)
        loc, log_scale = self.out(x).chunk(2, -1)
        # Location corrections are in metres as in SpecDA. Convert for the residual heads.
        loc = (loc + skip[..., 0]) / batch["sd_e"]
        log_scale = (log_scale + skip[..., 1]).clamp(-5, 4)
        return x, loc, log_scale

    def decode(self, context, latent):
        return self.decoder(self.condition(context, latent))

    def field(self, context, state, time, loc, log_scale):
        # At initialization the velocity vanishes, so the base is a standard normal.
        return loc + log_scale.tanh() * state + self.velocity(torch.cat((context, state, time), -1))

    def draw(self, batch, encoded, members):
        x, loc, log_scale = (v.repeat_interleave(members, 0) for v in encoded)
        noise = torch.randn_like(loc)
        if self.head == "flow":
            state = noise
            steps = 8
            for step in range(steps):
                time = torch.full_like(loc[..., :1], step / steps)
                state = state + self.field(x, state, time, loc, log_scale) / steps
        else:
            latent = x.new_empty((len(x), self.latent_dim)).normal_()
            state = loc + log_scale.exp() * (noise + self.decode(x, latent))
        state = state.reshape(-1, members, *loc.shape[1:])
        return batch["mu_e"][:, None] + batch["sd_e"][:, None] * state

    def loss(self, batch):
        encoded = self.encode(batch)
        x, loc, log_scale = encoded
        obs = batch["obs"]
        valid = obs.isfinite()
        if self.head == "noise":
            samples = self.draw(batch, encoded, 8)
            return afcrps(samples, obs.nan_to_num())[valid].mean()
        target = torch.where(valid, (obs - batch["mu_e"]) / batch["sd_e"], 0.)
        if self.head == "flow":
            noise = torch.randn_like(target)
            time = torch.rand_like(target[:, :1, :1]).expand_as(target[..., :1])
            # Unknown coordinates are carried as prior noise throughout the interpolation.
            dest = torch.where(valid, target, noise)
            state = (1 - time) * noise + time * dest
            pred = self.field(x, state, time, loc, log_scale)
            return (pred - (dest - noise)).square()[valid].mean()

        info = self.posterior(torch.cat((x, target, valid.to(x.dtype)), -1))
        observed_leads = valid.any(-1, keepdim=True)
        pooled = (info * observed_leads).sum(1) / observed_leads.sum(1).clamp_min(1)
        mean, log_var = pooled.chunk(2, -1)
        log_var = log_var.clamp(-8, 6)
        latent = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        recon = loc + log_scale.exp() * self.decode(x, latent)
        nll = log_scale + 0.5 * ((target - recon) * (-log_scale).exp()).square()
        kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(-1)
        return (nll[valid].sum() + kl[valid.any(dim=(1, 2))].sum()) / valid.sum()
