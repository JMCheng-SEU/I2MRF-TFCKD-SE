import torch
import torch.nn as nn
import torch.nn.functional as F


class Normalize(nn.Module):
    """normalization layer"""
    def __init__(self, power=2, dim=1):
        super(Normalize, self).__init__()
        self.power = power
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, p=self.power, dim=self.dim, eps=1e-6)


class ABF_res(nn.Module):
    """One recursive step, Eqs. (3)-(5). The first map seeds the recurrence."""

    def __init__(self, previous_channels, mid_channel):
        super().__init__()
        self.conv1 = nn.Conv2d(previous_channels, mid_channel, 3, stride=1, padding=1)
        self.att_conv = nn.Sequential(
            nn.Conv1d(2 * mid_channel, 2, kernel_size=1, stride=1),
            nn.Sigmoid(),
        )

    def forward(self, current, previous):
        # Eq. (3): transform the inherited state and align the new feature to it.
        residual = self.conv1(previous)
        b, c, t, d = residual.shape
        if current.shape[:3] != (b, c, t):
            raise ValueError("Current feature and projected state must share B,C,T")
        if current.size(-1) != d:
            current = F.interpolate(current, size=(t, d), mode="nearest")
        # Eq. (4): one pointwise Conv1d over T*D, two independent sigmoid maps.
        joined = torch.cat((current, residual), dim=1).flatten(2)
        gates = self.att_conv(joined).reshape(b, 2, t, d)
        return gates[:, :1] * current + gates[:, 1:] * residual  # Eq. (5)


class intra_fusion(nn.Module):
    """Fuse a module's maps in backbone order, reversing only the decoder.

    Input channels/widths are listed in the same order as the backbone outputs.
    If supplied, shapes checks the widths. The seed fixes the fusion grid.
    """

    def __init__(self, in_channels, out_channels, mid_channel, shapes=None,
                 detach=False, reverse=False):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.shapes = tuple(shapes) if shapes is not None else None
        self.detach, self.reverse = detach, reverse
        if not in_channels or len(in_channels) != len(out_channels):
            raise ValueError("Expected one input/output channel count per layer")
        channels = self.in_channels[::-1] if reverse else self.in_channels
        if any(c != mid_channel for c in channels[1:]):
            raise ValueError("Current features must match the recursive channel count")
        # The reversed decoder starts from a two-channel complex mask.
        self.abfs = nn.ModuleList(
            ABF_res(channels[0] if i == 1 else mid_channel, mid_channel)
            for i in range(1, len(channels))
        )
        last_channels = mid_channel if self.abfs else channels[0]
        self.conv2 = nn.Conv2d(last_channels, out_channels[0 if reverse else -1],
                               kernel_size=3, stride=1, padding=1)

    def forward(self, features_set):
        if tuple(x.size(1) for x in features_set) != self.in_channels:
            raise ValueError("Feature channels must match the backbone layer order")
        if self.shapes is not None and tuple(x.size(-1) for x in features_set) != self.shapes:
            raise ValueError("Feature widths must match shapes in backbone order")
        features = features_set[::-1] if self.reverse else features_set
        if self.detach:
            features = [x.detach() for x in features]
        state = features[0]
        for step, current in zip(self.abfs, features[1:]):
            state = step(current, state)
        return self.conv2(state)  # Eq. (6), only the final output represents the module.


def temporal_similarity(features, eps=1e-6):
    """Eq. (7), B,C,T,D -> B,T,T for each utterance independently."""
    frames = _working_precision(features).transpose(1, 2).flatten(2)
    m = F.normalize(frames, dim=-1, eps=eps)
    return ((1.0 + torch.bmm(m, m.transpose(1, 2))) * 0.5).clamp(0, 1)


class _ProjectionMLP(nn.Module):
    """Expand only the hidden layer. Each query/key owns its weights."""

    def __init__(self, dim_in=1024, dim_out=128, factor=4):
        super().__init__()
        hidden = int(dim_in * factor)
        if hidden < 1:
            raise ValueError("The projected hidden width must be positive")
        self.linear1 = nn.Linear(dim_in, hidden)
        self.relu = nn.ReLU(inplace=True)
        self.linear2 = nn.Linear(hidden, dim_out)
        self.l2norm = Normalize(2, dim=self.norm_dim)

    def forward(self, x):
        return self.l2norm(self.linear2(self.relu(self.linear1(x))))


class frame_MLPEmbed(_ProjectionMLP):
    norm_dim = -1  # one query/key per frame, over T coordinates


class freq_MLPEmbed(_ProjectionMLP):
    norm_dim = -1  # within each frame


def _working_precision(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def frequency_profile(features, eps=1e-6):
    """B,C,T,D -> per-bin scores [B,T,D] before pooling. No interaction across frames or utterances.

    Each score is the mean shifted cosine against all OTHER bins in a
    frame. Distribute the dot product over the sum to avoid a D x D tensor.
    """
    if features.ndim != 4 or features.size(-1) < 2:
        raise ValueError("Frequency matching needs [B,C,T,D] with D >= 2")
    m = _working_precision(features).permute(0, 2, 3, 1)  # M^F: B,T,D,C
    m = F.normalize(m, dim=-1, eps=eps)
    others = m.sum(dim=2, keepdim=True) - m
    avg_cos = (m * others).sum(dim=-1) / (m.size(2) - 1)
    return ((1.0 + avg_cos) * 0.5).clamp(0, 1)


class TF_calibration_block(nn.Module):
    """Match a group of B,C,T,D maps, with shared B,T and layer-specific C,D.

    fea_dim is T. freq_bins is the common pooled width K, independent of B.
    The nested student/teacher lists and attention layout follow the demo API.
    """
    def __init__(self, s_len, t_len, fea_dim, factor=4, detach=True, freq_bins=64):
        super().__init__()
        if min(s_len, t_len, fea_dim, freq_bins) < 1:
            raise ValueError("Layer counts and projection dimensions must be positive")
        self.s_len, self.t_len = s_len, t_len
        self.fea_dim, self.freq_bins = fea_dim, freq_bins
        self.detach = detach
        self.pool = nn.AdaptiveAvgPool1d(freq_bins)
        for side, count in (("key", t_len), ("query", s_len)):
            for i in range(count):
                # Shared expansion factor, independent query and key projections.
                setattr(self, f"time_{side}_weight{i}", frame_MLPEmbed(fea_dim, fea_dim, factor))
                setattr(self, f"freq_{side}_weight{i}",
                        freq_MLPEmbed(freq_bins, freq_bins, factor))

    def _encode(self, maps, side):
        time_proj, freq_proj, time_values, freq_values = [], [], [], []
        for i, x in enumerate(maps):
            if side == "key" and self.detach:
                x = x.detach()
            # Eq. (8) projects exactly the same P^T and P^F as Eq. (10).
            time_scores = temporal_similarity(x)
            aligned = self.pool(frequency_profile(x))  # P^F: B,T,K
            time_proj.append(getattr(self, f"time_{side}_weight{i}")(time_scores.to(x.dtype)))
            freq_proj.append(getattr(self, f"freq_{side}_weight{i}")(aligned.to(x.dtype)))
            time_values.append(time_scores)
            freq_values.append(aligned)
        return (torch.stack(time_proj, dim=2), torch.stack(freq_proj, dim=2)), \
               (time_values, freq_values)

    def forward(self, feat_s, feat_t):
        if len(feat_s) != self.s_len or len(feat_t) != self.t_len:
            raise ValueError("Layer counts must match s_len and t_len")
        batch = feat_s[0].size(0)
        for x in (*feat_s, *feat_t):
            if x.ndim != 4 or x.size(0) != batch or x.size(2) != self.fea_dim:
                raise ValueError("Expected [B,C,T,D] with shared B and T=fea_dim")
        queries, student = self._encode(feat_s, "query")
        keys, teacher = self._encode(feat_t, "key")
        weights, s_values, t_values = [], [], []
        for q, k, src, tgt in zip(queries, keys, student, teacher):
            # B,T,Ls,Lt. Normalize over teacher layers, never batch entries.
            logits = torch.matmul(q, k.transpose(-1, -2))
            weights.append(logits.softmax(dim=-1))
            # Each layer map is computed once and shared by its candidate pairs.
            s_values.append([[v for _ in tgt] for v in src])
            t_values.append([list(tgt) for _ in src])
        return s_values, t_values, weights


class TF_SemCosineLoss(nn.Module):
    """Eqs. (10)-(11). Sum pair losses, with a mean over utterances and frames."""

    def pairwise(self, s_value, f_target, weight):
        """Return the time-plus-frequency contribution of each pair [Ls,Lt]."""
        if not weight or not (len(s_value) == len(f_target) == len(weight)):
            raise ValueError("Each flow needs student maps, teacher maps and weights")
        terms = []
        for src, tgt, alpha in zip(s_value, f_target, weight):
            # Logs are the only operation that needs a positive floor. There
            # is no second row normalization or division by Ls in Eq. (10).
            for i in range(alpha.size(2)):
                for j in range(alpha.size(3)):
                    p = _working_precision(src[i][j])
                    q = _working_precision(tgt[i][j])
                    log_ratio = p.clamp_min(1e-6).log() - q.clamp_min(1e-6).log()
                    distance = ((p - q) * log_ratio).sum(dim=-1)
                    terms.append((alpha[:, :, i, j] * distance).mean())
        return torch.stack(terms).reshape(len(weight), *weight[0].shape[2:]).sum(0)

    def forward(self, s_value, f_target, weight):
        return self.pairwise(s_value, f_target, weight).sum()


class I2MRF_TFCKD(nn.Module):
    """Trainable M5 distillation modules for the two Table 1 backbones.

    Pass the full return tuples from the student and frozen teacher. Use
    inter_module=False for M4. The deployed student does not need this class.
    """

    def __init__(self, frames, factor=4, freq_bins=64, inter_module=True):
        super().__init__()
        self.criterion = TF_SemCosineLoss()
        self.intra = nn.ModuleDict({
            name: TF_calibration_block(ns, nt, frames, factor, freq_bins=freq_bins)
            for name, ns, nt in (("encoder", 3, 3), ("ft", 1, 4), ("decoder", 3, 3))
        })
        self.inter = None
        if inter_module:
            self.student_fusion = self._fusion_modules(64, 1, detach=False)
            self.teacher_fusion = self._fusion_modules(128, 4, detach=True)
            # Teacher backbone features are frozen before fusion. The separate
            # teacher-side fusion and key projections are trainable KD modules.
            self.inter = TF_calibration_block(3, 3, frames, factor, detach=False,
                                              freq_bins=freq_bins)

    @staticmethod
    def _fusion_modules(width, ft_layers, detach):
        groups = {"encoder": [width] * 3, "ft": [width] * ft_layers,
                  "decoder": [width, width, 2]}
        return nn.ModuleDict({
            name: intra_fusion(channels, channels, width, detach=detach,
                               reverse=(name == "decoder"))
            for name, channels in groups.items()
        })

    @staticmethod
    def _groups(outputs):
        _, _, ft, encoder, decoder = outputs
        return {"encoder": encoder, "ft": [ft] if torch.is_tensor(ft) else ft,
                "decoder": decoder}

    def pair_losses(self, student_outputs, teacher_outputs):
        """Eq. (10) for all 9+4+9 intra-module and optionally 9 inter-module pairs."""
        s, t = self._groups(student_outputs), self._groups(teacher_outputs)
        losses = {name: self.criterion.pairwise(*block(s[name], t[name]))
                  for name, block in self.intra.items()}
        if self.inter is not None:
            s_fused = [self.student_fusion[name](s[name]) for name in self.intra]
            t_fused = [self.teacher_fusion[name](t[name]) for name in self.intra]
            losses["inter"] = self.criterion.pairwise(*self.inter(s_fused, t_fused))
        return losses

    def forward(self, student_outputs, teacher_outputs, mrstft_loss=None):
        """Return just KD or, with a scalar MRSTFT term, the full Eq. (11)."""
        pairs = self.pair_losses(student_outputs, teacher_outputs)
        kd = sum(matrix.sum() for matrix in pairs.values())
        return kd if mrstft_loss is None else mrstft_loss + kd


def demo():
    """Run Eq. (11) on synthetic audio. This does not train a teacher."""
    from DPDCRN import DPDCRN_Stu_M, DPDCRN_Tea
    from training import AudioTransform, BATCH_SIZE, MRSTFTLoss, student_objective

    audio = AudioTransform()
    noisy = torch.randn(BATCH_SIZE, 2304)
    clean = torch.randn_like(noisy)
    student = DPDCRN_Stu_M()
    teacher = DPDCRN_Tea().eval().requires_grad_(False)
    kd = I2MRF_TFCKD(frames=audio.frame_count(noisy.size(-1)))
    return student_objective(student, teacher, kd, audio, MRSTFTLoss(), noisy, clean)


if __name__ == "__main__":
    print(demo())
