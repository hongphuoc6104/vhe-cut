import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from shared.linear import SafeLinear


def get_filter(weights):
    a = np.array(weights)
    filt = torch.Tensor(a[:, None] * a[None, :])
    return filt / torch.sum(filt)


def norm_layer(channels):
    return nn.InstanceNorm2d(channels, affine=False, track_running_stats=False)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        filt = get_filter([1., 2., 1.])
        self.register_buffer('filt', filt[None, None, :, :].repeat((channels, 1, 1, 1)))
        self.pad = nn.ReflectionPad2d([1, 1, 1, 1])

    def forward(self, inp):
        return F.conv2d(self.pad(inp), self.filt, stride=2, groups=inp.shape[1])


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        filt = get_filter([1., 3., 3., 1.]) * 4
        self.register_buffer('filt', filt[None, None, :, :].repeat((channels, 1, 1, 1)))
        self.pad = nn.ReplicationPad2d([1, 1, 1, 1])

    def forward(self, inp):
        ret_val = F.conv_transpose2d(self.pad(inp), self.filt, stride=2, padding=2, groups=inp.shape[1])[:, :, 1:, 1:]
        return ret_val[:, :, :-1, :-1].contiguous()


def init_weights(net, init_gain):
    def init_func(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            init.xavier_normal_(m.weight.data, gain=init_gain)
            init.constant_(m.bias.data, 0.0)

    net.apply(init_func)
    return net


class GANLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('real_label', torch.tensor(1.0))
        self.register_buffer('fake_label', torch.tensor(0.0))
        self.loss = nn.MSELoss()

    def forward(self, prediction, target_is_real):
        target_tensor = self.real_label if target_is_real else self.fake_label
        return self.loss(prediction, target_tensor.expand_as(prediction))


class Normalize(nn.Module):
    def forward(self, x):
        norm = x.pow(2).sum(1, keepdim=True).pow(1. / 2)
        return x.div(norm + 1e-7)


class PatchSampleF(nn.Module):
    def __init__(self, nc, init_gain):
        super().__init__()
        self.l2norm = Normalize()
        self.nc = nc
        self.mlp_init = False
        self.init_gain = init_gain

    def create_mlp(self, feats):
        for mlp_id, feat in enumerate(feats):
            mlp = nn.Sequential(SafeLinear(feat.shape[1], self.nc), nn.ReLU(), SafeLinear(self.nc, self.nc))
            setattr(self, 'mlp_%d' % mlp_id, mlp)
        init_weights(self, self.init_gain)
        self.to(feats[0].device)
        self.mlp_init = True

    def forward(self, feats, num_patches, patch_ids=None):
        return_ids = []
        return_feats = []
        if not self.mlp_init:
            self.create_mlp(feats)
        for feat_id, feat in enumerate(feats):
            feat_reshape = feat.permute(0, 2, 3, 1).flatten(1, 2)
            if patch_ids is not None:
                patch_id = patch_ids[feat_id]
            else:
                patch_id = np.random.permutation(feat_reshape.shape[1])[:num_patches]
                patch_id = torch.as_tensor(patch_id, dtype=torch.long, device=feat.device)
            x_sample = feat_reshape[:, patch_id, :].flatten(0, 1).contiguous()
            x_sample = getattr(self, 'mlp_%d' % feat_id)(x_sample)
            return_ids.append(patch_id)
            return_feats.append(self.l2norm(x_sample))
        return return_feats, return_ids


class ResnetGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf, n_blocks):
        super().__init__()
        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7),
                 norm_layer(ngf),
                 nn.ReLU(True)]
        for mult in (1, 2):
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, padding=1),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True),
                      Downsample(ngf * mult * 2)]
        model += [ResnetBlock(ngf * 4) for _ in range(n_blocks)]
        for mult in (4, 2):
            model += [Upsample(ngf * mult),
                      nn.Conv2d(ngf * mult, ngf * mult // 2, kernel_size=3, padding=1),
                      norm_layer(ngf * mult // 2),
                      nn.ReLU(True)]
        model += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, kernel_size=7), nn.Tanh()]
        self.model = nn.Sequential(*model)

    def forward(self, input):
        return self.model(input)

    def encode(self, input, layers):
        feat = input
        feats = []
        for layer_id, layer in enumerate(self.model):
            feat = layer(feat)
            if layer_id in layers:
                feats.append(feat)
            if layer_id == layers[-1]:
                return feats


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, kernel_size=3), norm_layer(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, kernel_size=3), norm_layer(dim))

    def forward(self, x):
        return x + self.conv_block(x)


class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf):
        super().__init__()
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=4, padding=1), nn.LeakyReLU(0.2, True), Downsample(ndf)]
        for mult in (1, 2):
            sequence += [nn.Conv2d(ndf * mult, ndf * mult * 2, kernel_size=4, padding=1),
                         norm_layer(ndf * mult * 2),
                         nn.LeakyReLU(0.2, True),
                         Downsample(ndf * mult * 2)]
        sequence += [nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, padding=1),
                     norm_layer(ndf * 8),
                     nn.LeakyReLU(0.2, True),
                     nn.Conv2d(ndf * 8, 1, kernel_size=4, padding=1)]
        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        return self.model(input)
