"""
Author: B Zanchi
Models definition. Part of the code has been adapted/reproduced from open repositories (cited in the referenced parts)
"""
import torch
from torch import nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange, Reduce
from einops import rearrange, reduce, repeat

# ===================
# ResNet models
# ===================
class BasicBlockResNet(nn.Module):
    """
    Basic block of the ResNet architecture
    """
    def __init__(self, in_channels, out_channels, kernel):
        """
        :param in_channels: number of input channels (number of filter maps)
        :param out_channels: number of output channels (number of filter maps)
        :param kernel: kernel size of the convolutional layers
        """
        super(BasicBlockResNet, self).__init__()
        pad = (kernel - 1) // 2
        self.in_channels = in_channels
        self.out_channels = out_channels
        # First convolutional layer in the block
        self.conv1 = nn.Conv1d(self.in_channels, self.out_channels, kernel_size=kernel, padding=pad)
        self.bn1 = nn.BatchNorm1d(self.out_channels)

        # Dropout layer
        self.dropout = nn.Dropout(0.2)

        # Second convolutional layer in the block
        self.conv2 = nn.Conv1d(self.out_channels, self.out_channels, kernel_size=kernel, padding=pad)
        self.bn2 = nn.BatchNorm1d(self.out_channels)

        # Shortcut connection to downsample the input feature map if necessary
        if in_channels != out_channels:
            self.skipconnection = nn.Sequential(
                nn.Conv1d(self.in_channels, self.out_channels, kernel_size=kernel, padding=pad, bias=False),
                nn.BatchNorm1d(self.out_channels)
            )
        else:
            self.skipconnection = None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        if self.skipconnection is not None:
            x = self.skipconnection(x)
        out += x
        out = F.relu(out)
        return out



class ResNetSupervised(nn.Module):
    """
    ResNet architecture for time series classification
    """

    def __init__(self, conv_block, in_channels, out_channels, kernel_size):
        """

        :param conv_block: list with the number of ResNet blocks for each layer
        :param in_channels: number of input channels (number of leads in the ECG signal)
        :param out_channels: list with the number of output channels (number of filter maps) for each layer
        :param kernel_size: size of kernel in the convolutional layers
        """
        super(ResNetSupervised, self).__init__()
        pad = (kernel_size - 1) // 2
        # Initial convolutional layer that processes the input time series
        self.conv1 = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(in_channels)  # Batch normalization after the initial convolution
        # Relu activation function
        self.relu = nn.ReLU()
        # max pool 1d
        self.maxpool1 = nn.MaxPool1d(kernel_size=5, padding=2)

        # ResNet layers
        layers = []
        for i in range(len(conv_block)):
            for r in range(conv_block[i]):
                if i == 0 and r == 0:
                    layers += [BasicBlockResNet(in_channels, out_channels[i], kernel=kernel_size)]
                elif i != 0 and r == 0:
                    layers += [BasicBlockResNet(out_channels[i - 1], out_channels[i], kernel=kernel_size)]
                else:
                    layers += [BasicBlockResNet(out_channels[i], out_channels[i], kernel=kernel_size)]

        # Convert the list of layers to a PyTorch sequential module
        self.resnet_layers = nn.Sequential(*layers)
        # Average max pooling layer
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        # Projection head
        self.linear = nn.Linear(out_channels[-1], 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool1(x)
        x = self.resnet_layers(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        return x


# ====================================================================
# EfficientNet model inspired by https://github.com/ecg-net/PreOpNet
# ====================================================================
class Bottleneck(nn.Module):
    def __init__(self, in_channel, out_channel, expansion, activation, stride=1, padding=1):
        super(Bottleneck, self).__init__()
        self.stride = stride
        self.conv1 = nn.Conv1d(in_channel, in_channel * expansion, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channel * expansion, in_channel * expansion, kernel_size=3,
                               groups=in_channel * expansion, padding=padding, stride=stride)
        self.conv3 = nn.Conv1d(in_channel * expansion, out_channel, kernel_size=1, stride=1)
        self.b0 = nn.BatchNorm1d(in_channel * expansion)
        self.b1 = nn.BatchNorm1d(in_channel * expansion)
        self.d = nn.Dropout()
        self.act = activation()

    def forward(self, x):
        if self.stride == 1:
            y = self.act(self.b0(self.conv1(x)))
            y = self.act(self.b1(self.conv2(y)))
            y = self.conv3(y)
            y = self.d(y)
            y = x + y
            return y
        else:
            y = self.act(self.b0(self.conv1(x)))
            y = self.act(self.b1(self.conv2(y)))
            y = self.conv3(y)
            return y


class MBConv(nn.Module):
    def __init__(self, in_channel, out_channels, expansion, layers, activation=nn.ReLU6, stride=2):
        super(MBConv, self).__init__()
        mbconv_layers = []
        for i in range(0, layers - 1):
            mbconv_layers.append(Bottleneck(in_channel, in_channel, expansion, activation))
        mbconv_layers.append(Bottleneck(in_channel, out_channels, expansion, activation, stride=stride))
        self.stack = nn.Sequential(*mbconv_layers)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        x = self.stack(x)
        x = self.bn(x)
        return x


class EffNetSupervised(nn.Module):
    def __init__(self, depth=[1, 2, 2, 3, 3, 3, 3],
                 channels=[32, 16, 24, 40, 80, 112, 192, 320, 1280], dilation=1, stride=2, expansion=6):
        super(EffNetSupervised, self).__init__()
        print("depth ", depth)
        self.stage1 = nn.Conv1d(12, channels[0], kernel_size=3, stride=stride, padding=1, dilation=dilation)
        self.b0 = nn.BatchNorm1d(channels[0])
        self.stage2 = MBConv(channels[0], channels[1], expansion, depth[0], stride=2)
        self.stage3 = MBConv(channels[1], channels[2], expansion, depth[1], stride=2)
        self.Pool = nn.MaxPool1d(3, stride=1, padding=1)
        self.stage4 = MBConv(channels[2], channels[3], expansion, depth[2], stride=2)
        self.stage5 = MBConv(channels[3], channels[4], expansion, depth[3], stride=2)
        self.stage6 = MBConv(channels[4], channels[5], expansion, depth[4], stride=2)
        self.stage7 = MBConv(channels[5], channels[6], expansion, depth[5], stride=2)
        self.stage8 = MBConv(channels[6], channels[7], expansion, depth[6], stride=2)
        self.stage9 = nn.Conv1d(channels[7], channels[8], kernel_size=1)
        self.AAP = nn.AdaptiveAvgPool1d(1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout()
        self.linear = nn.Linear(channels[8], 512)
        self.linear2 = nn.Linear(512, 1)

    def forward(self, x):
        x = self.b0(self.stage1(x))
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.Pool(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.stage6(x)
        x = self.Pool(x)
        x = self.stage7(x)
        x = self.stage8(x)
        x = self.stage9(x)
        x = self.act(self.AAP(x)[:, :, 0])
        x = self.drop(x)
        x = self.linear(x)
        x = self.linear2(x)
        return x

# ===============================================================
# Conformer model from https://github.com/eeyhsong/EEG-Conformer
# ===============================================================
class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40, token_size=75):
        super().__init__()
        self.emb_size = emb_size
        self.token_size = token_size
        self.shallownet = nn.Sequential(
            # kernel size in temporal convolution is 25
            nn.Conv2d(1, emb_size, (1, 25), (1, 1)),
            # Modified the kernel size from 22 to 12 which are the input ecg channels
            nn.Conv2d(emb_size, emb_size, (12, 1), (1, 1)),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.AvgPool2d((1, token_size), (1, 15)),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(emb_size, emb_size, (1, 1), stride=(1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shallownet(x)
        x = self.projection(x)
        return x

    def output_size(self, h, w):
        # Calculate the size after each convolution and pooling
        def conv2d_output_size(size, kernel_size, stride=1, padding=0, dilation=1):
            return ((size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride) + 1
        w = conv2d_output_size(w, 25)  # width after first conv
        h = conv2d_output_size(h, 12)  # height after second conv
        w = conv2d_output_size(w, self.token_size, 15)  # width after pooling
        total_elements = h * w * self.emb_size
        return total_elements


# Multi-head attention module
class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


# Residual connection module
class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x


# Feed-forward block
class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


# Transformer encoder block
class TransformerEncoderBlock(nn.Sequential):
    def __init__(self,
                 emb_size,
                 num_heads=10,
                 drop_p=0.5,
                 forward_expansion=4,
                 forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            ))
        )


# Transformer encoder module
class TransformerEncoder(nn.Sequential):
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


# Classification head
class ClassificationHead(nn.Sequential):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        # global average pooling --> not used in the forward pass
        # self.clshead = nn.Sequential(
        #     Reduce('b n e -> b e', reduction='mean'),
        #     nn.LayerNorm(emb_size),
        #     nn.Linear(emb_size, n_classes))

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        out = self.fc(x)
        return x, out


class ConformerSupervised(nn.Module):
    def __init__(self, emb_size=40, token_size=75, depth=10, num_classes=2, input_h=12, input_w=2048):
        super().__init__()
        self.patch_embed = PatchEmbedding(emb_size, token_size)
        output_size = self.patch_embed.output_size(input_h, input_w)
        self.transformer = TransformerEncoder(depth, emb_size)
        self.classifier = ClassificationHead(output_size, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.transformer(x)
        x, out = self.classifier(x)
        return out
