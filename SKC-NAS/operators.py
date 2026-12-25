import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.utils import make_norm
INPLACE=False
BIAS=False


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            x = x.permute(0,2,3,1)
            x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
            x = x.permute(0,3,1,2)
            return x

class Identity(nn.Module):
    def forward(self, x):
        return x

class ConvBN(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, padding):
        super().__init__()

        self.op = nn.Sequential(
            nn.Conv2d(C_in, C_out, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(C_out),
            #nn.ReLU(inplace=True),
            nn.GELU()
        )

    def forward(self, x):
        return self.op(x)

class MaxPool3x3(nn.Module):
    def __init__(self):
        super().__init__()
        self.op = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, x): return self.op(x)

class SepConv(nn.Module): # 深度可分离卷积
    def __init__(self, C_in, C_out, kernel_size, stride, padding, affine=True):
        super().__init__()
        self.op = nn.Sequential(
            #nn.ReLU(inplace=False),
            nn.GELU(),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride,
                      padding=padding, groups=C_in, bias=False),   # 逐通道卷积，不做通道融合
            nn.Conv2d(C_in, C_in, kernel_size=1, padding=0, bias=False),  # 1x1 卷积，进行通道融合
            nn.BatchNorm2d(C_in, affine=affine),

            #nn.ReLU(inplace=False),
            nn.GELU(),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=1,
                      padding=padding, groups=C_in, bias=False),   # DW
            nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, bias=False), # PW
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x):
        return self.op(x)


class DilConv(nn.Module):

    def __init__(self, C_in, C_out, kernel_size, stride, padding, dilation, affine=True):
        super(DilConv, self).__init__()
        self.op = nn.Sequential(
            #nn.ReLU(inplace=False),
            nn.GELU(),
            nn.Conv2d(C_in, C_in, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
                      groups=C_in, bias=False),
            nn.Conv2d(C_in, C_out, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(C_out, affine=affine),
        )

    def forward(self, x):
        return self.op(x)

def drop_path(x, drop_prob = 0., training = False): # 随机丢弃一条样本路径
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # 每个样本一个mask，形状：(B,1,1,1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # 二值化操作 eg. 0.95->0  1.8->1
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class SEModule(nn.Module): # SE模块：注意力机制
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden_dim = channels // reduction

        self.avg_pool = nn.AdaptiveAvgPool2d(1) # 全局平均池化
        self.fc1 = nn.Conv2d(channels, hidden_dim, kernel_size=1)
        self.act = nn.SiLU() # Swish
        self.fc2 = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        se = self.avg_pool(x)          # [B, C, 1, 1]
        se = self.fc1(se)              # [B, C//reduction, 1, 1]
        se = self.act(se)
        se = self.fc2(se)              # [B, C, 1, 1]
        se = self.sigmoid(se)
        return x * se                  # 通道注意力缩放

    # x：[B,C,H,W]
    # se:[B,C,1,1] 利用广播机制进行相乘，整个通道都在乘以相同的权重

class MBConv(nn.Module):
    def __init__(self,C_in, C_out, kernel_size, expand_ratio, stride, use_se=True, reduction=4, dropout_rate=0.0):
        super(MBConv, self).__init__()
        self.use_se = use_se
        self.use_res_connection = (stride==1 and C_in==C_out)
        mid_channels = C_in * expand_ratio
        layers = []
        if expand_ratio != 1:
            layers.extend([nn.Conv2d(C_in,mid_channels,kernel_size=1,bias=False),
                           nn.BatchNorm2d(mid_channels),
                           nn.SiLU()])
        layers.extend([nn.Conv2d(mid_channels,mid_channels,kernel_size=kernel_size,stride=stride,padding=kernel_size//2,groups=mid_channels,bias=False),
                       nn.BatchNorm2d(mid_channels),
                       nn.SiLU()])
        if use_se:
            self.se = layers.append(SEModule(mid_channels,reduction=reduction))

        layers.extend([nn.Conv2d(mid_channels,C_out,kernel_size=1,bias=False),
                       nn.BatchNorm2d(C_out),
                       nn.Identity()])
        self.block = nn.Sequential(*layers)

        if self.use_res_connection and dropout_rate > 0:
            self.dropout = DropPath(dropout_rate)
        else:
            self.dropout = nn.Identity()
    def forward(self, x):
        result = self.block(x)
        result = self.dropout(result)
        if self.use_res_connection:
            result = result + x
        return result

class FactorizedReduce(nn.Module): # 下采样，特征图尺寸减半，通道数乘以2

  def __init__(self, C_in, C_out, affine=True):
    super(FactorizedReduce, self).__init__()
    assert C_out % 2 == 0
    self.relu = nn.ReLU(inplace=False)
    self.conv_1 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, bias=False)
    self.conv_2 = nn.Conv2d(C_in, C_out // 2, 1, stride=2, padding=0, bias=False)
    self.bn = nn.BatchNorm2d(C_out, affine=affine)

  def forward(self, x):
    x = self.relu(x)
    out = torch.cat([self.conv_1(x), self.conv_2(x[:,:,1:,1:])], dim=1)
    out = self.bn(out)
    return out


class AuxiliaryHead(nn.Module):
    def __init__(self, C, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(C, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 768, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(768),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class WSBN(nn.Module): #批量归一化

    def __init__(self, num_possible_inputs, num_features, eps=1e-5, momentum=0.1, affine=True):
        super(WSBN, self).__init__()
        self.num_possible_inputs = num_possible_inputs
        self.num_features = num_features #特征通道数，即BN作用的通道数
        self.eps = eps
        self.momentum = momentum
        self.affine = affine #是否使用可学习的缩放 (gamma) 和偏移 (beta) 参数
        if self.affine:
            self.weight = nn.ParameterList([nn.Parameter(torch.Tensor(num_features)) for _ in range(num_possible_inputs)])
            self.bias = nn.ParameterList([nn.Parameter(torch.Tensor(num_features)) for _ in range(num_possible_inputs)])
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_() #均值初始化为0
        self.running_var.fill_(1) #方差初始化为1
        if self.affine:
            for i in range(self.num_possible_inputs):
                self.weight[i].data.fill_(1)
                self.bias[i].data.zero_()

    def forward(self, x, x_id, bn_train=False):
        training = self.training
        if bn_train:
            training = True
        return F.batch_norm(
            x, self.running_mean, self.running_var, self.weight[x_id], self.bias[x_id],
            training, self.momentum, self.eps)

    def __repr__(self):
        return ('{name}({num_features}, eps={eps}, momentum={momentum},'
                ' affine={affine})'.format(name=self.__class__.__name__, **self.__dict__))


# 深度可分离卷积  对于不同的输入有不同的卷积核，对输入作深度可分离卷积
class WSSepConv(nn.Module):
    def __init__(self, num_possible_inputs, C_in, C_out, kernel_size, stride, padding, affine=True):
        super(WSSepConv, self).__init__()
        self.num_possible_inputs = num_possible_inputs  # 每种输入有自己独立的卷积核
        self.C_out = C_out
        self.C_in = C_in
        self.padding = padding

        self.relu1 = nn.ReLU(inplace=INPLACE)
        self.W1_depthwise = nn.ParameterList(
            [nn.Parameter(torch.Tensor(C_in, 1, kernel_size, kernel_size)) for i in range(num_possible_inputs)])
        # 每个输入通道用自己的卷积核。每个 C_in 通道独立做卷积，不会混合通道间的信息（深度卷积）
        self.W1_pointwise = nn.ParameterList(
            [nn.Parameter(torch.Tensor(C_out, C_in, 1, 1)) for i in range(num_possible_inputs)])
        # 逐点卷积，卷积核大小为1*1主，主要用于通道间信息的融合，不改变空间尺寸
        self.bn1 = WSBN(num_possible_inputs, C_in, affine=affine)  # 批量归一化

        self.relu2 = nn.ReLU(inplace=INPLACE)
        self.W2_depthwise = nn.ParameterList(
            [nn.Parameter(torch.Tensor(C_in, 1, kernel_size, kernel_size)) for i in range(num_possible_inputs)])
        self.W2_pointwise = nn.ParameterList(
            [nn.Parameter(torch.Tensor(C_out, C_in, 1, 1)) for i in range(num_possible_inputs)])
        self.bn2 = WSBN(num_possible_inputs, C_in, affine=affine)

    def forward(self, x, x_id, stride=1, bn_train=False):
        x = self.relu1(x)
        x = F.conv2d(x, self.W1_depthwise[x_id], stride=stride, padding=self.padding, groups=self.C_in)
        x = F.conv2d(x, self.W1_pointwise[x_id], padding=0)
        x = self.bn1(x, x_id, bn_train=bn_train)

        x = self.relu2(x)
        x = F.conv2d(x, self.W2_depthwise[x_id], padding=self.padding, groups=self.C_in)
        x = F.conv2d(x, self.W2_pointwise[x_id], padding=0)
        x = self.bn2(x, x_id, bn_train=bn_train)
        return x


def apply_drop_path(x, max_drop_prob, layer_id, layers, epoch, epochs):
    if max_drop_prob <= 0.0:
        return x

    layer_ratio = float(layer_id + 1) / layers
    epoch_ratio = float(epoch) / epochs

    drop_prob = max_drop_prob * layer_ratio * epoch_ratio
    keep_prob = 1.0 - drop_prob

    if keep_prob < 1.0:
        mask = x.new_empty(x.size(0), 1, 1, 1).bernoulli_(keep_prob)
        x = x / keep_prob * mask

    return x