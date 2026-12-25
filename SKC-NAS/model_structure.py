import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.utils import WSReLUConvBN
from operators import Identity,ConvBN,SepConv, FactorizedReduce, AuxiliaryHead, DilConv, MBConv

class Node(nn.Module):
    def __init__(self, channels):
        super(Node, self).__init__()
        self.channels = channels

        self.identity = Identity()
        self.dil_3 = DilConv(channels, channels, kernel_size=3, stride=1, padding=2, dilation=2)
        self.dil_5 = DilConv(channels, channels, kernel_size=5, stride=1, padding=4, dilation=2)
        self.sep_conv_3 = SepConv(channels, channels, kernel_size=3, stride=1, padding=1)
        self.sep_conv_5 = SepConv(channels, channels, kernel_size=5, stride=1, padding=2)
        self.sep_conv_7 = SepConv(channels, channels, kernel_size=7, stride=1, padding=3)
        self.mb_conv_3 = MBConv(channels, channels, kernel_size=3, expand_ratio=2, stride=1, use_se=True)
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, inputs, op_id):
        # if len(inputs) == 0:
        #     return None
        s = inputs[0]
        for x in inputs[1:]:
            s = s + x
        if op_id == 1:
            out = self.identity(s)
        elif op_id == 2:
            out = self.dil_3(s)
        elif op_id == 3:
            out = self.dil_5(s)
        elif op_id == 4:
            out = self.sep_conv_3(s)
        elif op_id == 5:
            out = self.sep_conv_5(s)
        elif op_id == 6:
            out = self.sep_conv_7(s)
        elif op_id == 7:
            out = self.mb_conv_3(s)
        elif op_id == 8:
            out = self.avg_pool(s)
        elif op_id == 9:
            out = self.max_pool(s)
        return out

class Cell(nn.Module):
    def __init__(self, channels, nodes):
        super(Cell, self).__init__()
        self.channels = channels
        self.nodes = nodes
        self.ops = nn.ModuleList()
        for j in range(self.nodes):
            node = Node(channels)
            self.ops.append(node)

        self.final_combine_conv = WSReLUConvBN(self.nodes + 1, channels, channels, 1)

    def forward(self, A, ops, input, bn_train=False):
        states = {0:input}
        if isinstance(ops, torch.Tensor):
            ops = ops.detach().cpu().tolist()

        pred_nodes = {} # 存放每个节点的前驱节点
        for j in range(1, self.nodes+1):
            preds = [u for u in range(0, j) if A[u, j].item() == 1]  # 找所有的前驱节点
            pred_nodes[j] = preds

        for i in range (1, self.nodes+1):
            if len(pred_nodes[i]) == 0:
                states[i] = torch.zeros_like(input)
            else:
                node_inputs = [states[u] for u in pred_nodes[i]]
                out = self.ops[i-1](node_inputs, ops[i])

                states[i] = out
        concat = [u for u in range(self.nodes+1) if A[u, self.nodes+1].item() == 1]
        out = torch.cat([states[v] for v in concat], dim=1)
        out = self.final_combine_conv(out,concat,bn_train=bn_train)
        out = out + input
        return out

class NASWSnetwork(nn.Module):
    def __init__(self,classes, channels, layers, nodes,use_aux_head=False):
        super(NASWSnetwork, self).__init__()
        self.classes = classes
        self.channels = channels
        self.layers = layers
        self.nodes = nodes
        self.use_aux_head = use_aux_head

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        assert layers % 3 == 0
        stage_depth = layers // 3
        self.pool_layers = [stage_depth - 1, 2 * stage_depth - 1]
        self.cells = nn.ModuleList()

        if self.use_aux_head: # 辅助分类头
            self.aux_head_index = self.pool_layers[-1]

        self.downsamples = nn.ModuleDict()

        C_curr = channels
        outs = C_curr
        for i in range(self.layers):
            cell = Cell(C_curr, self.nodes)
            self.cells.append(cell)
            outs = C_curr
            if i in self.pool_layers:
                self.downsamples[str(i)] = FactorizedReduce(C_curr, C_curr * 2)
                C_curr *= 2
                outs = C_curr

            if self.use_aux_head and i == self.aux_head_index:
                self.auxiliary_head = AuxiliaryHead(outs, classes)

        self.out_channels = C_curr
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(self.out_channels, classes)
        self.init_parameters()


    def init_parameters(self):
        for w in self.parameters():
            if w.data.dim() >= 2:
                nn.init.kaiming_normal_(w.data)

    def forward(self,adj, ops, input, bn_train=False):
        aux_logits = None
        out = self.stem(input)
        for i, cell in enumerate(self.cells):
            out = cell(adj, ops, out, bn_train=bn_train)
            if str(i) in self.downsamples: # 下采样
                out = self.downsamples[str(i)](out)

            if self.use_aux_head and self.training and i == self.aux_head_index:
                aux_logits = self.auxiliary_head(out)
        out = self.global_pooling(out)
        out = self.dropout(out)
        out = self.classifier(out.view(out.size(0), -1))
        return out, aux_logits










