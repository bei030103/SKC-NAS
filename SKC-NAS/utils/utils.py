import os
import json
import torch
import torch.nn.functional as F
import random
import numpy as np
from PIL.ImageFile import ImageFile
from torch.utils.data import Dataset
from PIL import Image
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import itertools
from scipy.stats import pearsonr, spearmanr, kendalltau
from zero_cost_proxy import Scoremaker

def load_json(f_name):
    """load nas-bench-101 dataset."""
    with open(f_name, 'r') as infile:
        dataset = json.loads(infile.read())
    return dataset

def save_checkpoint(model, optimizer, epoch, loss, dim, name, dropout, seed):
    """Saves a checkpoint."""
    # Record the state
    checkpoint = {
        'epoch': epoch,
        'loss': loss,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
    }
    # Write the checkpoint
    dir_name = 'pretrained/dim-{}'.format(dim)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    f_path = os.path.join(dir_name, 'model-ae-{}.pt'.format(name))
    torch.save(checkpoint, f_path)


def save_checkpoint_vae(model, optimizer, epoch, loss, dim, name, dropout, seed):
    """Saves a checkpoint."""
    # Record the state
    checkpoint = {
        'epoch': epoch,
        'loss': loss,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
    }
    # Write the checkpoint
    dir_name = 'pretrained/600archs-{}'.format(dim)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    f_path = os.path.join(dir_name, 'model-{}.pt'.format(name))
    torch.save(checkpoint, f_path)

def normalize_adj(A):
    D_in = torch.diag_embed(1.0 / torch.sqrt(A.sum(dim=1)))
    D_out = torch.diag_embed(1.0 / torch.sqrt(A.sum(dim=2)))
    DA = stacked_spmm(D_in, A)  # swap D_in and D_out
    DAD = stacked_spmm(DA, D_out)
    return DAD

def preprocessing(A, H, method, lbd=None):
    # FixMe: Attention multiplying D or lbd are not friendly with the crossentropy loss in GAE
    assert A.dim()==3

    if method == 0:
        return A, H

    if method==1:
        # Adding global node with padding
        A = F.pad(A, (0,1), 'constant', 1.0)
        A = F.pad(A, (0,0,0,1), 'constant', 0.0) # 邻接矩阵形状（B，N+1，N+1） pad（左，右，上，下）
        H = F.pad(H, (0,1,0,1), 'constant', 0.0 )
        H[:, -1, -1] = 1.0

    if method==1:
        # using A^T instead of A
        # and also adding a global node
        A = A.transpose(-1, -2) # 转置A
        D_in = torch.diag_embed(1.0 / torch.sqrt(A.sum(dim=1)))

        # A.sum(dim=1):对A的行维求和，得到每个节点的度
        # torch.diag_embed():变成对角矩阵，D_in形状：[B,N+1,N+1]


        D_out = torch.diag_embed(1.0 / torch.sqrt(A.sum(dim=2)))
        DA = stacked_spmm(D_in, A) # swap D_in and D_out
        DAD = stacked_spmm(DA, D_out) # 归一化后邻接矩阵
        return DAD, H

    elif method == 2:
        assert lbd!=None
        # using lambda*A + (1-lambda)*A^T
        A = lbd * A + (1-lbd)*A.transpose(-1, -2)
        D_in = torch.diag_embed(1.0 / torch.sqrt(A.sum(dim=1)))
        D_out = torch.diag_embed(1.0 / torch.sqrt(A.sum(dim=2)))
        DA = stacked_spmm(D_in, A)  # swap D_in and D_out
        DAD = stacked_spmm(DA, D_out)
        def prep_reverse(DAD, H):
            AD = stacked_spmm(1.0/D_in, DAD)
            A =  stacked_spmm(AD, 1.0/D_out) # 还原邻接矩阵A
            return A.triu(1), H # A.triu(1): 取上三角，不包含对角线
        return DAD, H, prep_reverse

    elif method == 3:
        # bidirectional DAG
        assert lbd != None
        # using lambda*A + (1-lambda)*A^T
        A = lbd * A + (1 - lbd) * A.transpose(-1, -2)
        def prep_reverse(A, H):
            return 1.0/lbd*A.triu(1), H
        return A, H, prep_reverse

    elif method == 4:
        A = A + A.triu(1).transpose(-1, -2) # A = A + AT
        def prep_reverse(A, H):
            return A.triu(1), H
        return A, H, prep_reverse


def get_accuracy(inputs, targets):
    N, I, _ = inputs[0].shape
    ops_recon, adj_recon = inputs[0], inputs[1]
    ops, adj = targets[0], targets[1] # [B,N,num_ops],[B,N,N]
    # post processing, assume non-symmetric
    adj_recon, adj = adj_recon.triu(1), adj.triu(1)
    correct_ops = ops_recon.argmax(dim=-1).eq(ops.argmax(dim=-1)).float().mean().item() # 节点预测对的比例
    mean_correct_adj = adj_recon[adj.type(torch.bool)].sum().item() / adj.sum() # 边预测对的概率，理论上应该越接近1越好

    # adj.type(torch.bool)：把真实邻接矩阵转成 bool mask（真实边的位置为 True）
    # adj_recon[bool_mask]：只取 mask=True 的位置上的元素，并拉平成一维向量

    mean_false_positive_adj = adj_recon[(~adj.type(torch.bool)).triu(1)].sum().item() / (N*I*(I-1)/2.0-adj.sum()) #理论上越接近0越好
    threshold = 0.5 # hard threshold
    adj_recon_thre = adj_recon > threshold
    correct_adj = adj_recon_thre.eq(adj.type(torch.bool)).float().triu(1).sum().item()/ (N*I*(I-1)/2.0)

    ops_correct = ops_recon.argmax(dim=-1).eq(ops.argmax(dim=-1)).float()
    adj_correct = adj_recon_thre.eq(adj.type(torch.bool)).float()
    return correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj

def get_train_acc(inputs, targets):
    acc_train = get_accuracy(inputs, targets)
    return 'training batch: acc_ops:{0:.4f}, mean_corr_adj:{1:.4f}, mean_fal_pos_adj:{2:.4f}, acc_adj:{3:.4f}'.format(*acc_train)

def get_train_NN_accuracy_str(inputs, targets, decoderNN, inds):
    acc_train = get_accuracy(inputs, targets)
    acc_val = get_NN_acc(decoderNN, targets, inds)
    return 'acc_ops:{0:.4f}({4:.4f}), mean_corr_adj:{1:.4f}({5:.4f}), mean_fal_pos_adj:{2:.4f}({6:.4f}), acc_adj:{3:.4f}({7:.4f}), top-{8} index acc {9:.4f}'.format(
        *acc_train, *acc_val)

def get_NN_acc(decoderNN, targets, inds):
    ops, adj = targets[0], targets[1]
    op_recon, adj_recon, op_recon_tk, adj_recon_tk, _, ind_tk_list = decoderNN.find_NN(ops, adj, inds)
    correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj, acc = get_accuracy((op_recon, adj_recon), targets)
    pred_k = torch.tensor(ind_tk_list,dtype=torch.int)
    correct = pred_k.eq(torch.tensor(inds, dtype=torch.int).view(-1,1).expand_as(pred_k))
    topk_acc = correct.sum(dtype=torch.float) / len(inds)
    return correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj, pred_k.shape[1], topk_acc.item()

def get_val_acc(model, cfg, X_adj, X_ops, indices):
    model.eval()
    bs = 500
    chunks = len(X_adj) // bs
    if len(X_adj) % bs > 0:
        chunks += 1
    X_adj_split = torch.split(X_adj, bs, dim=0)
    X_ops_split = torch.split(X_ops, bs, dim=0)
    indices_split = torch.split(indices, bs, dim=0)
    correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave, acc_ave = 0, 0, 0, 0, 0
    for i, (adj, ops, ind) in enumerate(zip(X_adj_split, X_ops_split, indices_split)):
        adj, ops = adj.cuda(), ops.cuda()
        # preprocessing
        adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
        # forward
        ops_recon, adj_recon,_ = model.forward(ops, adj)
        # reverse preprocessing
        adj_recon, ops_recon = prep_reverse(adj_recon, ops_recon)
        adj, ops = prep_reverse(adj, ops)
        correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj = get_accuracy((ops_recon, adj_recon), (ops, adj))
        correct_ops_ave += correct_ops * len(ind)/len(indices)
        mean_correct_adj_ave += mean_correct_adj * len(ind)/len(indices)
        mean_false_positive_adj_ave += mean_false_positive_adj * len(ind)/len(indices)
        correct_adj_ave += correct_adj * len(ind)/len(indices)

    return correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave

def get_val_acc_vae(model, cfg, X_adj, X_ops, indices):
    model.eval()
    bs = 500
    chunks = len(X_adj) // bs
    if len(X_adj) % bs > 0:
        chunks += 1
    X_adj_split = torch.split(X_adj, bs, dim=0)
    X_ops_split = torch.split(X_ops, bs, dim=0)
    indices_split = torch.split(indices, bs, dim=0)
    correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave, acc_ave = 0, 0, 0, 0, 0
    for i, (adj, ops, ind) in enumerate(zip(X_adj_split, X_ops_split, indices_split)):
        adj, ops = adj.cuda(), ops.cuda()
        # preprocessing
        adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
        # forward
        ops_recon, adj_recon,mu, logvar = model.forward(ops, adj)
        # reverse preprocessing
        adj_recon, ops_recon = prep_reverse(adj_recon, ops_recon)
        adj, ops = prep_reverse(adj, ops)
        correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj = get_accuracy((ops_recon, adj_recon), (ops, adj))
        correct_ops_ave += correct_ops * len(ind)/len(indices)
        mean_correct_adj_ave += mean_correct_adj * len(ind)/len(indices)
        mean_false_positive_adj_ave += mean_false_positive_adj * len(ind)/len(indices)
        correct_adj_ave += correct_adj * len(ind)/len(indices)

    return correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave

def stacked_mm(A, B):
    assert A.dim()==3
    assert B.dim()==3
    return torch.matmul(A, B)

def stacked_spmm(A, B):
    assert A.dim()==3
    assert B.dim()==3
    return torch.matmul(A, B)

def to_operations_darts(ops):
    transform_dict = {'c_k-2': 0, 'c_k-1': 1, 'none': 2, 'max_pool_3x3': 3, 'avg_pool_3x3': 4, 'skip_connect': 5,
                      'sep_conv_3x3': 6, 'sep_conv_5x5': 7, 'dil_conv_3x3': 8, 'dil_conv_5x5': 9, 'output': 10}

    ops_array = np.zeros([11, 11], dtype='int8')
    for row, op in enumerate(ops):
        ops_array[row, op] = 1
    return ops_array

def one_hot_darts(ops):
    transform_dict = {'c_k-2': 0, 'c_k-1': 1, 'none': 2, 'max_pool_3x3': 3, 'avg_pool_3x3': 4, 'skip_connect': 5,
                      'sep_conv_3x3': 6, 'sep_conv_5x5': 7, 'dil_conv_3x3': 8, 'dil_conv_5x5': 9, 'output': 10}

    ops_array = np.zeros([11, 11], dtype='int8')
    for row, op in enumerate(ops):
        ops_array[row, op] = 1
    return ops_array

def to_ops_darts(idx):
    transform_dict = {0:'c_k-2',1:'c_k-1',2:'none',3:'max_pool_3x3',4:'avg_pool_3x3',5:'skip_connect',6:'sep_conv_3x3',7:'sep_conv_5x5',8:'dil_conv_3x3',9:'dil_conv_5x5',10:'output'}
    ops = []
    for id in idx:
        ops.append(transform_dict[id.item()])
    return ops

def to_ops_nasbench201(idx):
    transform_dict = {0:'input',1:'nor_conv_1x1',2:'nor_conv_3x3',3:'avg_pool_3x3',4:'skip_connect',5:'none',6:'output'}
    ops = []
    for id in idx:
        ops.append(transform_dict[id.item()])
    return ops

def is_valid_nasbench201(adj, ops):
    if ops[0] != 'input' or ops[-1] != 'output':
        return False
    for i in range(2, len(ops)-1):
        if ops[i] not in ['nor_conv_1x1','nor_conv_3x3','avg_pool_3x3','skip_connect','none']:
            return False
    return True

def is_valid_darts(adj, ops):
    if ops[0] != 'c_k-2' or ops[1] != 'c_k-1' or ops[-1] != 'output':
        return False
    for i in range(2, len(ops)-1):
        if ops[i] not in ['none','max_pool_3x3','avg_pool_3x3','skip_connect','sep_conv_3x3','sep_conv_5x5','dil_conv_3x3','dil_conv_5x5']:
            return False
    adj = np.array(adj)
    #B0
    if sum(adj[:2,2]) == 0 or sum(adj[:2,3]) == 0:
        return False
    if sum(adj[4:,2]) > 0 or sum(adj[4:,3]) >0:
        return False
    #B1:
    if sum(adj[:4,4]) == 0 or sum(adj[:4,5]) == 0:
        return False
    if sum(adj[6:,4]) > 0 or sum(adj[6:,5]) > 0:
        return False
    #B2:
    if sum(adj[:6,6]) == 0 or sum(adj[:6,7]) == 0:
        return False
    if sum(adj[8:,6]) > 0 or sum(adj[8:,7]) > 0:
        return False
    #B3:
    if sum(adj[:8,8]) == 0 or sum(adj[:8,9]) == 0:
        return False
    return True

def generate_ops(num_ops=8): # 共有8个节点，包括1个input，1个output，6个中间节点
    ops=[0]
    pool_count = 0
    for _ in range(num_ops-2):
        if pool_count < 2:
            op = random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9])  # 共9种可选算子 input:0 output:10
            ops.append(op)
        else:
            op = random.choice([1,2,3,4,5,6,7])
            ops.append(op)
        if op == 8 or op == 9:
            pool_count += 1
    ops.append(10)
    one_hot = torch.zeros(8, 11, dtype=torch.int64)
    for i in range(one_hot.shape[0]):
        one_hot[i][ops[i]] = 1
    ops = torch.tensor(ops)

    return ops,one_hot

def _reachable(A: torch.Tensor, src: int, dst: int) -> bool: # 判断src能否到达dst，返回一个bool值
    # A: (8,8) 0/1
    seen = set([src]) # 集合
    stack = [src]
    N = A.size(0)
    while stack:
        u = stack.pop() # 取出列表最后一个元素，从列表中删除它，并返回这个元素
        for v in range(N):
            if A[u, v].item() == 1 and v not in seen:
                seen.add(v)
                stack.append(v)
    return dst in seen


def fallback_arch():
    A = torch.zeros(8, 8, dtype=torch.int64)
    # 先保证 0 可达 7 且有边进
    chain = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7)]
    for u,v in chain:
        A[u,v] = 1
    return A

def generate_adj(max_edges=12, max_tries=2000):
    # 7x7 的上三角邻接矩阵
    # 至少有一条边指向output节点
    #input可达output

    candidates = [(u, v) for v in range(1, 8) for u in range(0, v)]  # 所有候选边

    for _ in range(max_tries):
        A = torch.zeros(8, 8, dtype=torch.int64)

        m = random.randint(1, max_edges) # 随机边数
        random.shuffle(candidates)
        for (u, v) in candidates[:m]:
            A[u, v] = 1

        # 约束,input可达中间节点，且中间节点可达output，不会存在孤立节点
        valid = True
        for node in range(1,7): # 只处理中间节点
            if not (_reachable(A, 0, node) and _reachable(A, node, 7)):
                valid = False
                break
        if valid:
            return A
    return fallback_arch()

def generate_arch(n):
    adj_list = []
    ops_list = []
    feature_matrix_list = []
    for _ in range(n):
        adj = generate_adj()
        adj_list.append(adj)
        ops, one_hot = generate_ops() # ops只是普通的list，邻接矩阵和特征矩阵是tensor形式
        ops_list.append(ops)
        feature_matrix_list.append(one_hot)
    adj_list = torch.stack(adj_list)
    ops_list = torch.stack(ops_list)
    feature_matrix_list = torch.stack(feature_matrix_list)

    return adj_list,ops_list,feature_matrix_list

def _all_intermediate_is_valid(A): # 判断input是否连通output，且input可达每个中间节点，每个中间节点可达output
    if not _reachable(A,0,7):
        return False
    for node in range(1,7):
        if not (_reachable(A, 0, node) and _reachable(A, node, 7)):
            return False
    return True

def make_reachable_from_input_to_output(A):
    if _reachable(A, 0, 7):
        return A

    reachable_from_input = [u for u in range(1,7) if _reachable(A, 0, u)]
    reachable_to_output = [v for v in range(1,7) if _reachable(A, v, 7)]

    # 优先补一条中间桥接边 u -> v
    candidates = []
    for u in reachable_from_input:
        for v in reachable_to_output:
            if u < v and A[u, v] == 0:
                candidates.append((u, v))

    if len(candidates) > 0:
        u, v = random.choice(candidates)
        A[u, v] = 1
        return A

    # 再尝试直接连到 output（如果没有节点能直接和output相连）
    candidates = [(u, 7) for u in reachable_from_input if u < 7 and A[u, 7] == 0]
    if len(candidates) > 0:
        u, v = random.choice(candidates)
        A[u, v] = 1
        return A

    # 再尝试从 input 连到某个可到 output 的点（如果没有节点可以和input相连）
    candidates = [(0, v) for v in reachable_to_output if 0 < v and A[0, v] == 0]
    if len(candidates) > 0:
        u, v = random.choice(candidates)
        A[u, v] = 1
        return A

    # 最后兜底
    A[0, 7] = 1
    return A


def prune_isolated_nodes(A):
    A_new = A.clone()
    valid_nodes = {0,7}
    for node in range(1,7): # 只处理所有中间节点
        if _reachable(A,0,node) and _reachable(A,node,7):
            valid_nodes.add(node)

    # 把无效节点失活，删除所有相关边
    for node in range(1,7):
        if node not in valid_nodes:
            A_new[:,node] = 0
            A_new[node,:] = 0
    return A_new

def limit_edges_by_sampling(A, max_edges=12, input_node=0, output_node=7):
    A = A.clone()
    edges = [(u,v) for u in range(A.size(0)) for v in range(u + 1, A.size(1)) if A[u,v] == 1]

    if len(edges) <= max_edges:
        return A
    random.shuffle(edges)

    for u,v in edges:
        if int(A.sum().item()) <= max_edges:
            break

        # 尝试删边
        A[u,v] = 0

        if not is_valid(A, input_node, output_node):
            A[u,v] = 1
    return A


def is_upper_triangular(A): # 判断邻接矩阵是否是上三角矩阵，返回一个bool值

    return torch.equal(A, torch.triu(A, diagonal=1))

def tensor_to_hashable(A: torch.Tensor, X: torch.Tensor): # 把A，X转化成哈希形式，用于去重

    return (tuple(A.reshape(-1).tolist()), tuple(X.reshape(-1).tolist()))

def is_valid(A, input_node=0, output_node=7):
    if not _reachable(A, input_node, output_node):
        return False

    num_nodes = A.size(0)
    for i in range(1, num_nodes - 1):
        has_in = A[:,i].sum().item() > 0
        has_out = A[i,:].sum().item() > 0
        if not has_in and not has_out: # 孤立节点不要求连通性
            continue
        if not _reachable(A, input_node, i):
            return False
        if not _reachable(A, i, output_node):
            return False
    return True

def is_valid_arch(A, max_edges=12, input_node=0, output_node=7):
    if not _reachable(A, input_node, output_node):
        return False
    if int(A.sum().item()) > max_edges:
        return False
    num_nodes = A.size(0)
    for i in range(1, num_nodes - 1):
        if not _reachable(A, input_node, i):
            return False
        if not _reachable(A, i, output_node):
            return False
    return True

def graph_augments(A,X):
    middle_nodes = [1,2,3,4,5,6]
    augments = []
    seen = set()

    # 枚举中间节点所有排列
    for perm_mid in itertools.permutations(middle_nodes):
        perm = [0] + list(perm_mid) + [7]
        perm = torch.tensor(perm, dtype=torch.long)

        # 同步重排
        A_new = A[perm][:, perm] # 先重排行，再重排列
        X_new = X[perm]

        if is_upper_triangular(A_new): # 判断relable后是否还是上三角矩阵
            key = tensor_to_hashable(A_new, X_new)
            if key not in seen:
                seen.add(key)
                augments.append((A_new.clone(), X_new.clone()))
    return augments

def expand_dataset(adj_list, feature_matrix_list, arch_perf, max_expand=10):
    new_adj = []
    new_feature_matrix_list = []
    new_perf = []
    for A, X, val in zip(adj_list, feature_matrix_list, arch_perf):
        auguments = graph_augments(A, X)
        count = 0
        for A_new, X_new in auguments:
            new_adj.append(A_new)
            new_feature_matrix_list.append(X_new)
            new_perf.append(val)
            count += 1
            if count > max_expand:
                break

    return new_adj, new_feature_matrix_list, new_perf


# def expand_dataset(adj_list, feature_matrix_list, arch_perf):
#     new_adj = []
#     new_feature_matrix_list = []
#     new_perf = []
#     for A, X, val in zip(adj_list, feature_matrix_list, arch_perf):
#         auguments = graph_augments(A, X)
#
#         for A_new, X_new in auguments:
#             new_adj.append(A_new)
#             new_feature_matrix_list.append(X_new)
#             new_perf.append(val)
#
#     return new_adj, new_feature_matrix_list, new_perf

class PredictorDataset(Dataset):
    def __init__(self, adj_list, feature_matrix_list, predictor_value, dtype=torch.float32):
        assert len(adj_list) == len(predictor_value)
        self.adj_list = adj_list
        self.feature_matrix_list = feature_matrix_list
        self.predictor_value = predictor_value
        self.dtype = dtype

    def __len__(self):
        return len(self.predictor_value)

    def __getitem__(self, idx):
        A = torch.as_tensor(self.adj_list[idx], dtype=self.dtype)  # [N, N]
        X = torch.as_tensor(self.feature_matrix_list[idx], dtype=self.dtype)  # [N,F]
        val = torch.as_tensor(self.predictor_value[idx], dtype=self.dtype)

        return A, X, val


class MedicalDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df # 传进来的DataFrame表格（相当于Excel表格）
        self.transform = transform

    def __len__(self): # 有多少样本
        return len(self.df)

    def __getitem__(self, idx): # 每个样本长什么样子
        while True:
            row = self.df.iloc[idx]
            path = row["path"]
            label = int(row["label"])

            try:
                img = Image.open(path)
                img = img.convert("RGB")
                img = np.array(img)

                if self.transform is not None:
                    img = self.transform(image=img)["image"]

                return img, label

            except Exception as e:
                print(f"[Warning] bad image: {path}, error: {e}")
                idx = (idx + 1) % len(self.df)



def make_norm(norm_type: str, num_channels: int, gn_groups: int = 8):
    """
    norm_type: 'bn' or 'gn' or 'ln'
    """
    norm_type = norm_type.lower()
    if norm_type == "bn":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "gn":
        # groups 不能超过通道数，且要整除
        g = min(gn_groups, num_channels)
        while num_channels % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(g, num_channels)
    if norm_type == "ln":
        # 对 NCHW 用 LN 可用 GroupNorm(1, C) 替代
        return nn.GroupNorm(1, num_channels)
    raise ValueError(f"Unknown norm_type: {norm_type}")

class VGAEDataset(Dataset):
    def __init__(self, adj_list, feature_matrix_list, dtype=torch.float32):
        assert len(adj_list) == len(feature_matrix_list)
        self.adj_list = adj_list
        self.feature_matrix_list = feature_matrix_list
        self.dtype = dtype

    def __len__(self):
        return len(self.adj_list)

    def __getitem__(self, idx):
        A = torch.as_tensor(self.adj_list[idx], dtype=self.dtype)  # [N, N]
        X = torch.as_tensor(self.feature_matrix_list[idx], dtype=self.dtype) # [N,F]

        # 自编码器：input = target
        return A,X
# class VGAEDataset(Dataset):
#     def __init__(self, adj_list, feature_matrix_list, valid_accuarcy, dtype=torch.float32):
#         assert len(adj_list) == len(feature_matrix_list)
#         self.adj_list = adj_list
#         self.feature_matrix_list = feature_matrix_list
#         self.valid_accuracy = valid_accuarcy
#         self.dtype = dtype
#
#     def __len__(self):
#         return len(self.adj_list)
#
#     def __getitem__(self, idx):
#         A = torch.as_tensor(self.adj_list[idx], dtype=self.dtype)  # [N, N]
#         X = torch.as_tensor(self.feature_matrix_list[idx], dtype=self.dtype) # [N,F]
#         val = torch.as_tensor(self.valid_accuracy[idx], dtype=self.dtype) # [N,]
#
#         # 自编码器：input = target
#
#         return A,X,val


def pairwise_accuracy(la, lb):
    n = len(la)
    assert n == len(lb)
    total = 0
    count = 0
    for i in range(n):
        for j in range(i+1, n):
            if la[i] >= la[j] and lb[i] >= lb[j]:
                count += 1
            if la[i] < la[j] and lb[i] < lb[j]:
                count += 1
            total += 1
    return float(count) / total

def arch_to_key(adj, ops):
    # tensor -> numpy
    if hasattr(adj, "detach"):
        adj = adj.detach().cpu().numpy()
    if hasattr(ops, "detach"):
        ops = ops.detach().cpu().numpy()

    # numpy -> list
    if hasattr(adj, "tolist"):
        adj = adj.tolist()
    if hasattr(ops, "tolist"):
        ops = ops.tolist()

    # adj flatten
    adj_key = tuple(x for row in adj for x in row)

    # ops flatten
    ops_key = tuple(x for row in ops for x in row)

    return (adj_key, ops_key)

def to_jsonable(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_jsonable(x) for x in obj]
    elif isinstance(obj, tuple):
        return [to_jsonable(x) for x in obj]
    else:
        return obj

def get_transforms(image_size):
    transforms_train = A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.03,
            scale_limit=0.05,
            rotate_limit=15,
            border_mode=0,
            p=0.5
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.10,
            contrast_limit=0.10,
            p=0.3
        ),
        A.CoarseDropout(
            max_holes=8,
            max_height=16,
            max_width=16,
            p=0.3
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])
    transforms_val = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])
    return transforms_train, transforms_val


class WSReLUConvBN(nn.Module):
    def __init__(self, num_possible_inputs, C_in, C_out, kernel_size, stride=1, padding=0):
        super(WSReLUConvBN, self).__init__()
        self.stride = stride
        self.padding = padding
        self.relu = nn.ReLU(inplace=False)
        self.w = nn.ParameterList(
            [nn.Parameter(torch.Tensor(C_out, C_in, kernel_size, kernel_size)) for _ in range(num_possible_inputs)])
        self.bn = nn.BatchNorm2d(C_out, affine=True)
        for w in self.w:
            nn.init.kaiming_normal_(w, mode='fan_out', nonlinearity='relu')

    def forward(self, x, x_id, bn_train=False):
        x = self.relu(x)
        w = torch.cat([self.w[i] for i in x_id], dim=1)  # 在输入通道上合并，w[i]是不同的卷积核
        x = F.conv2d(x, w, stride=self.stride, padding=self.padding)  # 输出通道数为C_out
        if bn_train:
            self.bn.train()
        x = self.bn(x)
        return x


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.softmax(logits, dim=1)
        pt = pt.gather(1, targets.unsqueeze(1)).squeeze(1)

        if self.alpha is not None:
            at = self.alpha[targets]
            loss = at * (1 - pt) ** self.gamma * ce_loss
        else:
            loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

def feature_to_list(feature_matrix_list):
    ops_list = []
    for x in feature_matrix_list:
        ops = x.argmax(dim=1).tolist()
        ops_list.append(ops)
    return ops_list


class RankingLoss(nn.Module):
    def __init__(self, margin=0.05):
        super().__init__()
        self.margin = margin

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)

        pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
        target_diff = target.unsqueeze(1) - target.unsqueeze(0)

        true_sign = torch.sign(target_diff)

        mask = torch.triu(
            torch.ones_like(true_sign, dtype=torch.bool),
            diagonal=1
        )
        mask = mask & (true_sign != 0)

        values = pred_diff[mask] * true_sign[mask]

        loss = F.relu(self.margin - values).mean()

        return loss

def evaluate_predictor_metrics(targets, predictions):
    targets = np.array(targets).reshape(-1)
    predictions = np.array(predictions).reshape(-1)

    pearson_r, _ = pearsonr(predictions, targets)
    spearman_rho, _ = spearmanr(predictions, targets)
    kendall_tau, _ = kendalltau(predictions, targets)

    return pearson_r, spearman_rho, kendall_tau

def tournament_select(population, scores, k=5):
    idx = torch.randint(0, population.size(0), (k,), device=population.device)
    best_idx = idx[torch.argmax(scores[idx])]
    return population[best_idx]

def decode_uncertainty(op_logits,gap_threshold=0.1):
    prob = torch.softmax(op_logits, dim=-1)
    top2_prob, top2_idx = torch.topk(prob, k=2)
    gap = top2_prob[0] - top2_prob[1]
    if gap < gap_threshold:
        p = top2_prob / top2_prob.sum() # 按照概率采样
        choice = torch.multinomial(p, 1).item()
        return top2_idx[choice].item()
    else:
        return top2_idx[0].item()

def save(epoch, model, optimizer, scheduler, model_path):
  #torch.save({model.state_dict(),}, model_path)
  torch.save({
      'epoch': epoch,
      'model': model.state_dict(),
      'optimizer': optimizer.state_dict(),
      'scheduler': scheduler.state_dict(),
  }, model_path)











