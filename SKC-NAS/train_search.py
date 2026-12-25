import argparse
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
import torch
import random
torch.cuda.empty_cache()
from utils.utils import MedicalDataset, VGAEDataset, arch_to_key, to_jsonable, get_transforms, is_valid_arch, save
import utils.utils
from models.model import Model, Predictor
#from models.model_mine import Model
import numpy as np
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
from models.pretraining_mydataset import pretraining_model, pretraining_predictor, predictor_infer, evolution_search
from models.configs import configs
from progress_control import load_finished_indices, save_one_result, load_all_results
from model_structure import NASWSnetwork
from sklearn.metrics import f1_score,precision_score,balanced_accuracy_score,recall_score,classification_report
import torch.nn as nn
from sklearn.utils import resample
from torch.utils.data import WeightedRandomSampler
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc, roc_auc_score
import logging

parser = argparse.ArgumentParser(description='Pretraining')
parser.add_argument("--seed", type=int, default=0, help="random seed")
parser.add_argument('--name', type=str, default='HAM10000')
parser.add_argument('--cfg', type=int, default=4,
                        help='configuration (default: 4)')
parser.add_argument('--dropout', type=float, default=0.3,
                        help='decoder implicit regularization (default: 0.3)')
parser.add_argument('--normalize', action='store_true', default=True,
                        help='use input normalization')
parser.add_argument('--input_dim', type=int, default=11)  # 算子种类
parser.add_argument('--hidden_dim', type=int, default=128)
parser.add_argument('--dim', type=int, default=16,
                        help='feature dimension (default: 16)') # 16
parser.add_argument('--hops', type=int, default=5)
parser.add_argument('--mlps', type=int, default=2)
parser.add_argument('--latent_points', type=int, default=10000,
                        help='latent points for validaty check (default: 10000)')
parser.add_argument('--predictor_layers', type=int, default=3)
parser.add_argument('--predictor_hidden_size', type=int, default=32)
parser.add_argument('--predictor_dropout', type=float, default=0.3)
parser.add_argument('--generate_archs',type=int,default=600) # 600
parser.add_argument('--child_train_epochs', type=int, default=100) # 30
parser.add_argument('--VGAE_train_epochs',type=int,default=200) # 1000
parser.add_argument('--topk',type=int,default=300) # zero-cost candidate archs
parser.add_argument('--controller_new_archs',type=int,default=100) #300
parser.add_argument('--num_population',type=int,default=100)
parser.add_argument('--num_children',type=int,default=100)
parser.add_argument('--child_epochs',type=int,default=5) # 5
parser.add_argument('--image_size',type=int,default=160) #160
parser.add_argument('--learning_rate',type=float,default=0.01) # 3e-4
parser.add_argument('--weight-decay', type=float, default=3e-4, help='weight decay')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--w_acc', type=float, default=0.4)
parser.add_argument('--lambda_pred', type=float, default=10)

args = parser.parse_args()

def plot_confusion_matrix(cm, class_names, title, save_path, fmt=".2f"):
    plt.figure(figsize=(8,7))

    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()

    plt.xticks(np.arange(len(class_names)), class_names, rotation=45)
    plt.yticks(np.arange(len(class_names)), class_names)

    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

def build_ISIC2019_dataset():
    data_root = "/root/autodl-tmp/ISIC dataset"  # 根目录
    gt_path = r"/root/autodl-tmp/ISIC dataset/ISIC_2019_Training_GroundTruth.csv"
    gt = pd.read_csv(gt_path)

    label_cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]

    # one-hot -> label name
    gt["label_name"] = gt[label_cols].idxmax(axis=1)  # axis=1 按“行”操作 从one-hot标签中找出值为1的那一列，把那一列的列名当做真正的类别名

    # 过滤掉 UNK
    gt = gt[gt["label_name"] != "UNK"].reset_index(drop=True)  # reset_index 重新编号

    classes = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
    name2id = {c: i for i, c in enumerate(classes)}
    gt["label"] = gt["label_name"].map(name2id)  # 字符串标签转化为数字标签

    image_dict = {}

    for cls in classes:
        folder = os.path.join(data_root, cls)
        for fname in os.listdir(folder):  # os.listdir(),列出某个文件夹里的所有文件和子文件夹名字
            if fname.endswith(".jpg"):  # 判fname是否以jpg结尾
                base = fname.split(".jpg")[0]
                # 去掉 _downsampled
                clean_name = base.replace("_downsampled", "")
                image_dict[clean_name] = os.path.join(folder, fname)  # 去掉所有的_downsampled

    # 直接查
    def build_image_path(image_id: str) -> str:
        image_id = str(image_id).strip()
        image_id = os.path.splitext(image_id)[0]
        image_id = image_id.replace("_downsampled", "")  # 统一成 clean key
        return image_dict.get(image_id, "")

    gt["path"] = gt["image"].apply(build_image_path)  # 给每一行加上真实图片路径

    train_val_df, test_df = train_test_split(gt, test_size=0.1, random_state=42, stratify=gt["label"])  # 保证每一类比例一致
    train_df, val_df = train_test_split(train_val_df, test_size=1/9, random_state=42, stratify=train_val_df["label"])

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("Train size:", len(train_df))
    print("Val size:", len(val_df))
    print("Test size", len(test_df))

    train_tf, val_tf = get_transforms(args.image_size)
    train_ds = MedicalDataset(train_df, transform=train_tf)
    val_ds = MedicalDataset(val_df, transform=val_tf)
    test_ds = MedicalDataset(test_df, transform=val_tf)

    labels = train_df["label"].astype(int).tolist()
    label_counts = Counter(labels)
    num_classes = 8
    class_counts = torch.tensor(
        [label_counts.get(i, 0) for i in range(num_classes)],
        dtype=torch.float
    )

    # 反比权重
    class_weights = (1.0 / class_counts) ** 0.5

    labels_tensor = torch.tensor(labels, dtype=torch.long)
    sample_weights = class_weights[labels_tensor]
    sampler = WeightedRandomSampler(weights=sample_weights.double(), num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    class_weights_norm = class_weights / class_weights.sum() * num_classes


    return train_loader, val_loader, test_loader, class_weights_norm


def build_HAM10000_dataset():
    #data_root = "/root/autodl-tmp/HAM10000" # 根目录
    data_root = "D:/HAM10000"
    mata_path = os.path.join(data_root,"HAM10000_metadata.csv")
    df = pd.read_csv(mata_path)
    df = df[df["image_id"] != "ISIC_0033033"]

    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    name2id = {c: i for i, c in enumerate(classes)}
    df["label"] = df["dx"].map(name2id)

    part1 = os.path.join(data_root, "HAM10000_images_part_1")
    part2 = os.path.join(data_root, "HAM10000_images_part_2")

    image_dict = {}

    for folder in [part1, part2]:
        for fname in os.listdir(folder): # os.listdir(),列出某个文件夹里的所有文件和子文件夹名字
            if fname.endswith(".jpg"): # 判断fname是否以jpg结尾
                base = os.path.splitext(fname)[0]
                image_dict[base] = os.path.join(folder, fname)

    def build_image_path(image_id: str) -> str:
        image_id = str(image_id).strip() # 。strip()去掉字符串前后的空格或隐藏字符
        image_id = os.path.splitext(image_id)[0]
        return image_dict.get(image_id, "")

    df["path"] = df["image_id"].apply(build_image_path) # 给每行加上真实的图片路径

    # 过滤掉没有找到图片路径的样本
    df = df[df["path"] != ""].reset_index(drop=True)

    train_val_df, val_df = train_test_split(df, test_size=0.1, random_state=42, stratify=df["label"]) # 划分测试集和训练集
    train_df, test_df = train_test_split(train_val_df, test_size=1/9, random_state=42, stratify=train_val_df["label"]) # 从训练集中划分出验证集，比例8:1:1

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("Train size:", len(train_df))
    print("Val size", len(val_df))
    print("Test size:", len(test_df))

    train_tf, val_tf = get_transforms(args.image_size)
    train_ds = MedicalDataset(train_df, transform=train_tf)
    val_ds = MedicalDataset(val_df,transform=val_tf)
    test_ds = MedicalDataset(test_df, transform=val_tf)

    labels = train_df["label"].astype(int).tolist()
    label_counts = Counter(labels)
    num_classes = 7
    class_counts = torch.tensor(
        [label_counts.get(i, 0) for i in range(num_classes)],
        dtype=torch.float
    )

    # 反比权重
    class_weights = (1.0 / class_counts) ** 0.5

    labels_tensor = torch.tensor(labels, dtype=torch.long)
    sample_weights = class_weights[labels_tensor]
    sampler = WeightedRandomSampler(weights=sample_weights.double(), num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    #train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    class_weights_norm = class_weights / class_weights.sum() * num_classes

    return train_loader, val_loader, test_loader, class_weights_norm, train_ds

def train_weight_sharing(
        adj,
        ops,
        epochs,
        trainloader,
        testloader,
        class_weights,
        device="cuda" if torch.cuda.is_available() else "cpu",
):
    # opt = torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    finished, old_results = load_finished_indices("initial_arch.json")  # 读出已经训练过的架构信息
    accum_step = 4 # 采用梯度累计的方法进行训练
    best_val_acc = 0

    for i, (A, op) in enumerate(zip(adj, ops)):
        torch.cuda.empty_cache()
        if i in finished:
            print(f'Arch {i + 1} is already trained.')
            continue
        print(f"\n===== Train Arch {i + 1}/{len(adj)} =====")
        model = NASWSnetwork(classes=7,channels=64,layers=9,nodes=6,use_aux_head=True).cuda() # 重新初始化
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler(enabled=(device.startswith("cuda")))
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device).float())


        A = torch.as_tensor(A)
        op = torch.as_tensor(op)

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct, total = 0, 0
            opt.zero_grad(set_to_none=True)

            for step, (x, y) in enumerate(trainloader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.amp.autocast(device_type='cuda'):
                    logits, aux_logits = model(A, op, x)
                    raw_loss = criterion(logits, y)

                    if aux_logits is not None:
                        aux_loss = criterion(aux_logits, y)
                        raw_loss += 0.4 * aux_loss

                    loss = raw_loss / accum_step # 梯度累计，平均损失
                scaler.scale(loss).backward()

                if (step + 1) % accum_step == 0:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                running_loss += raw_loss.item()
                # 训练acc
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.numel()

            if len(trainloader) % accum_step != 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            scheduler.step()
            avg_loss = running_loss / len(trainloader)
            train_acc = correct / total

            logging.info("Epoch %03d | loss=%.4f | train acc=%.4f",epoch,avg_loss,train_acc)


        # 评估
        model.eval()
        correct, total = 0, 0
        all_preds = [] # 保存所有预测
        all_labels = [] # 保存所有真实标签

        with torch.no_grad():
            for step, (x, y) in enumerate(testloader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=device.startswith("cuda")):
                    logits, _ = model(A, op, x)
                pred = logits.argmax(dim=1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

                correct += (pred == y).sum().item()
                total += y.numel()
            top1 = correct / total
        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average='macro')
        f1score = f1_score(all_labels, all_preds, average='macro')
        bacc = balanced_accuracy_score(all_labels, all_preds)

        result = {
            "arch_idx": i,
            "adj": A.tolist() if isinstance(A, torch.Tensor) else A,
            "ops": op.tolist() if isinstance(op, torch.Tensor) else op,
            "test_acc": float(top1),
            "precision": float(precision),
            "recall": float(recall),
            "BACC": float(bacc),
            "f1_score": float(f1score)
        }
        save_one_result(result, "arch_results.json")
        print(f"Saved result for arch {i + 1}")


def main():
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cfg = configs[args.cfg]
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("logs/train.log", encoding="utf-8"),
            logging.StreamHandler()
        ],
        force=True
    )
    if os.path.exists("new_initial_arch.pt"):
        print("Loading existing architectures...")
        data = torch.load("initial_arch.pt")
        adj_list = data["adj"]
        ops_list = data["ops"]
        feature_matrix_list = data["feature_matrix_list"]
    else:
        print("Generating Archs...")
        adj_list, ops_list, feature_matrix_list = utils.utils.generate_arch(args.generate_archs)
        torch.save({
            "adj": adj_list,
            "ops": ops_list,
            "feature_matrix_list": feature_matrix_list,
        }, "initial_arch.pt")
        print('finish generate archs!')

    VGAE_model = Model(input_dim=args.input_dim,
                       hidden_dim=args.hidden_dim,
                       latent_dim=args.dim,
                       num_hops=args.hops,
                       num_mlp_layers=args.mlps,
                       dropout=args.dropout, **cfg['GAE']).cuda()
    predictor = Predictor(num_node= 8,
                          latent_dim=args.dim,
                          predictor_layers=args.predictor_layers,
                          predictor_hidden_size=args.predictor_hidden_size,
                          predictor_dropout=args.predictor_dropout).cuda()

    trainloader, valloader, testloader, class_weights, train_ds = build_HAM10000_dataset()
    print('class weights:', class_weights)

    # trainloader, valloader, testloader, class_weights = build_ISIC2019_dataset()
    # print('class weights:', class_weights)


    for epoch in range(1,args.child_epochs + 1):
        # Evaluate seed archs
        train_weight_sharing(adj=adj_list,ops=ops_list,epochs=args.child_train_epochs,trainloader=trainloader,testloader=testloader,class_weights=class_weights)
        results = load_all_results("arch_results.json")
        print(f"Totally {len(results)} archs is already! ")

        valid_accuracy_list = [item["test_acc"] for item in results]
        f1_score_list = [item['f1_score'] for item in results]
        adj_list = [item['adj'] for item in results]
        ops_list = [item['ops'] for item in results]
        feature_matrix_list = []

        # 根据 ops 生成feature matrix
        for ops in ops_list:
            ops = torch.tensor(ops, dtype=torch.long)
            one_hot = torch.zeros(8, 11, dtype=torch.float32)
            for i in range(one_hot.shape[0]):
                one_hot[i][ops[i]] = 1
            feature_matrix_list.append(one_hot)
        adj_list = torch.tensor(adj_list)
        ops_list = torch.tensor(ops_list)
        feature_matrix_list = torch.stack(feature_matrix_list)

        acc = np.array(valid_accuracy_list, dtype=np.float32)
        f1 = np.array(f1_score_list, dtype=np.float32)
        score = args.w_acc * acc + (1 - args.w_acc) * f1
        sorted_indices = np.argsort(score)[::-1]

        adj_list = [adj_list[i] for i in sorted_indices] # 按照acc数进行排序
        ops_list = [ops_list[i] for i in sorted_indices]
        feature_matrix_list = [feature_matrix_list[i] for i in sorted_indices]
        arch_perf = [float(score[i]) for i in sorted_indices] # 加权分数代表这个架构的分数
        # 归一化准确率
        min_val = min(arch_perf)
        max_val = max(arch_perf)
        arch_perf = [(i - min_val) / (max_val - min_val) for i in arch_perf]

        print('Training Predictor')

        pretraining_predictor(adj_list, feature_matrix_list, arch_perf, VGAE_model, predictor, cfg, args)

        # Generate new archs
        top_100adj = adj_list[:100]
        top_100feat = feature_matrix_list[:100]
        top_100score = arch_perf[:100]
        seen_archs = set()
        for adj, feat in zip(adj_list, feature_matrix_list):
            seen_archs.add(arch_to_key(adj, feat))

        for iteration in range(3):
            grad_adj = []
            grad_ops = []
            grad_feat = []
            infer_dataset = VGAEDataset(top_100adj, top_100feat)
            infer_dataloader = DataLoader(infer_dataset, batch_size=len(infer_dataset), shuffle=False, pin_memory=True)

            predict_step_size = 0
            max_step_size = 50
            grad_seen_archs = set()

            # 梯度优化
            while len(grad_adj) < args.controller_new_archs:
                predict_step_size += 1
                print(f'Generate new architectures with step size {predict_step_size}')
                gen_adj, gen_ops, gen_feat = predictor_infer(infer_dataloader, predict_step_size, VGAE_model, predictor,
                                                             cfg, args)
                invalid = 0
                too_much_pool = 0
                exist_arch = 0
                pool_ops = {8, 9}

                for adj, ops, feat in zip(gen_adj, gen_ops, gen_feat):
                    if not is_valid_arch(adj, max_edges=12):
                        invalid += 1
                        continue
                    pool_num = sum(op.item() in pool_ops for op in ops)
                    key = arch_to_key(adj, feat)
                    if key in grad_seen_archs:
                        exist_arch += 1
                        continue
                    if pool_num > 2:
                        too_much_pool += 1
                        continue
                    grad_adj.append(adj)
                    grad_ops.append(ops)
                    grad_feat.append(feat)
                    grad_seen_archs.add(key)
                    if len(grad_adj) >= args.controller_new_archs:
                        break
                print(
                    f'generate {invalid} invalid archs, {exist_arch} exist archs, {too_much_pool} archs with too much pool operators')
                print(f'{len(grad_adj)} new archs generated now')
                if predict_step_size >= max_step_size:
                    break
            evo_Dataset = VGAEDataset(grad_adj, grad_feat)
            evo_Dataloader = DataLoader(evo_Dataset, batch_size=len(evo_Dataset), shuffle=False, pin_memory=True)
            top_100adj = []
            top_100ops = []
            top_100feat = []
            pool_ops = {8, 9}
            print('Start Evolutionary Search...')
            while len(top_100adj) < args.num_population:
                gen_adj, gen_ops, gen_feat = evolution_search(evo_Dataloader, VGAE_model, predictor, cfg, args,
                                                              num_children=100, num_generations=1, topk=100)
                invalid = 0
                exist_arch = 0
                too_much_pool = 0
                for adj, ops, feat in zip(gen_adj, gen_ops, gen_feat):
                    if not is_valid_arch(adj, max_edges=12):
                        invalid += 1
                        continue
                    key = arch_to_key(adj, feat)
                    if key in seen_archs:
                        exist_arch += 1
                        continue
                    pool_num = sum(op.item() in pool_ops for op in ops)
                    if pool_num > 2:
                        too_much_pool += 1
                        continue
                    top_100adj.append(adj)
                    top_100ops.append(ops)
                    top_100feat.append(feat)
                    seen_archs.add(key)
                    if len(top_100adj) >= args.num_population:
                        break
                print(
                    f'generate {invalid} invalid archs, {exist_arch} exist archs, {too_much_pool} archs with too much pool operators')
                print(f'{len(top_100adj)} new archs generated now')
        torch.save({
                    "adj": top_100adj,
                    "ops": top_100ops,
                    "feature_matrix_list": top_100feat,
                }, f"new_jointly_search_1.pt")
        filename = f"new_jointly_search_1.txt"
        with open(filename, "w") as f:
            for i, (adj, ops, feat) in enumerate(zip(top_100adj, top_100ops, top_100feat)):
                f.write(f"Architecture {i}\n")
                f.write(f"adj:\n{to_jsonable(adj)}\n")
                f.write(f"ops:\n{to_jsonable(ops)}\n\n")
                f.write(f"feature matrix:\n{to_jsonable(feat)}\n\n\n")
        break


if __name__ == "__main__":
    main()