import argparse
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
import torch
import random
torch.cuda.empty_cache()
from utils.utils import  save
#from models.model_mine import Model
import numpy as np
from models.configs import configs
from progress_control import load_finished_indices, save_one_result, load_all_results
from model_structure import NASWSnetwork
from sklearn.metrics import f1_score,precision_score,balanced_accuracy_score,recall_score,classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc, roc_auc_score
import logging
from train_search import build_HAM10000_dataset, plot_confusion_matrix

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

def train_search(
        adj,
        ops,
        epochs,
        trainloader,
        valloader,
        testloader,
        class_weights,
        device="cuda" if torch.cuda.is_available() else "cpu",
):

    finished, old_results = load_finished_indices("best_model_result.json")  # 读出已经训练过的架构信息
    accum_step = 2 # 采用梯度累计的方法进行训练
    patience = 20
    patience_counter = 0
    best_val_acc = 0

    for i, (A, op) in enumerate(zip(adj, ops)):
        torch.cuda.empty_cache()
        if i in finished:
            print(f'Arch {i + 1} is already trained.')
            continue
        print(f"\n===== Train Arch {i + 1}/{len(adj)} =====")

        A = torch.as_tensor(A)
        op = torch.as_tensor(op)
        model = NASWSnetwork(classes=7, channels=64, layers=9, nodes=6, use_aux_head=False).cuda()  # 重新初始化
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler(enabled=(device.startswith("cuda")))
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
        start_epoch = 1

        checkpoint = torch.load("/root/autodl-tmp/decoder-encoder-predictor/best_train_model_0.8503.pth", map_location='cuda')

        model.load_state_dict(checkpoint['model'])
        opt.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])

        start_epoch = checkpoint['epoch'] + 1

        for epoch in range(start_epoch, epochs + 1):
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

            #验证集
            model.eval()

            running_loss = 0.0
            correct, total = 0, 0
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for step, (x, y) in enumerate(valloader):
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda",enabled=device.startswith("cuda")):
                        logits, _ = model(A, op, x)
                        raw_loss = criterion(logits, y)
                    running_loss += raw_loss.item()
                    pred = logits.argmax(dim=1)
                    all_preds.extend(pred.cpu().numpy())
                    all_labels.extend(y.cpu().numpy())

                    correct += (pred == y).sum().item()
                    total += y.numel()
            avg_loss = running_loss / len(testloader)
            val_acc = correct / total
            precision = precision_score(all_labels,all_preds,average='macro')
            recall = recall_score(all_labels,all_preds,average='macro')
            f1score = f1_score(all_labels, all_preds, average='macro')
            bacc = balanced_accuracy_score(all_labels,all_preds)

            print(f"Epoch {epoch:03d} | val loss={avg_loss:.4f}| val acc={val_acc:.4f}| precision={precision:.4f}| recall={recall:.4f}| f1score={f1score:.4f}| BACC={bacc:.4f}")
            save_path = f"train_model_state.pth"
            save(epoch, model, opt, scheduler, save_path)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                save_path = f"best_train_model_{val_acc:.4f}.pth"
                save(epoch, model, opt, scheduler, save_path)
                print('save best model.')


        #评估
        model.eval()
        #model.load_state_dict(torch.load("best_train_model_0.8377.pth", map_location=device))
        #model.load_state_dict(torch.load("best_train_model.pth"))
        correct, total = 0, 0
        all_preds = [] # 保存所有预测
        all_labels = [] # 保存所有真实标签
        all_probs = []

        with torch.no_grad():
            for step, (x, y) in enumerate(valloader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=device.startswith("cuda")):
                    logits, _ = model(A, op, x)
                probs = torch.softmax(logits,dim=1)
                pred = logits.argmax(dim=1)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

                correct += (pred == y).sum().item()
                total += y.numel()
        top1 = correct / total
        # 转成numpy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average='macro')
        f1score = f1_score(all_labels, all_preds, average='macro')
        bacc = balanced_accuracy_score(all_labels, all_preds)
        cm = confusion_matrix(all_labels,all_preds)
        cm_norm = confusion_matrix(all_labels,all_preds,normalize="true")
        class_names  = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
        num_classes = len(class_names)
        plot_confusion_matrix(cm,class_names,"Confusion Matrix","confusion_matrix.png",fmt="d")
        plot_confusion_matrix(cm_norm,class_names,"Normalized Confusion Matrix","normalized_confusion_matrix.png",fmt=".2f")
        print(classification_report(all_labels,all_preds,labels=[0, 1, 2, 3, 4, 5, 6],target_names=class_names,digits=4,zero_division=0))
        y_true_bin = label_binarize(all_labels,classes=np.arange(num_classes))
        plt.figure(figsize=(8, 7))
        class_auc = {}
        for i in range(num_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i],all_probs[:, i])
            roc_auc = auc(fpr, tpr)
            class_auc[class_names[i]] = roc_auc
            plt.plot(fpr,tpr,linewidth=2,label=f"{class_names[i]} (AUC = {roc_auc:.4f})")
        # 随机分类器参考线
        plt.plot([0, 1],[0, 1],linestyle="--",linewidth=1.5)

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("roc_curve.png",dpi=600,bbox_inches="tight")
        plt.savefig("roc_curve.pdf",bbox_inches="tight")
        plt.show()

        macro_auc = roc_auc_score(y_true_bin,all_probs,average="macro",multi_class="ovr")

        print(f"Top-1 Accuracy:      {top1:.4f}")
        print(f"Macro Precision:     {precision:.4f}")
        print(f"Macro Recall:        {recall:.4f}")
        print(f"Macro F1-score:      {f1score:.4f}")
        print(f"Balanced Accuracy:   {bacc:.4f}")
        print(f"Macro AUC:           {macro_auc:.4f}")

        print("\nClass-wise AUC:")
        for name, score in class_auc.items():
            print(f"{name}: {score:.4f}")


        result = {
            "arch_idx": i,
            "adj": A.tolist() if isinstance(A, torch.Tensor) else A,
            "ops": op.tolist() if isinstance(op, torch.Tensor) else op,
            "test_acc": float(top1),
            "precision": float(precision),
            "recall": float(recall),
            "BACC": float(bacc),
            "f1_score": float(f1score),
            "Macro AUC": float(macro_auc)
        }

        save_one_result(result, "best_model_result.json")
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
    trainloader, valloader, testloader, class_weights, train_ds = build_HAM10000_dataset()
    print('class weights:', class_weights)
    adj_list = torch.tensor([[[0, 1, 1, 1, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 1, 0],
                              [0, 0, 0, 1, 0, 0, 0, 0],
                              [0, 0, 0, 0, 1, 1, 0, 1],
                              [0, 0, 0, 0, 0, 0, 0, 1],
                              [0, 0, 0, 0, 0, 0, 0, 1],
                              [0, 0, 0, 0, 0, 0, 0, 1],
                              [0, 0, 0, 0, 0, 0, 0, 0]]])
    ops_list = torch.tensor([[0, 9, 4, 8, 7, 3, 7, 10]])
    train_search(adj=adj_list, ops=ops_list, epochs=args.child_train_epochs, trainloader=trainloader,
                 valloader=valloader, testloader=testloader, class_weights=class_weights)

if __name__ == "__main__":
    main()