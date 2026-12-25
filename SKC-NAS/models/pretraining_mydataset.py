import os
import sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "nasbench"))
sys.path.insert(0, os.getcwd())
import torch
import torch.nn as nn
import numpy as np
import random
from torch import optim
from torch import optim
from models.model import Model, Predictor, VAEReconstructed_Loss
from utils.utils import  save_checkpoint_vae, preprocessing, VGAEDataset, get_accuracy, pairwise_accuracy, generate_arch, \
    prune_isolated_nodes, make_reachable_from_input_to_output, expand_dataset, limit_edges_by_sampling, PredictorDataset, RankingLoss, evaluate_predictor_metrics, tournament_select, decode_uncertainty
import argparse
from torch.utils.data import random_split
from torch.utils.data import DataLoader
import torch.nn.functional as F
from evolution_op import generate_child
from progress_control import load_all_results


def pretraining_model( model, cfg, args):
    # train VGAE
    adj_list, ops_list, feature_matrix_list = generate_arch(700)
    data_size = len(adj_list)
    train_size = int(0.9 * data_size)
    val_size = data_size - train_size
    VGAE_train_dataset = VGAEDataset(adj_list[:train_size],feature_matrix_list[:train_size])
    VGAE_valid_dataset = VGAEDataset(adj_list[train_size:],feature_matrix_list[train_size:])
    print('VGAE train size:',train_size)
    print('VGAE valid size:',val_size)
    VGAE_train_loader = DataLoader(VGAE_train_dataset,batch_size=32,shuffle=True)
    VGAE_val_loader = DataLoader(VGAE_valid_dataset,batch_size=32,shuffle=False)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.999), eps=1e-08)
    epochs = args.VGAE_train_epochs
    for epoch in range(1, epochs + 1):
        loss_epoch = []
        Z = []
        model.train()
        for adj, ops in VGAE_train_loader:
            optimizer.zero_grad()
            adj, ops = adj.cuda(), ops.cuda()
            # preprocessing
            adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])  # 邻接矩阵A变成了 A+AT
            # forward
            ops_recon, adj_recon, mu, logvar = model(ops, adj.to(torch.long))

            # ops_recon：预测特征矩阵[B,N,N]
            # adj_recon:预测邻接矩阵[B,N,N]
            # VGAE输出的z的均值[B,N,embedding_dim]
            # VGAE输出的z的方差[B,N,embedding_dim]
            # predict_vale[B,1]

            Z.append(mu)
            adj_recon, ops_recon = prep_reverse(adj_recon, ops_recon)  # 把预测出的特征矩阵和邻接矩阵还原成上三角形式
            adj, ops = prep_reverse(adj, ops)  # 原始矩阵还原成上三角形式
            ops = ops.float()
            adj = adj.float()
            loss = VAEReconstructed_Loss(**cfg['loss'])((ops_recon, adj_recon), (ops, adj), mu, logvar)  # 计算损失（交叉熵+KL散度）
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            loss_epoch.append(loss.item())

        print('epoch {}: total_loss: {:.5f} '.format(epoch, loss.item()))

        # 模型评估
        if epoch % 100 == 0:
            print('Evaluate on valid data')
            with torch.no_grad():
                model.eval()
                correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave, acc_ave = 0, 0, 0, 0, 0

                for adj, ops in VGAE_val_loader:
                    adj, ops = adj.cuda(), ops.cuda()
                    # preprocessing
                    adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
                    # forward
                    ops_recon, adj_recon, mu, logvar = model(ops, adj.to(torch.long))
                    # reverse preprocessing
                    adj_recon, ops_recon = prep_reverse(adj_recon, ops_recon)
                    adj, ops = prep_reverse(adj, ops)
                    correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj = get_accuracy(
                        (ops_recon, adj_recon), (ops, adj))
                    correct_ops_ave += correct_ops * len(adj) / val_size
                    mean_correct_adj_ave += mean_correct_adj * len(adj) / val_size
                    mean_false_positive_adj_ave += mean_false_positive_adj * len(adj) / val_size
                    correct_adj_ave += correct_adj * len(adj) / val_size

            print(
                'validation set: acc_ops:{0:.4f}, mean_corr_adj:{1:.4f}, mean_fal_pos_adj:{2:.4f}, acc_adj:{3:.4f}'.format(
                    correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave))
        save_checkpoint_vae(model, optimizer, epoch, sum(loss_epoch)/len(loss_epoch), args.dim, args.name, args.dropout, args.seed)


def pretraining_predictor(adj_list, feature_matrix_list, valid_accuarcy, model, predictor, cfg, args):
    data_size = len(adj_list)
    g = torch.Generator().manual_seed(42)
    indices = torch.randperm(data_size,generator=g)
    train_size = int(5 / 6 * data_size)
    val_size = int(1 / 6 * data_size)
    train_idx = indices[:train_size]
    val_idx = indices[-val_size:]
    train_adj = [adj_list[i] for i in train_idx]
    train_feat = [feature_matrix_list[i] for i in train_idx]
    train_val = [valid_accuarcy[i] for i in train_idx]

    val_adj = [adj_list[i] for i in val_idx]
    val_feat = [feature_matrix_list[i] for i in val_idx]
    val_val = [valid_accuarcy[i] for i in val_idx]
    tr_adj_list, tr_feature_matrix_list, tr_val = expand_dataset(train_adj,train_feat,train_val)
    Pre_train_dataset = PredictorDataset(tr_adj_list, tr_feature_matrix_list, tr_val)
    Pre_val_dataset = PredictorDataset(val_adj,val_feat,val_val)
    print(f'Train size: {len(Pre_train_dataset)}')
    print(f'Val size: {len(Pre_val_dataset)}')

    Pre_trian_loader = DataLoader(Pre_train_dataset, batch_size=64, shuffle=True)
    Pre_val_loader = DataLoader(Pre_val_dataset, batch_size=64, shuffle=False)
    criterion = RankingLoss()
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=3e-4, weight_decay=3e-4)
    epochs = 100
    model.load_state_dict(torch.load(os.path.join('pretrained/dim-{}'.format(args.dim), 'model-HAM10000.pt'))['model_state'])
    model.eval()
    best_metric = -1.0
    patience = 5
    patience_counter = 0
    for epoch in range(1, epochs + 1):
        predictor.train()
        total_loss = 0
        targets = []
        predictions = []
        for adj, ops, val in Pre_trian_loader:
            adj, ops, val = adj.cuda(), ops.cuda(), val.cuda()
            adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
            with torch.no_grad():
                emb, _ = model._encoder(ops, adj.to(torch.long))
            emb = emb.reshape(emb.size(0), -1)
            predict_value = predictor(emb)
            targets.extend(val.detach().cpu().view(-1).tolist())
            predictions.extend(predict_value.detach().cpu().view(-1).tolist())
            #loss = F.mse_loss(predict_value.squeeze(), val)
            loss = criterion(predict_value.squeeze(), val)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(predictor.parameters(), 5)
            optimizer.step()
            total_loss += loss.item()
        pair_acc = pairwise_accuracy(targets, predictions)
        print('epoch {}  predictor loss: {:.5f}  pa: {:.5f}'.format(epoch, total_loss/len(Pre_trian_loader), pair_acc))

        if epoch % 10 == 0:
            targets = []
            predictions = []
            with torch.no_grad():
                predictor.eval()
                for adj, ops, val in Pre_val_loader:
                    adj, ops, val = adj.cuda(), ops.cuda(), val.cuda()
                    adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
                    emb, _ = model._encoder(ops, adj.to(torch.long))
                    emb = emb.reshape(emb.size(0), -1)
                    predict_value = predictor(emb)
                    targets.extend(val.detach().cpu().view(-1).tolist())
                    predictions.extend(predict_value.detach().cpu().view(-1).tolist())
            pair_acc = pairwise_accuracy(targets, predictions)
            pearson_r, spearman_rho, kendall_tau = evaluate_predictor_metrics(targets, predictions)
            print(
                f"valid pa: {pair_acc:.5f} | "
                f"pearson: {pearson_r:.5f} | "
                f"spearman: {spearman_rho:.5f} | "
                f"kendall: {kendall_tau:.5f}"
            )
            if pair_acc > best_metric:
                best_metric = pair_acc
                patience_counter = 0
                torch.save({
                    "epoch": epoch,
                    "predictor_state": predictor.state_dict(),
                    "best_valid_pa": best_metric,
                }, "best_predictor.pt")

                print(f"save best model. valid pa = {best_metric:.5f}")

def Pretrained_Encoder_Predictor_Decoder(adj_list, feature_matrix_list, valid_accuracy, model ,cfg, args):
    data_size = len(adj_list)
    train_size = int(0.5 * data_size)
    indices = torch.randperm(data_size)
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]
    train_adj = [adj_list[i] for i in train_idx]
    train_feat = [feature_matrix_list[i] for i in train_idx]
    train_val = [valid_accuracy[i] for i in train_idx]

    val_adj = [adj_list[i] for i in val_idx]
    val_feat = [feature_matrix_list[i] for i in val_idx]
    val_val = [valid_accuracy[i] for i in val_idx]
    # 架构增强
    train_adj_list, train_feature_matrix_list, train_val = expand_dataset(train_adj, train_feat, train_val)
    VGAE_train_dataset = VGAEDataset(train_adj_list, train_feature_matrix_list, train_val)
    VGAE_valid_dataset = VGAEDataset(val_adj, val_feat, val_val)
    val_size = len(VGAE_valid_dataset)
    print('VGAE origin train size:', train_size)
    print("VGAE Train size:", len(VGAE_train_dataset))
    print("VGAE Val size:", val_size)
    train_loader = DataLoader(VGAE_train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(VGAE_valid_dataset, batch_size=64, shuffle=False)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = RankingLoss()
    epochs = 1000

    for epoch in range(1, epochs + 1):
        loss_epoch = []
        Z = []
        model.train()
        targets = []
        predictions = []
        for adj, ops, val in train_loader:
            optimizer.zero_grad()
            adj, ops, val = adj.cuda(), ops.cuda(), val.cuda()
            # preprocessing
            adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])  # 邻接矩阵A变成了 A+AT
            # forward
            ops_recon, adj_recon, mu, logvar, predict_value = model(ops, adj.to(torch.long))

            targets += val.data.squeeze().tolist()
            predictions += predict_value.data.squeeze().tolist()

            # ops_recon：预测特征矩阵[B,N,N]
            # adj_recon:预测邻接矩阵[B,N,N]
            # VGAE输出的z的均值[B,N,embedding_dim]
            # VGAE输出的z的方差[B,N,embedding_dim]
            # predict_vale[B,1]

            Z.append(mu)
            adj_recon, ops_recon = prep_reverse(adj_recon, ops_recon)  # 把预测出的特征矩阵和邻接矩阵还原成上三角形式
            adj, ops = prep_reverse(adj, ops)  # 原始矩阵还原成上三角形式
            ops = ops.float()
            adj = adj.float()
            loss_1 = VAEReconstructed_Loss(**cfg['loss'])((ops_recon, adj_recon), (ops, adj), mu, logvar)  # 计算损失（交叉熵+KL散度）
            #loss_2 = F.mse_loss(predict_value.squeeze(), val)
            loss_2 = criterion(predict_value.squeeze(), val)
            loss = loss_1 + args.lambda_pred * loss_2
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            loss_epoch.append(loss.item())
        pair_acc = pairwise_accuracy(targets, predictions)
        if epoch % 100 == 0:
            print('epoch {}: total_loss: {:.5f} | VGAEloss: {:.5f} | rankingloss: {:.5f} | pa: {:.5f}'.format(epoch, loss.item(),loss_1.item(),loss_2.item(),pair_acc))

        # 模型评估
        if epoch % 100 == 0:
            print('Evaluate on valid data')
            with torch.no_grad():
                model.eval()
                correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave, acc_ave = 0, 0, 0, 0, 0
                targets = []
                predictions = []
                for adj, ops, val in val_loader:
                    adj, ops, val = adj.cuda(), ops.cuda(), val.cuda()
                    # preprocessing
                    adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
                    # forward
                    ops_recon, adj_recon, mu, logvar, predict_value = model(ops, adj.to(torch.long))
                    # reverse preprocessing
                    adj_recon, ops_recon = prep_reverse(adj_recon, ops_recon)
                    adj, ops = prep_reverse(adj, ops)
                    correct_ops, mean_correct_adj, mean_false_positive_adj, correct_adj = get_accuracy(
                        (ops_recon, adj_recon), (ops, adj))
                    correct_ops_ave += correct_ops * len(val) / val_size
                    mean_correct_adj_ave += mean_correct_adj * len(val) / val_size
                    mean_false_positive_adj_ave += mean_false_positive_adj * len(val) / val_size
                    correct_adj_ave += correct_adj * len(val) / val_size
                    targets += val.data.squeeze().tolist()
                    predictions += predict_value.data.squeeze().tolist()
            pair_acc = pairwise_accuracy(targets, predictions)

            print(
                'validation set: acc_ops:{0:.4f}, mean_corr_adj:{1:.4f}, mean_fal_pos_adj:{2:.4f}, acc_adj:{3:.4f}, pa:{4:.4f}'.format(
                    correct_ops_ave, mean_correct_adj_ave, mean_false_positive_adj_ave, correct_adj_ave, pair_acc))


def predictor_infer(Pre_infer_dataloader, step, model, predictor, cfg, args):
    # 状态加载
    predictor.load_state_dict(
        torch.load('best_predictor.pt')['predictor_state'])
    model.load_state_dict(
        torch.load(os.path.join('pretrained/dim-{}'.format(args.dim), 'model-HAM10000.pt'))['model_state'])
    model.eval() # VGAE
    predictor.eval()
    new_adj_list = []
    new_ops_list = []
    new_feature_matrix_list = []
    for adj,ops in Pre_infer_dataloader:
        adj, ops, = adj.cuda(), ops.cuda()
        # preprocessing
        adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
        predictor.zero_grad()
        with torch.no_grad():
            emb, _ = model._encoder(ops, adj.to(torch.long))
        emb = emb.reshape(emb.size(0), -1)
        new_emb = predictor.generate_new_arch(emb, step)
        with torch.no_grad():
            new_emb = new_emb.reshape(-1, 8, args.dim)
            new_ops_recon, new_adj_recon = model.decoder(new_emb)

        new_feature_matrix = new_ops_recon.detach().cpu()  # op:(B,N,num_ops) 此处N=7
        new_adj = new_adj_recon.detach().cpu()  # ad:(B,7,7)
        for b in range(new_adj.size(0)):
            ad_decode = (new_adj[b] > 0.5).int().triu(1)  # 把预测出来的邻接矩阵转化为上三角形式，如果元素值>0.5,则两个节点之间有边
            # 删除孤立节点
            ad_decode = prune_isolated_nodes(ad_decode)
            # 保证input一定可达output
            ad_decode = make_reachable_from_input_to_output(ad_decode)
            # 尝试删边
            ad_decode = limit_edges_by_sampling(ad_decode, max_edges=12, input_node=0, output_node=7)

            ad_decode = prune_isolated_nodes(ad_decode)

            new_adj_list.append(ad_decode)
            max_idx = []
            for i in range(8):
                if i == 0:
                    max_idx.append(torch.tensor(0))
                elif i == 7:
                    max_idx.append((torch.tensor(10)))
                else:
                    ops_logits = new_feature_matrix[b, i, 1:-1]
                    j = decode_uncertainty(ops_logits,gap_threshold=0.1)
                    #j = torch.argmax(new_feature_matrix[b, i, 1:-1], dim=-1).item()
                    max_idx.append(j + 1)
            max_idx = torch.tensor(max_idx, dtype=torch.long)  # (7,)
            new_ops_list.append(max_idx)
            one_hot = torch.zeros_like(new_feature_matrix[b])
            for i in range(one_hot.shape[0]):
                one_hot[i][max_idx[i]] = 1
            new_feature_matrix_list.append(one_hot)
    return new_adj_list, new_ops_list, new_feature_matrix_list


def evolution_search(infer_dataloader, model, predictor, cfg, args, num_children, num_generations, topk):
    # 状态加载
    predictor.load_state_dict(
        torch.load('best_predictor.pt')['predictor_state'])
    model.load_state_dict(
        torch.load(os.path.join('pretrained/dim-{}'.format(args.dim), 'model-HAM10000.pt'))['model_state'])
    model.eval()
    predictor.eval()
    arch_emb = []
    score = []
    new_ops_list = []
    new_adj_list = []
    new_feature_matrix_list = []
    with torch.no_grad():
        for adj, ops in infer_dataloader:
            adj, ops, = adj.cuda(), ops.cuda()
            # preprocessing
            adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
            emb, _ = model._encoder(ops, adj)
            emb = emb.reshape(emb.size(0), -1)
            predict_score = predictor(emb)
            score.append(predict_score)
            arch_emb.append(emb) # [B, 128]

    arch_emb = torch.cat(arch_emb,dim=0)
    score = torch.cat(score,dim=0).view(-1)
    sorted_indices = torch.argsort(score, descending=True)
    population = arch_emb[sorted_indices[:topk]] # 选定初始种群
    population_score = score[sorted_indices[:topk]]

    # 锦标赛选取父代
    for gen in range(num_generations):
        children = []
        for _ in range(num_children):
            p1 = tournament_select(population,population_score,k=5)
            p2 = tournament_select(population,population_score,k=5)
            child = generate_child(p1, p2, sigma_choice=(0.2,0.3,0.4), mutation_prob=0.8)
            children.append(child.unsqueeze(0))
        children = torch.cat(children,dim=0)

        with torch.no_grad():
            child_score = predictor(children).view(-1)

        all_pop = torch.cat([population,children],dim=0)
        all_score = torch.cat([population_score,child_score],dim=0)

        idx = torch.argsort(all_score, descending=True)[:topk]
        population = all_pop[idx]
        population_score = all_score[idx]
    population = population.reshape(-1, 8, args.dim)
    evo_ops_recon, evo_adj_recon = model.decoder(population)
    evo_feature_matrix = evo_ops_recon.detach().cpu()
    evo_adj = evo_adj_recon.detach().cpu()

    for b in range(evo_adj.size(0)):
        ad_decode = (evo_adj[b] > 0.5).int().triu(1)  # 把预测出来的邻接矩阵转化为上三角形式，如果元素值>0.5,则两个节点之间有边
        # 删除孤立节点
        ad_decode = prune_isolated_nodes(ad_decode)
        # 保证input一定可达output
        ad_decode = make_reachable_from_input_to_output(ad_decode)
        # 尝试删边
        ad_decode = limit_edges_by_sampling(ad_decode, max_edges=12, input_node=0, output_node=7)

        ad_decode = prune_isolated_nodes(ad_decode)

        new_adj_list.append(ad_decode)
        max_idx = []
        for i in range(8):
            if i == 0:
                max_idx.append(torch.tensor(0))
            elif i == 7:
                max_idx.append((torch.tensor(10)))
            else:
                #j = torch.argmax(evo_feature_matrix[b, i, 1:-1], dim=-1).item()
                ops_logits = evo_feature_matrix[b, i, 1:-1]
                j = decode_uncertainty(ops_logits, gap_threshold=0.1)
                max_idx.append(j + 1)
        max_idx = torch.tensor(max_idx, dtype=torch.long)  # (7,)
        new_ops_list.append(max_idx)
        one_hot = torch.zeros_like(evo_feature_matrix[b])
        for i in range(one_hot.shape[0]):
            one_hot[i][max_idx[i]] = 1
        new_feature_matrix_list.append(one_hot)
    return new_adj_list, new_ops_list, new_feature_matrix_list

def Memetic_Evolutionary_Search(infer_dataloader, model, predictor, step, cfg, args, num_children, num_generations, topk):
    # 状态加载
    predictor.load_state_dict(
        torch.load('best_predictor.pt')['predictor_state'])
    model.load_state_dict(
        torch.load(os.path.join('pretrained/dim-{}'.format(args.dim), 'model-HAM10000.pt'))['model_state'])
    model.eval()
    predictor.eval()
    population = []
    fitness = []
    new_ops_list = []
    new_adj_list = []
    new_feature_matrix_list = []
    with torch.no_grad():
        for adj, ops in infer_dataloader:
            adj, ops, = adj.cuda(), ops.cuda()
            # preprocessing
            adj, ops, prep_reverse = preprocessing(adj, ops, **cfg['prep'])
            emb, _ = model._encoder(ops, adj)
            emb = emb.reshape(emb.size(0), -1)
            predict_score = predictor(emb)
            fitness.append(predict_score)
            population.append(emb)  # [B, 128]
    fitness = torch.cat(fitness, dim=0).view(-1)
    population = torch.cat(population, dim=0)
    # 锦标赛选取父代
    for gen in range(num_generations):
        children = []
        for _ in range(num_children):
            p1 = tournament_select(population, fitness, k=5)
            p2 = tournament_select(population, fitness, k=5)
            child = generate_child(p1, p2, sigma_choice=(0.2, 0.3, 0.4), mutation_prob=0.8)
            children.append(child.unsqueeze(0))
        children = torch.cat(children, dim=0)

        with torch.no_grad():
            child_score = predictor(children).view(-1)
        ga_children = predictor.generate_new_arch(children, step)
        with torch.no_grad():
            ga_child_score = predictor(ga_children).view(-1)

        all_pop = torch.cat([population, children, ga_children], dim=0)
        all_score = torch.cat([fitness, child_score, ga_child_score], dim=0)

        num_parents = population.size(0)
        num_children = children.size(0)
        num_ga = ga_children.size(0)

        idx = torch.argsort(all_score, descending=True)[:topk]
        parent_count = (idx < num_parents).sum().item()
        child_count = ((idx >= num_parents) & (idx < num_parents + num_children)).sum().item()
        ga_count = (idx >= num_parents + num_children).sum().item()
        print(
            f"Generation {gen + 1}: "
            f"Best={all_score[idx].max().item():.4f}, "
            f"Mean={all_score[idx].mean().item():.4f}, "
            f"Parents={parent_count}, "
            f"Children={child_count}, "
            f"GA-Children={ga_count}")
        population = all_pop[idx]
        fitness = all_score[idx]
    population = population.reshape(-1, 8, args.dim)
    evo_ops_recon, evo_adj_recon = model.decoder(population)
    evo_feature_matrix = evo_ops_recon.detach().cpu()
    evo_adj = evo_adj_recon.detach().cpu()
    for b in range(evo_adj.size(0)):
        ad_decode = (evo_adj[b] > 0.5).int().triu(1)  # 把预测出来的邻接矩阵转化为上三角形式，如果元素值>0.5,则两个节点之间有边
        # 删除孤立节点
        ad_decode = prune_isolated_nodes(ad_decode)
        # 保证input一定可达output
        ad_decode = make_reachable_from_input_to_output(ad_decode)
        # 尝试删边
        ad_decode = limit_edges_by_sampling(ad_decode, max_edges=12, input_node=0, output_node=7)

        ad_decode = prune_isolated_nodes(ad_decode)

        new_adj_list.append(ad_decode)
        max_idx = []
        for i in range(8):
            if i == 0:
                max_idx.append(torch.tensor(0))
            elif i == 7:
                max_idx.append((torch.tensor(10)))
            else:
                #j = torch.argmax(evo_feature_matrix[b, i, 1:-1], dim=-1).item()
                ops_logits = evo_feature_matrix[b, i, 1:-1]
                j = decode_uncertainty(ops_logits, gap_threshold=0.1)
                max_idx.append(j + 1)
        max_idx = torch.tensor(max_idx, dtype=torch.long)  # (8,)
        new_ops_list.append(max_idx)
        one_hot = torch.zeros_like(evo_feature_matrix[b])
        for i in range(one_hot.shape[0]):
            one_hot[i][max_idx[i]] = 1
        new_feature_matrix_list.append(one_hot)
    return new_adj_list, new_ops_list, new_feature_matrix_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Pretraining')
    parser.add_argument("--seed", type=int, default=1, help="random seed")
    parser.add_argument('--cfg', type=int, default=4,
                        help='configuration (default: 4)')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='decoder implicit regularization (default: 0.3)')
    parser.add_argument('--normalize', action='store_true', default=True,
                        help='use input normalization')
    parser.add_argument('--input_dim', type=int, default=8)  # 算子种类
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--dim', type=int, default=16,
                        help='feature dimension (default: 16)')
    parser.add_argument('--hops', type=int, default=5)
    parser.add_argument('--mlps', type=int, default=2)
    parser.add_argument('--latent_points', type=int, default=10000,
                        help='latent points for validaty check (default: 10000)')
    parser.add_argument('--lambda_pred', type=float, default=60.0)
    parser.add_argument('--predictor_layers', type=int, default=3)
    parser.add_argument('--predictor_hidden_size', type=int, default=50)
    parser.add_argument('--predictor_dropout', type=float, default=0.1)
    parser.add_argument('--generate_archs', type=int, default=1000)  # 600
    parser.add_argument('--supernet_train_epochs', type=int, default=50)  # 30
    parser.add_argument('--VGAE_train_epochs', type=int, default=1000)  # 1000
    parser.add_argument('--topk', type=int, default=300)  # zero-cost candidate archs
    parser.add_argument('--controller_new_archs', type=int, default=100)  # 300
    parser.add_argument('--child_epochs', type=int, default=4)  # 5
    parser.add_argument('--image_size', type=int, default=160)
    parser.add_argument('--learning_rate', type=float, default=0.025)  # 3e-4
    parser.add_argument('--weight-decay', type=float, default=3e-4, help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    args = parser.parse_args()


    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cfg = configs[args.cfg]
    # adj_list, ops_list, feature_matrix_list = generate_arch(10)
    # val = [0.9,0.6,0.78,0.87,0.93,0.54,0.78,0.64,0.72,0.79]

    adj_list, ops_list, feature_matrix_list = generate_arch(10)
    val = torch.tensor([0.9, 0.76, 0.82, 0.8, 0.5, 0.4, 0.56, 0.67, 0.72, 0.67])
    infer_dataset = VGAEDataset(adj_list, feature_matrix_list, val)
    infer_dataloader = DataLoader(infer_dataset, batch_size=len(infer_dataset), shuffle=False, pin_memory=True)
    step = 1
    VGAE_model = Model(input_dim=args.input_dim,
                       hidden_dim=args.hidden_dim,
                       latent_dim=args.dim,
                       num_hops=args.hops,
                       num_mlp_layers=args.mlps,
                       dropout=args.dropout,
                       predictor_layers=args.predictor_layers,
                       predictor_hidden_size=args.predictor_hidden_size,
                       predictor_dropout=args.predictor_dropout, **cfg['GAE']).cuda()
    new_ops_list, new_adj_list = VGAE_infer(infer_dataloader, step, VGAE_model,cfg)
    print(len(new_ops_list))
    print(new_ops_list[0])
    print(new_adj_list[0])






