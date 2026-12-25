import torch
import random

def latent_uniform_crossover(z1, z2):
    mask = torch.rand_like(z1) < 0.5
    return torch.where(mask, z1, z2)

def latent_blend_crossover(z1, z2, alpha_low = -0.25, alpha_high = 1.25):
    alpha = torch.empty(1, device=z1.device).uniform_(alpha_low, alpha_high)
    return alpha * z1 + (1 - alpha) * z2


def latent_gaussian_mutation(z, sigma_choice=(0.2,0.3,0.4), prob=1.0):
    if random.random() < prob: # random.random()会生成0~1之间的随机数，用于控制变异概率
        sigma = random.choice(sigma_choice)
        z = z + sigma * torch.randn_like(z) # 加上高斯随机噪声
    return z

def node_level_crossover(z1, z2, crossover_prob=0.5):
    z1 = z1.reshape(8, -1)
    z2 = z2.reshape(8, -1)
    child = z1.clone()
    mask = torch.rand(z1.size(0) - 2, 1, device=z1.device) < crossover_prob # 随机生成形状为[6,1]的张量
    child[1:-1] = torch.where(mask, z1[1:-1], z2[1:-1]) # 只交换中间节点的表示
    child = child.reshape(-1)
    return child

def generate_child(z1, z2, sigma_choice=(0.05,0.1,0.2), mutation_prob=0.8):
    #z_child = latent_blend_crossover(z1, z2, alpha_low, alpha_high)
    z_child = node_level_crossover(z1, z2)
    z_child = latent_gaussian_mutation(z_child, sigma_choice=sigma_choice, prob=mutation_prob)
    return z_child