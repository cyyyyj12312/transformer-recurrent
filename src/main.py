import torch
import torch.nn as nn
from torch.optim import AdamW
from matplotlib import pyplot as plt
from trans import make_model,make_std_mask,subsequent_mask
from load_data import load_data
import numpy as np
import random
from pathlib import Path

def manual_batch_generator(data, batch_size, shuffle=True):

    num_samples = len(data[1])
    batch_num = num_samples // batch_size
    indices = list(range(num_samples))

    if shuffle:
        random.shuffle(indices)

    for idx in range(batch_num):

        batch_indices = indices[idx*batch_size:(idx+1)*batch_size]

        batch_src = [data[0][i] for i in batch_indices]
        batch_tgt = [data[1][i] for i in batch_indices]

        yield batch_src, batch_tgt

def calculate_precision_recall_f1(hypotheses, references):
    """计算词汇级的精确率、召回率、F1分数"""
    precisions = []
    recalls = []
    f1_scores = []

    for hyp, ref in zip(hypotheses, references):


        if len(hyp) == 0:
            continue


        value_to_remove = [0, 1, 2]
        hyp = [x for x in hyp.tolist() if x not in value_to_remove]
        ref = [x for x in ref.tolist() if x not in value_to_remove]
        # 计算重叠词汇
        hyp_set = set(hyp)
        hyp_set.discard(3)
        ref_set = set(ref)

        overlap = hyp_set & ref_set
        precision = len(overlap) / len(hyp) if len(hyp) > 0 else 0
        recall = len(overlap) / len(ref)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return np.mean(precisions),np.mean(recalls),np.mean(f1_scores)


def train(net, train_data,vali_data,num_epochs,device='cpu'):
    model.train()
    train_loss_list = []

    vali_pre_list = []
    vali_recal_list = []
    vali_f1_list = []
    pad_token = 0
    for i in range(num_epochs):
        total_loss = 0
        j = 0
        for src,tgt in dataloader(train_data,batch_size=batch_size,shuffle=True):
            src = torch.tensor(src,device=device)
            tgt = torch.tensor(tgt,dtype=torch.long,device=device)
            optimizer.zero_grad()
            src_mask = (src != pad_token).unsqueeze(1).to(device)  # [batch_size, 1, src_len]
            tgt_mask = make_std_mask(tgt, pad_token).to(device)   # [batch_size, tgt_len, tgt_len]

            # 前向传播
            output = model(src, tgt[:, :-1], src_mask, tgt_mask[:, :-1, :-1])
            # 计算损失 - 预测下一个词
            loss = criterion(output.contiguous().view(-1, output.size(-1)),
                             tgt[:, 1:].contiguous().view(-1))

            loss.backward()
            # 梯度裁剪 (防止梯度爆炸)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # 优化器步进
            optimizer.step()
            total_loss += loss.item()
            j+=1
            print("epoch-batch", i,j)

        print("epoch:",i,"loss",total_loss / j)

        train_loss_list.append(total_loss / j)
        pre,recal,f1 = test(net, vali_data,batch_size,device)


        vali_pre_list.append(pre)
        vali_recal_list.append(recal)
        vali_f1_list.append(f1)
    return train_loss_list, vali_pre_list, vali_recal_list, vali_f1_list


def test(model,data,batch_size,device):
    """测试模型性能"""
    model.eval()
    pad_token = 0
    precision = 0
    recal = 0
    f1 = 0
    num = 0

    with torch.no_grad():
        for src,tgt in dataloader(data,batch_size=batch_size,shuffle=True):
            num += 1
            print("test:",num)
            src = torch.tensor(src,device=device)
            src_mask = (src != pad_token).unsqueeze(1).to(device)
            tgt = torch.tensor(tgt,dtype=torch.long,device=device)

            prediction = batch_greedy_decode(model, src,src_mask,125, start_symbol=1, end_symbol=2,device=device)
            p, r, f = calculate_precision_recall_f1(prediction, tgt)

            precision += p
            recal += r
            f1 += f

    precision = precision / num
    recal = recal / num
    f1 = f1/num

    return precision, recal, f1

def save_model(path):
    """保存模型"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_loss_list,
        'val_precision':vali_pre_list,
        'val_racall':vali_recal_list,
        'val_f1':vali_f1_list,
        'epoch': len(train_loss_list)
    }, path)

def load_model(self, path):
    """加载模型"""
    checkpoint = torch.load(path, map_location=self.device)
    self.model.load_state_dict(checkpoint['model_state_dict'])
    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    self.train_losses = checkpoint['train_losses']
    self.val_losses = checkpoint['val_losses']
    print(f"模型已加载，训练到第 {checkpoint['epoch']} 个epoch")


def batch_greedy_decode(model, src, src_mask, max_len, start_symbol, end_symbol, device):
    """
    支持动态结束的批次贪婪解码
    """
    batch_size = src.size(0)
    src = src.to(device)

    # 编码
    memory = model.encode(src, src_mask)

    # 初始化
    ys = torch.ones(batch_size, 1).fill_(start_symbol).long().to(device)
    completed = torch.zeros(batch_size, dtype=torch.bool).to(device)

    for i in range(max_len - 1):
        # 如果所有序列都完成，提前结束
        if completed.all():
            break
        tgt_mask = subsequent_mask(ys.size(1)).to(device)
        # 解码
        out = model.decode(memory, src_mask,ys,tgt_mask)

        # 预测
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)

        # 对于已完成的序列，保持结束符；未完成的序列添加新词
        next_word[completed] = 0

        # 添加到序列
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)

        # 更新完成状态
        completed = completed | (next_word == end_symbol)

    return ys

def greedy_decode_batch(model, src, src_mask,max_len, start_symbol,end_token, device):

    batch_size = src.size(0)
    # 编码源序列
    memory = model.encode(src, src_mask)

    # 初始化目标序列 [batch_size, 1]
    ys = torch.ones(batch_size, 1).fill_(start_symbol).long().to(device)
    for i in range(max_len - 1):
        tgt_mask = subsequent_mask(ys.size(1)).to(device)
        # 解码
        out = model.decode(memory, src_mask,ys,tgt_mask)

        # 获取最后一个时间步的预测 [batch_size, vocab_size]
        prob = model.generator(out[:, -1])

        # 贪婪选择 [batch_size]
        _, next_word = torch.max(prob, dim=1)

        # 添加到序列中 [batch_size, current_len+1]
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)

        # 检查是否所有序列都生成了结束符
        # 假设结束符为2
        if (next_word == end_token).all():
            break

    return ys

batch_size = 64
train_data, vali_data, test_data = load_data()
dataloader = manual_batch_generator
src_vocab_size = 10000  # 假设源语言词汇表大小为10000
tgt_vocab_size = 10000  # 假设目标语言词汇表大小为10000

model = make_model(src_vocab_size, tgt_vocab_size,N=4,d_model=512,d_ff=1024,num_heads=8,dropout=0.1,device='cuda')
optimizer = AdamW(
            model.parameters(),
            lr=0.02,
            betas=(0.9,0.999),
            eps=1e-8,
            weight_decay=0.01,
            amsgrad=False
        )

criterion = nn.CrossEntropyLoss(ignore_index=0,label_smoothing=0.1)

train_loss_list, vali_pre_list, vali_recal_list, vali_f1_list = train(model,train_data,vali_data,num_epochs=10,device='cuda')
x = np.arange(1, len(train_loss_list) + 1).astype(dtype=np.int32)
plt.plot(x, np.array(train_loss_list), label=f"train_loss", linewidth=1.5)
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.show()
current_file = Path(__file__).resolve()
path1 = current_file.parent.parent / 'result' / 'loss.png'
plt.savefig(path1)


x = np.arange(1, len(vali_pre_list) + 1).astype(dtype=np.int32)
plt.plot(x, np.array(vali_pre_list), label=f"vali_pre", linewidth=1.5)
plt.plot(x, np.array(vali_recal_list), label=f"vali_recal", linewidth=1.5)
plt.plot(x, np.array(vali_f1_list), label=f"vali_f1", linewidth=1.5)
plt.xlabel('epoch')
plt.ylabel('score')
plt.legend()
plt.show()
current_file = Path(__file__).resolve()
path2 = current_file.parent.parent / 'result' / 'vali_score.png'
plt.savefig(path2)

precision, recal, f1 = test(model,test_data,batch_size,device='cuda')
print("测试集精确率",precision,"召回率", recal,"f1", f1)


