import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy



# 自注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads,device):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        # 每个头的维度
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        # 查 键 值 输 4个线性层
        self.linears = nn.ModuleList([copy.deepcopy(
            nn.Linear(d_model, d_model)) for _ in range(4)])
        self.linears.to(device)

    def attention(self, query, key, value, mask=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        p_attn = F.softmax(scores, dim=-1)
        return torch.matmul(p_attn, value), p_attn

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        # 分别处理 Q, K, V

        query = self.linears[0](query)  # 线性变换
        query = query.view(nbatches, -1, self.num_heads, self.d_k)  # 重塑形状
        query = query.transpose(1, 2)  # 调整维度顺序

        key = self.linears[1](key)
        key = key.view(nbatches, -1, self.num_heads, self.d_k)
        key = key.transpose(1, 2)

        value = self.linears[2](value)
        value = value.view(nbatches, -1, self.num_heads, self.d_k)
        value = value.transpose(1, 2)



        x, self.attn = self.attention(query, key, value, mask=mask)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.num_heads * self.d_k)
        return self.linears[-1](x)


# 位置逐元素前馈层
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


# 编码器层
class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList([copy.deepcopy(SublayerConnection(d_model, dropout)) for _ in range(2)])
        self.size = d_model

    def forward(self, x, mask):
        # 多头注意力层和残差层归一
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        # 位置逐元素前馈层和残差层归一
        return self.sublayer[1](x, self.feed_forward)


# 子层连接
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = nn.LayerNorm(size) # 层归一
        self.dropout = nn.Dropout(dropout) # dropout正则化

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


# 编码器
class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# 解码器层
class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = d_model
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList([copy.deepcopy(SublayerConnection(d_model, dropout)) for _ in range(3)])

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


# 解码器
class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(N)])
        self.norm = nn.LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


# 完整的Transformer模型
class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        output = self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)
        logits = self.generator(output)
        return logits

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


# 生成器
class Generator(nn.Module):
    def __init__(self, d_model, vocab_size):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return F.log_softmax(self.proj(x), dim=-1)


# 嵌入层
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


# 编码器-解码器堆叠
def make_model(src_vocab, tgt_vocab, N, d_model, d_ff, num_heads, dropout,device='cpu'):
    c = copy.deepcopy
    attn = MultiHeadAttention(d_model, num_heads,device=device)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = Transformer(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab)
    )
    # 初始化参数
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model.to(device)


def make_std_mask(tgt, pad_token=0):
    """
    tgt: [batch_size, tgt_len]
    返回: [batch_size, tgt_len, tgt_len]
    """
    # 1. Padding mask
    tgt_mask = (tgt != pad_token).unsqueeze(1).to('cpu')   # [batch_size, 1, tgt_len]

    # 2. Subsequent mask (防止看到未来信息)
    seq_mask = subsequent_mask(tgt.size(-1)).to('cpu')  # [tgt_len, tgt_len]

    # 3. 结合两种mask
    tgt_mask = tgt_mask & seq_mask  # [batch_size, tgt_len, tgt_len]
    return tgt_mask


def subsequent_mask(size):
    """
    生成下三角矩阵，对角线及以下为True，以上为False
    """
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return subsequent_mask == 0





