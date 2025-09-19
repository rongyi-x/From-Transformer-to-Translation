#coding=utf-8
import torch
import torch.nn as nn
import math


# 1.创建 InputEmbeddings/OutputEmbeddings 句子 -> 单词 -> 特征 shape: (vocab_size, d_model)
class InputEmbeddings(nn.Module):
    # 词汇表的大小vocab_size, 词汇特征长度d_model
    def __init__(self, d_model: int, vocab_size: int,):
        super(InputEmbeddings, self).__init__()
        self.vocab_size = vocab_size
        self.d_molde = d_model

        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        # 返回的是句子x中每个单词的特征, 原始论文中乘了一个根号dk
        return self.embedding(x) * math.sqrt(self.d_molde)


# 2.构建PositionalEncoding对一个句子中的单词位置进行编码
class PositionalEncoding(nn.Module):
    # 句子最大长度seq_len, 位置编码长度d_model, 防止过拟合dropout,
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super(PositionalEncoding, self).__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        # 论文中的位置编码使用的是正弦和余弦编码的方式
        pe = torch.zeros(seq_len, d_model)

        # 创建二维张量 (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        # pe(pos, 2i) = sin(pos / (10000 ^ (2i / d_model)))
        # pe(pos, 2i+1) = cos(pos / (10000 ^ (2i / d_model)))
        # e^(2i * log(1/10000) / d_model) = e^log(1 / 10000)^(2i/d_model)) 取对数让值更稳定
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # pe: (seq_len, d_model) -> (1, seq_len, d_model) 增加一个维度对应batch_size
        pe = pe.unsqueeze(0)

        # 缓存pe：在训练中需要更新但不参加梯度计算
        self.register_buffer("pe", pe)

    def forward(self, x):
        # (Batch_Size, seq_len, d_model) 给句子添加上位置信息 dropout
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)

        return self.dropout(x)

# 3.transformer模块: 层归一化 layer normalization layer是对单独一个句子
# y =  (x - miu) * alpha / (sqrt(sigma^2 + epsilon)) + beta


class LayerNormalization(nn.Module):

    def __init__(self, features: int, eps: float = 10 ** -6):
        super(LayerNormalization, self).__init__()
        self.eps = eps

        # 设置为可学习参数
        self.alpha = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))

    def forward(self, x):
        # (Batch_Size, seq_len, d_model) 对特征维度也就是最后一个维度进行层归一化

        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)

        return (x - mean) * self.alpha / (std + self.eps) + self.beta


# 4.前馈层FeedForwardBlock
class FeedForwardBlock(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super(FeedForwardBlock, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


# 5.多头注意力 MultiHeadAttentionBlock
class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, d_model: int, h: int, dropout: float):
        super(MultiHeadAttentionBlock, self).__init__()

        self.d_model = d_model
        self.h = h

        assert d_model % h == 0, 'd_model is not divisible by h'
        # 每个头的特征
        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    # 静态方法
    @staticmethod
    def attention(query: torch.Tensor, key, value, mask, dropout: nn.Dropout):
        # query, key, value: (Batch_Size, h, seq_len, d_k)
        d_k = query.shape[-1]

        # (Batch_Size, h, seq_len, d_k) -> (Batch_Size, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-1, -2)) / math.sqrt(d_k)

        # 处理mask和dropout: mask是一个tensor矩阵 为0的地方代表不想计算
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)

        # 对最后一个特征维度做softmax
        attention_scores = attention_scores.softmax(dim=-1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        # (Batch_Size, h, seq_len, seq_len) -> (Batch_Size, h, seq_len, d_k)
        return (attention_scores @ value), attention_scores

    def forward(self, q: torch.Tensor, k, v, mask):
        # (Batch_Size, seq_len, d_model)
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        # 分特征: (Batch_Size, seq_len, d_model) -> (Batch_Size, seq_len, h, d_k)
        # 进行维度交换: -> (Batch_Size, h, seq_len, d_k) 让h个头也能看到整个句子
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        # 这里我们想要获得注意力分数进行可视化
        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        # 维度转换：(Batch_Size, h, seq_len, d_k) -> (Batch_Size, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        return self.w_o(x)


# 6.残差连接块: ResidualConnection
class ResidualConnection(nn.Module):

    def __init__(self, features: int, dropout: float):
        super(ResidualConnection, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        # 子层: sublayer 这里与原始论文不同选择先做归一化然后再连接(效果比原始论文好), 并且添加了dropout
        # 原始论文：self.norm(x + sublayer(x))
        return x + self.dropout(sublayer(self.norm(x)))


# 7.构建编码块: EncoderBlock
class EncoderBlock(nn.Module):

    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float):
        super(EncoderBlock, self).__init__()

        # 调用基本块
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout) for _ in range(2)
        ])

    def forward(self, x, src_mask):
        # lambda x: 表示输入x 输出 self.self_attention_block(x, x, x, src_mask)
        # 这是因为在残差块总sublayer的默认输入参数是x
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


# 8.构建编码器: Encoder 有n个layer 最后层归一化
class Encoder(nn.Module):

    def __init__(self, features: int, layers: nn.ModuleList):
        super(Encoder, self).__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)


# 9.构建解码块: 自注意力机制和交叉注意力机制是一个东西
class DecoderBlock(nn.Module):

    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, cross_attention_block:
    MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float):

        super(DecoderBlock, self).__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block

        # 三个残差连接
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout) for _ in range(3)
        ])


    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output,
                                                                                 encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feed_forward_block)

        return x


# 10.构建解码器Decoder
class Decoder(nn.Module):

    def __init__(self, features: int, layers: nn.ModuleList):
        super(Decoder, self).__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)


# 11.输出投影层ProjectionLayer
class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super(ProjectionLayer, self).__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # 使用log_softmax让训练更稳定
        # (Batch_Size, seq_len, d_model)
        x = self.proj(x)
        return x


# 12.构建简单Transformer的基本属性 可以在训练时调用
class Transformer(nn.Module):

    def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: InputEmbeddings,
                 tgt_embed: InputEmbeddings, src_pos: PositionalEncoding,
                 tgt_pos: PositionalEncoding, projection_layer: ProjectionLayer):

        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    # 这里不直接定义一个forward是因为方便中间调用与可视化 更倾向于将decoder encoder 等结果分开保存
    def encode(self, src, src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, encoder_output: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, tgt_mask: torch.Tensor):
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        return self.projection_layer(x)


# 13.给定transformer参数 构建自己任务需求的transformer
def build_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_len: int,
                      tgt_seq_len: int, d_model: int = 512, n: int = 6, h: int = 8,
                      dropout: float = 0.1, d_ff: int = 2048) -> Transformer:

    # 构建embedding层
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

    # 构建positional encoding layers层
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    # 创建encoder编码层 给每一层传参
    encoder_blocks = []
    for _ in range(n):

        # 编码器自注意力
        encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)

        # 前馈层
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)

        # 编码块
        encoder_block = EncoderBlock(d_model, encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    # 创建decoder解码层
    decoder_blocks = []
    for _ in range(n):

        # 解码器自注意力
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)

        # 解码器交叉注意力
        decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)

        # 前馈层
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)

        decoder_block = DecoderBlock(d_model, decoder_self_attention_block, decoder_cross_attention_block,
                                     feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    # 创建encoder和decoder
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

    # 创建投影层
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    # 创建transformer
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)

    # 初始化参数 均匀分布来初始化权重
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer



