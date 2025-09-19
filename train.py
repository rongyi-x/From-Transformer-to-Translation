#coding=utf-8
import warnings
import os
import numpy as np
import torchmetrics
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
from datasets import load_dataset
from tokenizer_trian import get_or_build_tokenizer
from tqdm import tqdm
from config import get_config
from dataset import BilingualDataset, causal_mask
from model import build_transformer
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

# 验证函数
def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):

    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    encoder_output = model.encode(source, source_mask)

    # 使用sos token 初始化 decoder 输入
    decoder_input = torch.empty(1, 1).fill_(sos_idx).type_as(source).to(device)

    while True:

        # (batch_size, seq_len)
        if decoder_input.size(1) == max_len:
            break

        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        prob = model.project(out[:, -1])

        _, next_word = torch.max(prob, dim=1)

        decoder_input = torch.cat(
            [decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)],
            dim=1
        )

        if next_word == eos_idx:
            break

    return decoder_input.squeeze(0)


def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg,
                   global_step, writer, num_examples=1):

    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []

    console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            assert encoder_input.size(0) == 1, "验证集的batch_size必须为1"

            model_out = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)

            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            # print to the console
            print_msg('\n'+'-'*console_width)
            print(f'source: {source_text}')
            print(f'target: {target_text}')
            print(f'predict: {model_out_text}')

            if count == num_examples:
                print_msg('\n' + '-' * console_width)
                break

    if writer:
        # Evaluate the character error rate
        # Compute the char error rate
        metric = torchmetrics.CharErrorRate()
        cer = metric(predicted, expected)
        writer.add_scalar('validation cer', cer, global_step)
        writer.flush()

        # Compute the word error rate
        metric = torchmetrics.WordErrorRate()
        wer = metric(predicted, expected)
        writer.add_scalar('validation wer', wer, global_step)
        writer.flush()

        # Compute the BLEU metric
        metric = torchmetrics.BLEUScore()
        bleu = metric(predicted, expected)
        writer.add_scalar('validation BLEU', bleu, global_step)
        writer.flush()

# 1.获取数据集
def get_ds(config):
    # 从本地导入
    my_dataset = load_dataset('./en-zh-dataset', split='train', cache_dir=None)
    print(f'数据集大小: {len(my_dataset)}')

    # 导入tokenizers
    tokenizer_src = get_or_build_tokenizer(config, my_dataset, config['src_language'])
    tokenizer_tgt = get_or_build_tokenizer(config, my_dataset, config['tgt_language'])

    train_dataset_file = Path(config['train_dataset_file'])
    valid_dataset_file = Path(config['valid_dataset_file'])

    if (train_dataset_file.exists() & valid_dataset_file.exists()) is False:

        print('未找到训练集和验证集！重新划分')
        # 划分数据集
        train_ds_size = int(0.9 * len(my_dataset))
        valid_ds_size = len(my_dataset) - train_ds_size
        train_dataset, valid_dataset = random_split(my_dataset, [train_ds_size, valid_ds_size])
        print(f'训练集大小: {len(train_dataset)}, 验证集大小: {len(valid_dataset)}')

        torch.save(train_dataset, train_dataset_file)
        torch.save(valid_dataset, valid_dataset_file)

        max_len_src = []
        max_len_tgt = []

        for item in tqdm(my_dataset, desc='加载数据集中...'):
            src_ids = tokenizer_src.encode(item['translation'][config['src_language']]).ids
            tgt_ids = tokenizer_tgt.encode(item['translation'][config['tgt_language']]).ids

            max_len_src.append(len(src_ids))
            max_len_tgt.append(len(tgt_ids))

        print(f"原始文本最大句子长度: {np.array(max_len_src).max()} ,平均长度{np.array(max_len_src).mean()}")
        print(f"目标文本最大句子长度: {np.array(max_len_tgt).max()} ,平均长度{np.array(max_len_tgt).mean()}")

    else:
        print(f'正在读取数据集:{train_dataset_file}, {valid_dataset_file}')
        train_dataset = torch.load(str(train_dataset_file))
        valid_dataset = torch.load(str(valid_dataset_file))

        # train_dataset = Subset(train_dataset, range(1000))
        # valid_dataset = Subset(train_dataset, range(100))

        print(f'训练集大小: {len(train_dataset)}, 验证集大小: {len(valid_dataset)}')


    train_ds = BilingualDataset(train_dataset, tokenizer_src, tokenizer_tgt, config['src_language'],
                                config['tgt_language'], config['seq_len'])
    valid_ds = BilingualDataset(valid_dataset, tokenizer_src, tokenizer_tgt, config['src_language'],
                              config['tgt_language'], config['seq_len'])


    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(valid_ds, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

# 4.获取模型
def get_model(config, vocab_src_len, vocab_tgt_len):
    model = build_transformer(vocab_src_len, vocab_tgt_len, config['seq_len'],
                              config['seq_len'], d_model=config['d_model'])
    return model

# 5.训练模型
def train_mdoel(config):
    # 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用 {device} 进行训练')

    # 权重保存文件夹
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)

    # 获取模型并to device
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)

    # Tensorboard
    writer = SummaryWriter(config['experiment_name'])

    # 交叉熵损失函数 1.消除填充对损失的影响 2.标签平滑提高模型准确性 并to device
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    initial_epoch = 0
    global_step = 0
    preload = config['preload']
    # ./weights/
    model_filename = Path(config['model_folder'] + '/' +
                          preload.format(config['src_language'], config['tgt_language']) + '.pt')
    # 加载预训练模型
    if model_filename.exists():
        print(f'加载预训练模型: {model_filename}')
        state = torch.load(model_filename)
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']
    else:
        print('No model to preload, starting from scratch')



    # 训练
    for epoch in range(initial_epoch, config['epoch']):
        torch.cuda.empty_cache()
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f'Processing epoch {epoch:02d}')

        for batch in batch_iterator:

            encoder_input = batch['encoder_input'].to(device)  # (Batch_Size, seq_len)
            decoder_input = batch['decoder_input'].to(device)  # (Batch_Size, seq_len)
            encoder_mask = batch['encoder_mask'].to(device)  # (Batch_Size, 1, 1, seq_len)
            decoder_mask = batch['decoder_mask'].to(device)  # (Batch_Size, 1, 1, seq_len)

            # 调用transformer.encoder .decoder .preoject 来训练

            # (B, Seq_Len, d_model)
            encoder_output = model.encode(encoder_input, encoder_mask)

            # (B, Seq_Len, d_model)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)

            # (B, Seq_Len, tgt_vocab_size)
            proj_output = model.project(decoder_output)

            # 目标值 (B, Seq_Len)
            label = batch['label'].to(device)

            # (B, Seq_Len, tgt_vocab_size) --> (B * Seq_Len, tgt_vocab_size)
            loss = loss_fn(proj_output.view(-1, tokenizer_tgt.get_vocab_size()), label.view(-1))

            # 更新进度条
            batch_iterator.set_postfix({f"loss": f"{loss.item():6.3f}"})

            # log the loss tensorboard
            writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()

            # 三件套
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            global_step += 1

        # 训练过程可视化
        run_validation(model, val_dataloader, tokenizer_src, tokenizer_tgt, config['seq_len'],
                       device, lambda msg: batch_iterator.write(msg), global_step, writer)

        # 保存模型
        print(f"保存模型 {model_filename}")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step
        }, model_filename)

if __name__ == '__main__':

    warnings.filterwarnings('ignore')
    config = get_config()
    print(config)
    train_mdoel(config)

