#coding=utf-8
from pathlib import Path

def get_config():
    return {
        "batch_size": 200,
        "epoch": 100,
        "lr": 10**-4,
        "seq_len": 100,
        "d_model": 512,
        "src_language": "zh",
        "tgt_language": "en",
        "model_folder": "weights",
        "preload": 'transformer_{0}_{1}',
        "tokenizer_file": "tokenizer_{0}.json",
        "tokenizer_dataset": "dataset.json",
        "experiment_name": "runs/tmodel",
        "dataset_file": r'D:\project\python-project\DiT_from_scratch-main\transformer\en-zh-dataset\dataset.json',
        "train_dataset_file": 'train_dataset',
        "valid_dataset_file": 'valid_dataset',
    }

def get_weights_file_path(config):
    model_filename = Path(config['model_folder'] + '/' +
                          config['preload'].format(config['src_language'], config['tgt_language']) + '.pt')
    return str(model_filename)

