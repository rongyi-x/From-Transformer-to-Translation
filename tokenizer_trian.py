# coding=utf-8
import json

import jieba
from tokenizers import (
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
    Tokenizer,
    Regex
)


from datasets import load_dataset
from pathlib import Path
from config import get_config


def get_or_build_tokenizer(config, dataset, language):
    """
    config: 配置文件
    dataset: 数据集
    language: 语言
    """

    tokenizer_path = Path(config['tokenizer_file'].format(language))

    if not Path.exists(tokenizer_path):

        # 1
        my_tokenizer = Tokenizer(models.BPE(unk_token="[UNK]", fuse_unk=False, byte_fallback=True))

        # 2
        my_tokenizer.normalizer = normalizers.Sequence([
            normalizers.NFKC(),
            normalizers.Replace(' ', '_')
        ])

        # 3
        my_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex('_'), behavior='merged_with_next'),
            pre_tokenizers.Split(Regex('\d+'), behavior='isolated'),
            pre_tokenizers.Split(Regex('[\u2E80-\u2FDF\u3040-\u318F\u31A0-\u31BF\u31F0-\u31FF\u3400-\u4DB5\u4E00-\u9FFF\uA97F-\uAC00-\uD7FF]+'), behavior='isolated'),
            pre_tokenizers.Split(Regex('_*(\w+|[^\w\s]+)'), behavior='isolated'),

        ])

        # 4
        my_tokenizer.decoder = decoders.Sequence([
            decoders.Replace('_', ' '),
            decoders.ByteFallback()
        ])

        # 5
        trainer = trainers.BpeTrainer(special_tokens=["[UNK]", "[PAD]", "[EOS]", "[SOS]"],
                                      vocab_size=32000-256,
                                      limit_alphabet=6000)
        # 6
        my_tokenizer.train_from_iterator(get_all_sentence(my_dataset, language), trainer=trainer)

        # 7
        my_tokenizer.save(str(tokenizer_path))
        print(f"文件保存路径:{str(tokenizer_path)}")

    else:
        print(f'读取分词表: {tokenizer_path}')
        my_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return my_tokenizer

def get_all_sentence(dataset, language):
    for item in dataset:
        # 中文数据预处理
        if language == 'zh':
            result = (jieba.cut(item['translation'][language]))
            yield '/'.join(result)
        else:
            yield item['translation'][language]

if __name__ == '__main__':
    # 获取配置文件
    config = get_config()
    print(f"源语言: {config['src_language']}, 目标语言: {config['tgt_language']}")

    # 导入数据库
    my_dataset = load_dataset('./en-zh-dataset/', split='train')
    print(f'数据集大小: {len(my_dataset)}')

    # 创建/读取特征 tokenizers
    tokenizer_src = get_or_build_tokenizer(config, my_dataset, config['src_language'])
    tokenizer_tgt = get_or_build_tokenizer(config, my_dataset, config['tgt_language'])

    code_src = tokenizer_src.encode('jack and lucy want to go to a restaurant and eat 18-20 creamy pizzas')
    code_tgt = tokenizer_tgt.encode('jack和lucy想去餐厅吃18-20个奶油味的披萨')
    print(code_src.tokens)
    print(code_tgt.tokens)
