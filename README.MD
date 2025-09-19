# 使用transformer模型进行翻译项目
## Step1: 下载数据集
dataset.json 数据集大小: 20.9MB  
数据集结构: {"translation": {"en": "Hello World", "zh": "你好，世界。"}}
>$env:HF_ENDPOINT = "https://hf-mirror.com"  
>huggingface-cli download --repo-type dataset --resume-download [DDDSSS/en-zh-dataset](https://hf-mirror.com/datasets/DDDSSS/en-zh-dataset/tree/main) --local-dir ./en-zh-dataset
## Step2: 制作Tokenizer
**tokenizer-train/tokenizer_train.py**
## Step3: 模型搭建文件
**model.py** 
## Step4: 模型训练
**train.py** 



