from lxml import etree
from pathlib import Path
import re
from collections import Counter


def parse_with_lxml(file_path):
    parser = etree.XMLParser(recover=True)
    tree = etree.parse(file_path, parser)
    root = tree.getroot()

    talks = []

    for doc in root.xpath('//doc'):
        talk = {}
        # 提取元数据
        metadata_fields = ['url', 'keywords', 'speaker', 'talkid', 'title', 'description', 'reviewer', 'translator']
        for field in metadata_fields:
            element = doc.find(field)
            talk[field] = element.text if element is not None else ''

        # 提取所有segments
        talk['segments'] = []
        for seg in doc.xpath('seg'):
            talk['segments'].append({
                'id': seg.get('id'),
                'text': seg.text
            })

        talks.append(talk)

    return talks


def create_parallel_corpus(source_file, target_file):
    """创建对齐的平行语料库"""
    source_talks = parse_with_lxml(source_file)
    target_talks = parse_with_lxml(target_file)

    parallel_corpus = []
    # 假设两个文件中的文档顺序和segment ID是对齐的
    for src_talk, tgt_talk in zip(source_talks, target_talks):
        if len(src_talk['segments']) == len(tgt_talk['segments']):
            for src_seg, tgt_seg in zip(src_talk['segments'], tgt_talk['segments']):
                if src_seg['id'] == tgt_seg['id']:  # 确保ID匹配
                    parallel_corpus.append({
                        'source': ['<s>'] + split_sentence(src_seg['text'].lower()) + ['</s>'],
                        'target': ['<s>'] + split_sentence(tgt_seg['text'].lower()) + ['</s>'],
                        # 'talk_id': src_talk['talkid'],
                        # 'segment_id': src_seg['id']
                    })
                    # source.append(['<s>'] + split_sentence(src_seg['text'].lower()) + ['</s>'])
                    # target.append(['<s>'] + split_sentence(tgt_seg['text'].lower()) + ['</s>'])

    return parallel_corpus


def split_sentence(sentence):
    # 匹配单词（包括连字符单词）和标点符号
    pattern = r'\b\w+\b|[^\w\s]'
    return re.findall(pattern, sentence)


# 构建词汇表
def vocab(parallel_corpus):
    # 统计所有token
    source_token = []
    target_token = []
    for corpus in parallel_corpus:  # 遍历语料库中的每个句子
        for token in corpus['source']:  # 遍历每个句子中的每个token
            source_token.append(token)  # 将token添加到结果列表
        for token in corpus['target']:
            target_token.append(token)

    src_token_counts = Counter(source_token)
    tgt_token_counts = Counter(target_token)

    # 创建词汇表（添加特殊token）
    special_tokens = {
        "[PAD]": 0,
        "<s>": 1,
        "</s>": 2,
        "[UNK]": 3,
        "[MASK]": 4
    }

    src_vocab = special_tokens.copy()
    # 添加普通token
    for i, (token, count) in enumerate(src_token_counts.most_common(), start=len(src_vocab)):
        if token not in src_vocab and len(src_vocab)<8000:
            src_vocab[token] = i

    tgt_vocab = special_tokens.copy()
    for i, (token, count) in enumerate(tgt_token_counts.most_common(), start=len(tgt_vocab)):
        if token not in tgt_vocab and len(tgt_vocab)<8000:
            tgt_vocab[token] = i

    return src_vocab, tgt_vocab


def tokens_to_ids(tokens, vocab,unk=3):
    return [vocab.get(token,unk) for token in tokens]


def load_data():
    current_file = Path(__file__).resolve()
    step = 'dev'
    year = '2010'
    x_path = current_file.parent.parent / 'data' / 'IWSLT-iwslt2017-main' / 'data' / '2017-01-trnted' / 'texts' / 'de' / 'de-en' / f'IWSLT17.TED.{step}{year}.de-en.de.xml'
    y_path = current_file.parent.parent / 'data' / 'IWSLT-iwslt2017-main' / 'data' / '2017-01-trnted' / 'texts' / 'de' / 'de-en' / f'IWSLT17.TED.{step}{year}.de-en.en.xml'
    # # 创建平行语料
    vali_data = create_parallel_corpus(x_path, y_path)

    step = 'tst'
    year = '2010'
    x_path = current_file.parent.parent / 'data' / 'IWSLT-iwslt2017-main' / 'data' / '2017-01-trnted' / 'texts' / 'de' / 'de-en' / f'IWSLT17.TED.{step}{year}.de-en.de.xml'
    y_path = current_file.parent.parent / 'data' / 'IWSLT-iwslt2017-main' / 'data' / '2017-01-trnted' / 'texts' / 'de' / 'de-en' / f'IWSLT17.TED.{step}{year}.de-en.en.xml'
    test_data = create_parallel_corpus(x_path, y_path)

    train_data = []
    for i in range(2011, 2016):
        year = str(i)
        x_path = current_file.parent.parent / 'data' / 'IWSLT-iwslt2017-main' / 'data' / '2017-01-trnted' / 'texts' / 'de' / 'de-en' / f'IWSLT17.TED.{step}{year}.de-en.de.xml'
        y_path = current_file.parent.parent / 'data' / 'IWSLT-iwslt2017-main' / 'data' / '2017-01-trnted' / 'texts' / 'de' / 'de-en' / f'IWSLT17.TED.{step}{year}.de-en.en.xml'
        train_data = train_data + create_parallel_corpus(x_path, y_path)

    src_vocab,tgt_vocab = vocab(train_data)

    for corpus in train_data+vali_data+test_data:
        if len(corpus['source']) < 125:
            # 补零
            corpus['source'] = corpus['source'] + ["[PAD]"] * (125  - len(corpus['source']))
        elif len(corpus['source']) > 125:
            # 截断
            corpus['source'] = corpus['source'][:125]
        if len(corpus['target']) < 125:
            # 补零
            corpus['target'] = corpus['target'] + ["[PAD]"] * (125 - len(corpus['target']))
        elif len(corpus['target']) > 125:
            # 截断
            corpus['target'] = corpus['target'][:125]

    src = []
    tgt = []
    for corpus in train_data:
        src.append(tokens_to_ids(corpus['source'],src_vocab))
        tgt.append(tokens_to_ids(corpus['target'],tgt_vocab))
    train_data = [src,tgt]

    src = []
    tgt = []
    for corpus in vali_data:
        src.append(tokens_to_ids(corpus['source'], src_vocab))
        tgt.append(tokens_to_ids(corpus['target'], tgt_vocab))
    vali_data = [src, tgt]

    src = []
    tgt = []
    for corpus in test_data:
        src.append(tokens_to_ids(corpus['source'], src_vocab))
        tgt.append(tokens_to_ids(corpus['target'], tgt_vocab))
    test_data = [src, tgt]

    return train_data, vali_data, test_data


if __name__ == "__main__":
    load_data()

