"""The cached paragraph dataset and paragraph tokenisation."""
import torch


class ParagraphDataset:

    def __init__(self, samples, texts, numbers, paths, headnotes):
        self.data = samples
        self.texts = texts
        self.numbers = numbers
        self.paths = paths
        self.headnotes = headnotes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def tokenize_paragraphs(paras, tokenizer, config):
    ids_list, attn_list = [], []
    for para in paras[:config.max_paragraphs]:
        enc = tokenizer(para, max_length=config.para_max_length,
                        padding="max_length", truncation=True,
                        return_tensors="pt")
        ids_list.append(enc["input_ids"].squeeze(0))
        attn_list.append(enc["attention_mask"].squeeze(0))
    n = len(ids_list)
    while len(ids_list) < config.max_paragraphs:
        ids_list.append(torch.zeros(config.para_max_length, dtype=torch.long))
        attn_list.append(torch.zeros(config.para_max_length, dtype=torch.long))
    para_mask = torch.zeros(config.max_paragraphs)
    para_mask[:n] = 1
    return torch.stack(ids_list), torch.stack(attn_list), para_mask
