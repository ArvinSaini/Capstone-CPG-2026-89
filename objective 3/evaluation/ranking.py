"""Test-set evaluation of the extractors: ranking metrics, ROUGE against the headnote and faithfulness."""
import random


def _masked_mean_bce(criterion, logits, labels, valid):
    per_slot = criterion(logits, labels) * valid.float()
    return per_slot.sum() / valid.float().sum().clamp(min=1.0)


def collect_ranking(model, loader, device, use_fp16, criterion=None):
    import torch
    from torch.amp import autocast
    from evaluation.metrics import ranking_metrics

    model.eval()
    total_loss, n_batches = 0.0, 0
    docs = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(device, non_blocking=True)
            mask = batch['attention_mask'].to(device, non_blocking=True)
            pmask = batch['para_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True).float()
            with autocast('cuda', enabled=use_fp16):
                logits, valid = model(ids, mask, pmask)
            if criterion is not None:
                total_loss += _masked_mean_bce(criterion, logits.float(),
                                               labels, valid).item()
            n_batches += 1
            real = pmask > 0
            for i in range(ids.shape[0]):
                sel = real[i]
                docs.append((logits[i][sel].float().cpu().tolist(),
                             labels[i][sel].to(torch.int64).cpu().tolist()))
    if not docs:
        raise RuntimeError("collect_ranking: loader produced no documents")
    return (total_loss / max(n_batches, 1), ranking_metrics(docs), docs)


def rouge_against_headnotes(docs, dataset, k):
    from evaluation.metrics import rouge_scores, topk_indices
    sums = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    n = 0
    for (scores, _), paras, headnote in zip(docs, dataset.texts, dataset.headnotes):
        if not headnote:
            continue
        top = topk_indices(scores, k)
        cand = " ".join(paras[i] for i in top)
        for key, v in rouge_scores(cand, headnote).items():
            sums[key] += v
        n += 1
    return {key: (v / n if n else 0.0) for key, v in sums.items()} | {'n_docs': n}


def position_rule_docs(docs, kind, seed=16911):
    from evaluation.metrics import position_scores
    rng = random.Random(seed)
    return [(position_scores(len(labels), kind, rng), labels)
            for _, labels in docs]


def _tokenize_doc(text, tokenizer, config):
    import torch
    from preprocessing.pdf_text import smart_split_chunks
    chunks = smart_split_chunks(text, config.judge_max_chunks)
    ids_list, attn_list = [], []
    for chunk in chunks[:config.judge_max_chunks]:
        enc = tokenizer(chunk, max_length=config.judge_max_length,
                        padding="max_length", truncation=True,
                        return_tensors="pt")
        ids_list.append(enc["input_ids"].squeeze(0))
        attn_list.append(enc["attention_mask"].squeeze(0))
    num = len(ids_list)
    while len(ids_list) < config.judge_max_chunks:
        ids_list.append(torch.zeros(config.judge_max_length, dtype=torch.long))
        attn_list.append(torch.zeros(config.judge_max_length, dtype=torch.long))
    cmask = torch.zeros(config.judge_max_chunks)
    cmask[:num] = 1
    return torch.stack(ids_list), torch.stack(attn_list), cmask


def faithfulness(outcome_model, tokenizer, docs, dataset, config, device,
                 use_fp16, k, max_docs, seed=16911):
    import torch
    from torch.amp import autocast
    from evaluation.metrics import topk_indices

    rng = random.Random(seed)
    indices = list(range(min(len(docs), len(dataset.texts))))
    rng.shuffle(indices)
    indices = indices[:max_docs]

    sums = {'comprehensiveness': 0.0, 'sufficiency': 0.0,
            'comp_random': 0.0, 'suff_random': 0.0}
    n = 0
    with torch.no_grad():
        for idx in indices:
            scores, _ = docs[idx]
            paras = dataset.texts[idx]
            if len(paras) <= k:
                continue
            top = set(topk_indices(scores, k))
            rand = set(rng.sample(range(len(paras)), k))
            variants = [
                " ".join(paras),
                " ".join(p for i, p in enumerate(paras) if i not in top),
                " ".join(p for i, p in enumerate(paras) if i in top),
                " ".join(p for i, p in enumerate(paras) if i not in rand),
                " ".join(p for i, p in enumerate(paras) if i in rand),
            ]
            ids, attn, cmask = zip(*(_tokenize_doc(v, tokenizer, config)
                                     for v in variants))
            ids = torch.stack(ids).to(device)
            attn = torch.stack(attn).to(device)
            cmask = torch.stack(cmask).to(device)
            with autocast('cuda', enabled=use_fp16):
                logits = outcome_model(ids, attn, cmask)
            probs = torch.softmax(logits.float(), dim=-1)
            cls = int(probs[0].argmax())
            p = probs[:, cls]
            sums['comprehensiveness'] += float(p[0] - p[1])
            sums['sufficiency']       += float(p[0] - p[2])
            sums['comp_random']       += float(p[0] - p[3])
            sums['suff_random']       += float(p[0] - p[4])
            n += 1
    return {key: (v / n if n else 0.0) for key, v in sums.items()} | {'n_docs': n}


def print_ranking_table(results, model_names, position_rules):
    print(f"\n{'System':<14} {'P@1':>8} {'P@3':>8} {'MAP':>8} "
          f"{'ROUGE-1':>9} {'ROUGE-2':>9} {'ROUGE-L':>9}")
    for name in list(model_names) + list(position_rules):
        r = results.get(name)
        if not r:
            continue
        rg = r.get('rouge', {})
        print(f"{name.upper():<14} {r['p@1']:>8.4f} {r['p@3']:>8.4f} "
              f"{r['map']:>8.4f} {rg.get('rouge1', 0.0):>9.4f} "
              f"{rg.get('rouge2', 0.0):>9.4f} {rg.get('rougeL', 0.0):>9.4f}")
