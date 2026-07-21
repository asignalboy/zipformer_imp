import torch
import torch.nn as nn
from net import zipformer,decoder,joiner
from dataset import feature_collate_fn,featureDataset,DistributedBucketSampler
from torch.utils.data import DataLoader
import logging
import math
import os
from torchaudio.transforms import RNNTLoss, FrequencyMasking, TimeMasking
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
import random
from tqdm import tqdm
from average_checkpoints import average_checkpoints


def get_parameter_groups_for_models(models, lr=0.04, include_names=True):
    groups = []
    for prefix, model in models:
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue

            lr_scale = getattr(p, "lr_scale", 1.0)

            group = {
                "params": [p],
                "lr": lr * lr_scale,
                "lr_scale": lr_scale,
            }

            if include_names:
                group["name"] = "{}.{}".format(prefix, name)

            groups.append(group)

    return groups

def edit_distance(ref, hyp):
    n = len(ref)
    m = len(hyp)

    # dp matrix for edit distance
    dp = [[0 for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i

    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # deletion (from ref)
                    dp[i][j - 1] + 1,      # insertion (to hyp)
                    dp[i - 1][j - 1] + 1,  # substitution
                )

    # backtrack to count substitutions (S), deletions (D), insertions (I)
    i = n
    j = m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        else:
            # prefer substitution when applicable, then deletion, then insertion
            if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
                S += 1
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                D += 1
                i -= 1
            elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
                I += 1
                j -= 1
            else:
                # fallback (shouldn't normally happen)
                if i > 0 and j > 0:
                    S += 1
                    i -= 1
                    j -= 1
                elif i > 0:
                    D += 1
                    i -= 1
                else:
                    I += 1
                    j -= 1

    return dp[n][m], S, D, I


def atomic_write_lines(path, lines):
    tmp_path = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line)
            f.write("\n")
    os.replace(tmp_path, path)

def unwrap_ddp(model):
    if isinstance(model, DDP):
        return model.module
    return model


def format_limited_sequence(values, max_items=80):
    values = list(values)
    if len(values) <= max_items:
        return str(values)

    shown = values[:max_items]
    return "{} ... ({} more, total={})".format(
        shown,
        len(values) - max_items,
        len(values),
    )


def format_limited_text(text, max_chars=160):
    if len(text) <= max_chars:
        return text

    return "{} ... ({} chars total)".format(
        text[:max_chars],
        len(text),
    )


class WarmupStableAnnealLRScheduler:
    def __init__(
        self,
        optimizer,
        base_lr: float,
        warmup_updates: int = 0,
        stable_updates: int = 0,
        anneal_updates: int = 0,
        min_lr_ratio: float = 0.1,
    ):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.warmup_updates = max(0, int(warmup_updates))
        self.stable_updates = max(0, int(stable_updates))
        self.anneal_updates = max(0, int(anneal_updates))
        self.min_lr_ratio = max(0.0, min(float(min_lr_ratio), 1.0))
        self.update = 0
        self._set_lr(self._lr_for_update(self.update))

    def _lr_for_update(self, update: int):
        update = max(0, int(update))

        if self.warmup_updates > 0 and update < self.warmup_updates:
            return self.base_lr * float(update + 1) / float(self.warmup_updates)

        stable_end = self.warmup_updates + self.stable_updates
        if update < stable_end or self.anneal_updates <= 0:
            return self.base_lr

        anneal_pos = update - stable_end
        progress = min(max(float(anneal_pos + 1) / float(self.anneal_updates), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_lr = self.base_lr * self.min_lr_ratio
        return min_lr + (self.base_lr - min_lr) * cosine

    def _set_lr(self, lr: float):
        for group in self.optimizer.param_groups:
            lr_scale = group.get("lr_scale", 1.0)
            group["lr"] = float(lr) * float(lr_scale)

    def step_update(self):
        self.update += 1
        lr = self._lr_for_update(self.update)
        self._set_lr(lr)
        return lr

    def get_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def get_last_lr(self):
        return self.get_lr()

    def state_dict(self):
        return {
            "base_lr": self.base_lr,
            "warmup_updates": self.warmup_updates,
            "stable_updates": self.stable_updates,
            "anneal_updates": self.anneal_updates,
            "min_lr_ratio": self.min_lr_ratio,
            "update": self.update,
        }

    def load_state_dict(self, state_dict):
        self.update = int(state_dict.get("update", self.update))
        self._set_lr(self._lr_for_update(self.update))


class LRRangeTestScheduler:
    def __init__(
        self,
        optimizer,
        start_lr: float,
        end_lr: float,
        total_updates: int,
        mode: str = "exp",
    ):
        self.optimizer = optimizer
        self.start_lr = float(start_lr)
        self.end_lr = float(end_lr)
        self.total_updates = max(1, int(total_updates))
        self.mode = str(mode).lower()
        self.update = 0
        if self.start_lr <= 0.0 or self.end_lr <= 0.0:
            raise ValueError("LR range test requires positive start_lr and end_lr")
        if self.mode not in ("exp", "linear"):
            raise ValueError("unsupported LR range mode: {}".format(self.mode))
        self._set_lr(self._lr_for_update(self.update))

    def _lr_for_update(self, update: int):
        progress = min(max(float(update) / float(self.total_updates), 0.0), 1.0)
        if self.mode == "linear":
            return self.start_lr + (self.end_lr - self.start_lr) * progress
        ratio = self.end_lr / self.start_lr
        return self.start_lr * (ratio ** progress)

    def _set_lr(self, lr: float):
        for group in self.optimizer.param_groups:
            lr_scale = group.get("lr_scale", 1.0)
            group["lr"] = float(lr) * float(lr_scale)

    def step_update(self):
        self.update += 1
        lr = self._lr_for_update(self.update)
        self._set_lr(lr)
        return lr

    def get_lr(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def get_last_lr(self):
        return self.get_lr()

    def state_dict(self):
        return {
            "start_lr": self.start_lr,
            "end_lr": self.end_lr,
            "total_updates": self.total_updates,
            "mode": self.mode,
            "update": self.update,
        }

    def load_state_dict(self, state_dict):
        self.update = int(state_dict.get("update", self.update))
        self._set_lr(self._lr_for_update(self.update))


@torch.no_grad()
def collect_grad_params(models):
    params = []
    for _model_name, model in models:
        model = unwrap_ddp(model)
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                params.append(p)
    return params


class Evaluation(object):
    def __init__(self, tokenPath: str, blank_id: int = 0, unk: str = "<unk>"):
        self.tokenPath = tokenPath
        self.blank_id = blank_id
        self.unk = unk

        self.id2token = {}
        self.token2id = {}

        self.total_err = 0
        self.total_ref = 0
        self.total_sub = 0
        self.total_del = 0
        self.total_ins = 0

        self.load_tokens(tokenPath)

    def load_tokens(self, tokenPath: str):
        """
        支持两种 tokens.txt 格式：

        1. token id
           ▁你 10
           好  11

        2. id token
           10 ▁你
           11 好
        """
        with open(tokenPath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if len(line) == 0:
                    continue

                arr = line.split()

                if len(arr) < 2:
                    continue

                if arr[0].isdigit():
                    idx = int(arr[0])
                    token = arr[1]
                else:
                    token = arr[0]
                    idx = int(arr[1])

                self.id2token[idx] = token
                self.token2id[token] = idx

    def reset(self):
        self.total_err = 0
        self.total_ref = 0
        self.total_sub = 0
        self.total_del = 0
        self.total_ins = 0

    def ids_to_text(self, ids):
        tokens = []

        for i in ids:
            i = int(i)

            if i == self.blank_id:
                continue

            token = self.id2token.get(i, self.unk)

            if token == "<blk>" or token == "<blank>":
                continue

            if token == "<sos/eos>" or token == "<sos>" or token == "<eos>":
                continue

            # sentencepiece 风格
            token = token.replace("▁", " ")

            tokens.append(token)

        text = "".join(tokens)

        # 如果是英文 BPE，可以把多余空格处理一下
        text = " ".join(text.split())

        return text

    def text_to_units(self, text: str):
        """
        中文建议用 CER，也就是按字符算。
        英文如果你想算 WER，可以改成 text.split()
        """
        text = text.strip()

        # 中文/中英混合：先按字符算 CER
        return list(text)

    def __call__(self, hyps, refs):
        """
        hyps: List[List[int]] 或 List[str]
        refs: List[List[int]] 或 List[str]
        """
        for hyp, ref in zip(hyps, refs):
            if isinstance(hyp, list):
                hyp_text = self.ids_to_text(hyp)
            else:
                hyp_text = hyp

            if isinstance(ref, list):
                ref_text = self.ids_to_text(ref)
            else:
                ref_text = ref

            hyp_units = self.text_to_units(hyp_text)
            ref_units = self.text_to_units(ref_text)

            err, sub, delete, ins = edit_distance(ref_units, hyp_units)

            self.total_err += err
            self.total_sub += sub
            self.total_del += delete
            self.total_ins += ins
            self.total_ref += len(ref_units)

    def result(self):
        if self.total_ref == 0:
            return 1.0

        return self.total_err / self.total_ref

@torch.no_grad()
def greedy_search_one_batch(
    encoder_out,
    encoder_mask,
    decoder_model,
    joiner_model,
    blank_id=0,
    context_size=2,
    max_sym_per_frame=1,
    blank_penalty=0.0,
    debug=False,
):
    device = encoder_out.device
    B, T, C = encoder_out.shape
    encoder_lens = torch.sum(~encoder_mask, dim=-1)

    hyps = []

    for b in range(B):
        hyp = []

        context = [-1 for _ in range(context_size)]
        context[-1] = blank_id
        context = torch.tensor([context], dtype=torch.long, device=device)

        T_b = int(encoder_lens[b].item())

        for t in range(T_b):
            sym_this_frame = 0

            while True:
                dec_out = decoder_model(context)

                if dec_out.dim() == 3:
                    dec_out = dec_out[:, -1:, :]
                else:
                    dec_out = dec_out.unsqueeze(1)

                enc_t = encoder_out[b:b + 1, t:t + 1, :]

                logits = joiner_model(enc_t, dec_out)

                if logits.dim() == 4:
                    logits = logits[0, 0, 0, :]   # [V]
                elif logits.dim() == 3:
                    logits = logits[0, 0, :]      # [V]
                elif logits.dim() == 2:
                    logits = logits[0, :]         # [V]
                else:
                    raise RuntimeError(
                        "unexpected logits shape: {}".format(logits.shape)
                    )

                if blank_penalty != 0.0:
                    logits = logits.clone()
                    logits[blank_id] -= blank_penalty

                if debug and b == 0 and t < 30:
                    prob = logits.softmax(dim=-1)
                    topv, topi = prob.topk(8)
                    print(
                        "GREEDY_PATH",
                        "t=", t,
                        "u=", len(hyp),
                        "blank_p=", float(prob[blank_id].item()),
                        "top_ids=", topi.tolist(),
                        "top_probs=", [round(x, 4) for x in topv.tolist()],
                    )

                pred = int(torch.argmax(logits, dim=-1).item())

                if pred == blank_id:
                    break

                hyp.append(pred)

                old_context = context[0].tolist()
                old_context = old_context[1:] + [pred]
                context = torch.tensor([old_context], dtype=torch.long, device=device)

                sym_this_frame += 1

                if sym_this_frame >= max_sym_per_frame:
                    break

        hyps.append(hyp)

    return hyps


@torch.no_grad()
def beam_search_one_batch(
    encoder_out,
    encoder_mask,
    decoder_model,
    joiner_model,
    blank_id=0,
    context_size=2,
    max_sym_per_frame=1,
    blank_penalty=0.0,
    beam_size=5,
    vocab_beam=8,
    debug=False,
):
    device = encoder_out.device
    B, _T, _C = encoder_out.shape
    encoder_lens = torch.sum(~encoder_mask, dim=-1)

    all_hyps = []

    for b in range(B):
        T_b = int(encoder_lens[b].item())
        init_context = tuple([-1 for _ in range(context_size)])
        init_context = tuple(list(init_context[:-1]) + [int(blank_id)])

        beam = [{
            "tokens": tuple(),
            "score": 0.0,
            "context": init_context,
        }]

        for t in range(T_b):
            enc_t = encoder_out[b : b + 1, t : t + 1, :]
            next_beam_map = {}
            cur_beam = beam

            for _iter in range(max_sym_per_frame):
                if len(cur_beam) == 0:
                    break

                ctx_to_idx = {}
                unique_contexts = []
                for h in cur_beam:
                    ctx = tuple(h["context"])
                    if ctx not in ctx_to_idx:
                        ctx_to_idx[ctx] = len(unique_contexts)
                        unique_contexts.append(ctx)

                contexts_tensor = torch.tensor(unique_contexts, dtype=torch.long, device=device)
                dec_out = decoder_model(contexts_tensor)
                if dec_out.dim() == 3:
                    dec_last = dec_out[:, -1:, :]
                else:
                    dec_last = dec_out.unsqueeze(1)[:, -1:, :]

                M = len(unique_contexts)
                if M == 0:
                    break

                enc_rep = enc_t.expand(M, -1, -1)
                logits = joiner_model(enc_rep, dec_last)
                if logits.dim() == 4:
                    logits2 = logits[:, 0, 0, :]
                elif logits.dim() == 3:
                    logits2 = logits[:, 0, :]
                elif logits.dim() == 2:
                    logits2 = logits
                else:
                    raise RuntimeError("unexpected logits shape: {}".format(logits.shape))

                if blank_penalty != 0.0:
                    logits2 = logits2.clone()
                    logits2[:, blank_id] -= blank_penalty

                logp = F.log_softmax(logits2, dim=-1)
                k = min(vocab_beam, logp.size(-1))
                topv, topi = torch.topk(logp, k, dim=-1)

                candidates = []
                for h in cur_beam:
                    row = ctx_to_idx[tuple(h["context"])]
                    hyp_score = h["score"]

                    for v_val, idx in zip(topv[row].tolist(), topi[row].tolist()):
                        if idx == blank_id:
                            key = h["tokens"]
                            new_score = hyp_score + float(v_val)
                            prev = next_beam_map.get(key)
                            if prev is None or new_score > prev["score"]:
                                next_beam_map[key] = {
                                    "tokens": key,
                                    "score": new_score,
                                    "context": h["context"],
                                }
                        else:
                            new_tokens = h["tokens"] + (int(idx),)
                            new_context = h["context"][1:] + (int(idx),)
                            candidates.append({
                                "tokens": new_tokens,
                                "score": hyp_score + float(v_val),
                                "context": new_context,
                            })

                if len(candidates) == 0:
                    break

                candidates.sort(key=lambda x: x["score"], reverse=True)
                cur_beam = candidates[:beam_size]

            if len(next_beam_map) == 0:
                beam = cur_beam[:beam_size]
            else:
                next_list = list(next_beam_map.values())
                next_list.extend(cur_beam)

                dedup = {}
                for h in next_list:
                    key = h["tokens"]
                    prev = dedup.get(key)
                    if prev is None or h["score"] > prev["score"]:
                        dedup[key] = h

                beam = sorted(dedup.values(), key=lambda x: x["score"], reverse=True)[:beam_size]

        if len(beam) == 0:
            all_hyps.append([])
        else:
            all_hyps.append(list(max(beam, key=lambda x: x["score"])["tokens"]))

    return all_hyps


class Trainer(object):
    def __init__(
        self,
        local_rank: int,
        world_size: int,
        train_sampler: DistributedBucketSampler,
        encoder: nn.Module,
        decoder: nn.Module,
        joiner: nn.Module,
        evalutor: Evaluation,
        trainLoader: DataLoader,
        valLoader: DataLoader,
        epoch_num: int,
        logdir: str,
        **kwargs,
    ):
        self.device = torch.device("cuda", index=local_rank) if torch.cuda.is_available() else torch.device("cpu")

        self.local_rank = local_rank
        self.world_size = world_size

        self.blank_id = kwargs.get("blank_id", 0)
        self.context_size = kwargs.get("context_size", 2)
        self.base_lr = kwargs.get("lr", 0.045)
        self.log_interval = kwargs.get("log_interval", 50)
        self.valid_interval = kwargs.get("valid_interval", 1)
        self.grad_clip = kwargs.get("grad_clip", 5.0)
        self.grad_value_clip = kwargs.get("grad_value_clip", 0.0)
        self.weight_decay = float(kwargs.get("weight_decay", 0.0))
        self.lr_schedule = str(kwargs.get("lr_schedule", "warmup_stable_anneal")).lower()
        self.update_interval_seconds = float(kwargs.get("update_interval_seconds", 120.0))
        self.warmup_updates = int(kwargs.get("warmup_updates", 0))
        self.stable_updates = int(kwargs.get("stable_updates", 0))
        self.anneal_updates = int(kwargs.get("anneal_updates", 0))
        self.min_lr_ratio = float(kwargs.get("min_lr_ratio", 0.1))
        self.lr_range_start = float(kwargs.get("lr_range_start", self.base_lr))
        self.lr_range_end = float(kwargs.get("lr_range_end", self.base_lr))
        self.lr_range_updates = int(kwargs.get("lr_range_updates", 100))
        self.lr_range_mode = str(kwargs.get("lr_range_mode", "exp")).lower()
        self.max_train_updates = int(kwargs.get("max_train_updates", 0))
        self.max_sym_per_frame = int(kwargs.get("max_sym_per_frame", 1))
        self.decode_method = str(kwargs.get("decode_method", "greedy")).lower()
        self.blank_penalty = float(kwargs.get("blank_penalty", 0.2))
        self.beam_size = int(kwargs.get("beam_size", 5))
        self.vocab_beam = int(kwargs.get("vocab_beam", 8))
        if self.update_interval_seconds <= 0.0:
            raise ValueError(
                "update_interval_seconds must be positive, got {}".format(
                    self.update_interval_seconds
                )
            )
        if self.lr_schedule not in ("warmup_stable_anneal", "lr_range_test"):
            raise ValueError(
                "unsupported lr_schedule: {}, expected warmup_stable_anneal or lr_range_test".format(
                    self.lr_schedule
                )
            )
        if self.decode_method not in ("greedy", "beam"):
            raise ValueError(
                "unsupported decode_method: {}, expected greedy or beam".format(
                    self.decode_method
                )
            )
        # Print decoded validation examples from the first N validation batches.
        self.num_val_decode_examples = kwargs.get("num_val_decode_examples", 3)
        self.hard_mining_enabled = kwargs.get("hard_mining_enabled", True)
        self.hard_mining_threshold = float(kwargs.get("hard_mining_threshold", 0.3))
        self.hard_mining_topk = int(kwargs.get("hard_mining_topk", 2000))
        self.train_hard_mining_topk = int(kwargs.get("train_hard_mining_topk", self.hard_mining_topk))
        self.train_hard_mining_min_loss = float(kwargs.get("train_hard_mining_min_loss", 0.0))
        self.hard_examples_path = kwargs.get(
            "hard_examples_path",
            os.path.join(logdir, "hard_examples.txt"),
        )
        self.val_hard_examples_path = kwargs.get(
            "val_hard_examples_path",
            os.path.join(logdir, "val_hard_examples.txt"),
        )
        self.load_optimizer_state = kwargs.get("load_optimizer_state", True)
        self.load_scheduler_state = kwargs.get("load_scheduler_state", True)
        self.save_checkpoints = kwargs.get("save_checkpoints", True)
        self.save_near_best_checkpoints = kwargs.get("save_near_best_checkpoints", True)
        self.best_checkpoint_val_loss_delta = float(
            kwargs.get("best_checkpoint_val_loss_delta", 0.1)
        )
        self.best_checkpoint_cer_delta = float(
            kwargs.get("best_checkpoint_cer_delta", 0.005)
        )
        self.best_checkpoint_min_cer_improvement = float(
            kwargs.get("best_checkpoint_min_cer_improvement", 0.0005)
        )
        self.average_near_best_checkpoints = kwargs.get("average_near_best_checkpoints", True)
        self.average_near_best_count = int(kwargs.get("average_near_best_count", 5))
        self.average_checkpoint_dir = kwargs.get("average_checkpoint_dir", "./checkpoints")
        if self.average_near_best_count < 2:
            raise ValueError(
                "average_near_best_count must be >= 2, got {}".format(
                    self.average_near_best_count
                )
            )
        self.early_stop_metric = str(kwargs.get("early_stop_metric", "") or "").lower()
        self.early_stop_patience = int(kwargs.get("early_stop_patience", 0))
        self.early_stop_min_delta = float(kwargs.get("early_stop_min_delta", 0.0))
        self.early_stop_start_epoch = int(kwargs.get("early_stop_start_epoch", 0))
        if self.early_stop_metric and self.early_stop_metric != "train_loss":
            raise ValueError(
                "unsupported early_stop_metric: {}, expected train_loss".format(
                    self.early_stop_metric
                )
            )

        self.epoch_num = epoch_num
        self.start_epoch = 0
        self.current_epoch = 0
        self.best_wer = float("inf")
        self.best_val_loss = float("inf")
        self.recent_near_best_checkpoints = []
        self.averaged_near_best_windows = set()

        self.trainLoader = trainLoader
        self.valLoader = valLoader
        self.train_sampler = train_sampler
        self.evalutor = evalutor

        os.makedirs(logdir, exist_ok=True)
        self.logdir = logdir

        logging.basicConfig(
            filename=os.path.join(logdir, "zipformer.log"),
            format="[%(asctime)s] %(message)s",
            datefmt="%m/%d/%Y %I:%M:%S %p",
            level=logging.DEBUG,
        )

        self.encoder = encoder.to(self.device)
        self.decoder = decoder.to(self.device)
        self.joiner = joiner.to(self.device)

        if self.world_size > 1:
            self.encoder = DDP(
                self.encoder,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            self.decoder = DDP(
                self.decoder,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            self.joiner = DDP(
                self.joiner,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )

        self.loss_fun = RNNTLoss(blank=self.blank_id, reduction="mean")

        params = get_parameter_groups_for_models(
            [
                ("encoder", self.encoder),
                ("decoder", self.decoder),
                ("joiner", self.joiner),
            ],
            lr=self.base_lr,
            include_names=True,
        )

        self.optimizer = torch.optim.AdamW(
            params,
            lr=self.base_lr,
            weight_decay=self.weight_decay,
        )
        self.optimizer.zero_grad(set_to_none=True)
        if self.lr_schedule == "lr_range_test":
            self.lrscheduler = LRRangeTestScheduler(
                self.optimizer,
                start_lr=self.lr_range_start,
                end_lr=self.lr_range_end,
                total_updates=self.lr_range_updates,
                mode=self.lr_range_mode,
            )
        else:
            self.lrscheduler = WarmupStableAnnealLRScheduler(
                self.optimizer,
                base_lr=self.base_lr,
                warmup_updates=self.warmup_updates,
                stable_updates=self.stable_updates,
                anneal_updates=self.anneal_updates,
                min_lr_ratio=self.min_lr_ratio,
            )
        # Spectral augmentation (SpecAugment) settings for training
        self.specaug_prob = kwargs.get("specaug_prob", 0.4)
        self.freq_mask_param = kwargs.get("freq_mask_param", 20)
        self.time_mask_param = kwargs.get("time_mask_param", 30)
        self.num_freq_masks = kwargs.get("num_freq_masks", 1)
        self.num_time_masks = kwargs.get("num_time_masks", 1)
        self.freq_mask = FrequencyMasking(self.freq_mask_param)
        self.time_mask = TimeMasking(self.time_mask_param)

        self.log(
            "trainer setup: optimizer=adamw, lr_schedule={}, lr={:.6e}, weight_decay={:.6e}, update_interval_seconds={:.2f}, warmup_updates={}, stable_updates={}, anneal_updates={}, min_lr_ratio={:.4f}, lr_range_start={:.6e}, lr_range_end={:.6e}, lr_range_updates={}, max_train_updates={}, decode_method={}, blank_penalty={:.2f}".format(
                self.lr_schedule,
                self.base_lr,
                self.weight_decay,
                self.update_interval_seconds,
                self.warmup_updates,
                self.stable_updates,
                self.anneal_updates,
                self.min_lr_ratio,
                self.lr_range_start,
                self.lr_range_end,
                self.lr_range_updates,
                self.max_train_updates,
                self.decode_method,
                self.blank_penalty,
            )
        )

    def log(self, msg: str):
        if self.local_rank == 0:
            # print(msg)
            logging.info(msg)

    def train_step(self, epoch):
        self.encoder.train()
        self.decoder.train()
        self.joiner.train()

        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_loss_seconds = 0.0
        total_audio_seconds = 0.0
        total_batches = 0
        hard_rows = []
        pending_seconds = 0.0
        pending_batches = 0

        num_batches = len(self.trainLoader)

        if self.local_rank == 0:
            iterator = tqdm(
                self.trainLoader,
                desc=f"Epoch {epoch+1}/{self.epoch_num}",
                total=num_batches,
                leave=False,
            )
        else:
            iterator = self.trainLoader

        models = [
            ("encoder", self.encoder),
            ("decoder", self.decoder),
            ("joiner", self.joiner),
        ]

        for index, item in enumerate(iterator):
            if self.max_train_updates > 0 and self.lrscheduler.update >= self.max_train_updates:
                self.log(
                    "stop train_step because max_train_updates reached: epoch={}, batch={}, update={}".format(
                        epoch,
                        index,
                        self.lrscheduler.update,
                    )
                )
                break

            inputs = item["inputs"].to(self.device)
            padding_mask = item["padding_mask"].to(self.device)
            feat_lens = item["feat_lens"].to(self.device)
            token_lens = item["token_lens"].to(self.device)
            target = item["tokens"].to(self.device)
            audio_seconds = item.get("audio_seconds")
            if audio_seconds is not None:
                local_batch_seconds = float(audio_seconds.to(self.device).sum().item())
            else:
                local_batch_seconds = float(feat_lens.sum().item()) * 0.01

            batch_seconds_tensor = torch.tensor(
                local_batch_seconds,
                dtype=torch.float32,
                device=self.device,
            )
            if self.world_size > 1:
                dist.all_reduce(batch_seconds_tensor, op=dist.ReduceOp.SUM)
            global_batch_seconds = float(batch_seconds_tensor.item())
            pending_seconds += global_batch_seconds
            pending_batches += 1

            decoder_input = F.pad(target, (self.context_size, 0), value=-1)
            decoder_input[:, self.context_size - 1] = self.blank_id

            # Apply SpecAugment on the input features during training.
            # `inputs` shape: [B, 1, T, F] (time before freq).
            if self.specaug_prob > 0.0:
                try:
                    B, C, T, feat_dim = inputs.shape
                except Exception:
                    B = inputs.size(0)
                    C = inputs.size(1)
                    T = inputs.size(2)
                    feat_dim = inputs.size(3)

                for b in range(B):
                    if random.random() < self.specaug_prob:
                        x = inputs[b : b + 1]  # [1,1,T,F]
                        # permute to [1,1,F,T] then squeeze channel -> [1,F,T]
                        x_ft = x.permute(0, 1, 3, 2).squeeze(1)
                        # apply multiple freq/time masks if configured
                        for _ in range(self.num_freq_masks):
                            x_ft = self.freq_mask(x_ft)
                        for _ in range(self.num_time_masks):
                            x_ft = self.time_mask(x_ft)
                        # restore shape to [1,1,T,F]
                        x = x_ft.unsqueeze(1).permute(0, 1, 3, 2)
                        inputs[b : b + 1] = x

            enc_out, enc_mask, _ = self.encoder(
                inputs,
                padding_mask=padding_mask,
                feat_lens=feat_lens,
            )

            dec_out = self.decoder(decoder_input)

            enc_len = torch.sum(~enc_mask, dim=-1).to(torch.int32)
            token_lens = token_lens.to(torch.int32)

            logit = self.joiner(enc_out, dec_out)

            target_ = target.to(torch.int32)

            assert logit.dim() == 4
            assert logit.size(0) == target.size(0)
            assert logit.size(2) == target.size(1) + 1
            assert torch.all(enc_len > 0)
            assert torch.all(token_lens > 0)
            assert torch.all(enc_len <= logit.size(1))
            assert torch.all(token_lens <= target.size(1))
            assert torch.all(enc_len >= token_lens), (enc_len, token_lens)

            rnnt_loss = self.loss_fun(
                logit,
                target_,
                enc_len,
                token_lens,
            )

            raw_loss = rnnt_loss

            if not torch.isfinite(raw_loss):
                print("raw_loss is non-finite")
                print("rnnt_loss:", rnnt_loss.detach().item() if torch.isfinite(rnnt_loss) else rnnt_loss)
                print("enc_len:", enc_len)
                print("token_lens:", token_lens)
                print("target min:", target_.min().item(), "target max:", target_.max().item())
                print("enc_out finite:", torch.isfinite(enc_out).all().item())
                print("logit finite:", torch.isfinite(logit).all().item())
                print("logit min:", logit.detach().nan_to_num().min().item())
                print("logit max:", logit.detach().nan_to_num().max().item())
                raise RuntimeError("raw_loss is NaN/Inf")

            if local_batch_seconds > 0.0:
                loss_scale = float(self.world_size) * local_batch_seconds / self.update_interval_seconds
            else:
                loss_scale = 1.0 / self.update_interval_seconds
            loss = raw_loss * loss_scale
            try:
                loss.backward()
            except RuntimeError as e:
                self.log(
                    "backward failed: epoch={}, batch={}, error={}".format(
                        epoch,
                        index,
                        repr(e),
                    )
                )
                self.log(
                    "batch diagnostics: inputs_shape={}, target_shape={}, feat_lens={}, token_lens={}, local_batch_seconds={:.2f}, global_batch_seconds={:.2f}, raw_loss={:.6f}, rnnt_loss={:.6f}".format(
                        tuple(inputs.shape),
                        tuple(target.shape),
                        feat_lens.detach().cpu().tolist(),
                        token_lens.detach().cpu().tolist(),
                        local_batch_seconds,
                        global_batch_seconds,
                        float(raw_loss.detach().item()),
                        float(rnnt_loss.detach().item()),
                    )
                )
                if torch.cuda.is_available():
                    try:
                        self.log(torch.cuda.memory_summary(device=self.device, abbreviated=True))
                    except Exception as mem_e:
                        self.log("failed to collect cuda memory summary: {}".format(mem_e))
                raise

            do_step = pending_seconds >= self.update_interval_seconds or ((index + 1) == num_batches)
            did_step = False
            step_seconds = pending_seconds
            log_lr = self.lrscheduler.get_lr()[0]

            if do_step:
                params = collect_grad_params(models)
                if pending_seconds > 0.0:
                    grad_scale = self.update_interval_seconds / pending_seconds
                    if abs(grad_scale - 1.0) > 1e-6:
                        for p in params:
                            p.grad.mul_(grad_scale)

                local_grads_finite = all(torch.isfinite(p.grad).all().item() for p in params)
                grads_finite_tensor = torch.tensor(
                    1 if local_grads_finite else 0,
                    dtype=torch.int32,
                    device=self.device,
                )
                if self.world_size > 1:
                    dist.all_reduce(grads_finite_tensor, op=dist.ReduceOp.MIN)
                grads_finite = bool(grads_finite_tensor.item())
                if not grads_finite:
                    self.log(
                        "epoch={}, batch={}, skip optimizer step because gradients are non-finite".format(
                            epoch,
                            index,
                        )
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    pending_seconds = 0.0
                    pending_batches = 0
                    continue

                if self.grad_value_clip is not None and self.grad_value_clip > 0:
                    torch.nn.utils.clip_grad_value_(
                        params,
                        clip_value=float(self.grad_value_clip),
                    )

                if self.grad_clip is not None and self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        params,
                        max_norm=self.grad_clip,
                        error_if_nonfinite=True,
                    )

                step_lr = self.lrscheduler.get_lr()[0]
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.lrscheduler.step_update()
                did_step = True
                log_lr = step_lr
                pending_seconds = 0.0
                pending_batches = 0
                if self.max_train_updates > 0 and self.lrscheduler.update >= self.max_train_updates:
                    self.log(
                        "max_train_updates reached: epoch={}, batch={}, update={}".format(
                            epoch,
                            index,
                            self.lrscheduler.update,
                        )
                    )

            total_loss += float(raw_loss.item())
            total_loss_seconds += float(raw_loss.detach().item()) * local_batch_seconds
            total_audio_seconds += local_batch_seconds
            total_batches += 1
            if self.hard_mining_enabled and raw_loss.item() >= self.train_hard_mining_min_loss:
                wavpaths = item.get("wavpaths", [])
                batch_score = float(raw_loss.detach().item())
                for wavpath in wavpaths:
                    hard_rows.append({
                        "wavpath": wavpath,
                        "score": batch_score,
                    })

            if self.local_rank == 0:
                iterator.set_postfix(
                    loss=float(raw_loss.item()),
                    rnnt=float(rnnt_loss.item()),
                    lr=float(log_lr),
                    update=int(self.lrscheduler.update),
                    sec=round(step_seconds, 1),
                )

            if (index + 1) % self.log_interval == 0:
                self.log(
                    "epoch={}, batch={}, update={}, stepped={}, loss={:.6f}, rnnt_loss={:.6f}, local_batch_seconds={:.2f}, global_batch_seconds={:.2f}, pending_seconds={:.2f}, pending_batches={}, lr={:.6e}".format(
                        epoch,
                        index,
                        self.lrscheduler.update,
                        int(did_step),
                        float(raw_loss.item()),
                        float(rnnt_loss.item()),
                        local_batch_seconds,
                        global_batch_seconds,
                        step_seconds,
                        pending_batches if not did_step else 0,
                        log_lr,
                    )
                )

            if self.max_train_updates > 0 and self.lrscheduler.update >= self.max_train_updates:
                break

        if self.local_rank == 0 and isinstance(iterator, tqdm):
            iterator.close()

        gathered_hard_rows = [hard_rows]
        if self.world_size > 1 and self.hard_mining_enabled:
            gathered_hard_rows = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered_hard_rows, hard_rows)

        if self.local_rank == 0 and self.hard_mining_enabled and self.hard_examples_path:
            by_wavpath = {}
            for rows in gathered_hard_rows:
                if not rows:
                    continue
                for row in rows:
                    wavpath = row["wavpath"]
                    prev = by_wavpath.get(wavpath)
                    if prev is None or row["score"] > prev["score"]:
                        by_wavpath[wavpath] = row

            merged = sorted(by_wavpath.values(), key=lambda x: x["score"], reverse=True)
            merged = merged[:self.train_hard_mining_topk]
            lines = [
                "{}\t{:.6f}".format(row["wavpath"], row["score"])
                for row in merged
            ]
            atomic_write_lines(self.hard_examples_path, lines)
            self.log(
                "write train hard examples: path={}, count={}, min_loss={:.4f}, topk={}".format(
                    self.hard_examples_path,
                    len(lines),
                    self.train_hard_mining_min_loss,
                    self.train_hard_mining_topk,
                )
            )

        stats = torch.tensor(
            [total_loss_seconds, total_audio_seconds, total_loss, float(total_batches)],
            dtype=torch.float64,
            device=self.device,
        )
        if self.world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        if float(stats[1].item()) > 0.0:
            return float(stats[0].item() / stats[1].item())
        return float(stats[2].item() / max(stats[3].item(), 1.0))

    @torch.no_grad()
    def val_step(self, epoch):
        self.encoder.eval()
        self.decoder.eval()
        self.joiner.eval()

        self.evalutor.reset()

        total_loss = 0.0
        total_batches = 0
        hard_rows = []

        # validation progress bar (rank 0 only)
        if self.local_rank == 0:
            try:
                total_val_batches = len(self.valLoader)
            except Exception:
                total_val_batches = None
            val_iter = tqdm(self.valLoader, desc=f"Val {epoch+1}/{self.epoch_num}", total=total_val_batches, leave=False)
        else:
            val_iter = self.valLoader

        for index, item in enumerate(val_iter):
            inputs = item["inputs"].to(self.device)
            padding_mask = item["padding_mask"].to(self.device)
            feat_lens = item["feat_lens"].to(self.device)
            token_lens = item["token_lens"].to(self.device)
            target = item["tokens"].to(self.device)

            enc_out, enc_mask, _ = self.encoder(
                inputs,
                padding_mask=padding_mask,
                feat_lens=feat_lens,
            )
            decoder_input = F.pad(target,(self.context_size,0),value=-1)   # [B, U + context]
            decoder_input[:,self.context_size-1]=self.blank_id

            dec_out = self.decoder(decoder_input)

            enc_len = torch.sum(~enc_mask, dim=-1).to(torch.int32)
            token_lens = token_lens.to(torch.int32)

            logit = self.joiner(enc_out, dec_out)
            target_ = target.to(torch.int32)
            rnnt_loss = self.loss_fun(
                logit,
                target_,
                enc_len,
                token_lens,
            )
            loss = rnnt_loss

            total_loss += float(loss.item())
            total_batches += 1

            if self.decode_method == "beam":
                hyps = beam_search_one_batch(
                    encoder_out=enc_out,
                    encoder_mask=enc_mask,
                    decoder_model=self.decoder,
                    joiner_model=self.joiner,
                    blank_id=self.blank_id,
                    context_size=self.context_size,
                    max_sym_per_frame=self.max_sym_per_frame,
                    blank_penalty=self.blank_penalty,
                    beam_size=self.beam_size,
                    vocab_beam=self.vocab_beam,
                    debug=False,
                )
            else:
                hyps = greedy_search_one_batch(
                    encoder_out=enc_out,
                    encoder_mask=enc_mask,
                    decoder_model=self.decoder,
                    joiner_model=self.joiner,
                    blank_id=self.blank_id,
                    context_size=self.context_size,
                    max_sym_per_frame=self.max_sym_per_frame,
                    blank_penalty=self.blank_penalty,
                    debug=False,
                )

            refs = []
            for i in range(target.size(0)):
                ref = target[i, :token_lens[i]].tolist()
                refs.append(ref)

            self.evalutor(hyps, refs)

            if self.hard_mining_enabled:
                wavpaths = item.get("wavpaths", [])
                for i, (hyp_ids, ref_ids) in enumerate(zip(hyps, refs)):
                    hyp_text = self.evalutor.ids_to_text(hyp_ids)
                    ref_text = self.evalutor.ids_to_text(ref_ids)
                    hyp_units = self.evalutor.text_to_units(hyp_text)
                    ref_units = self.evalutor.text_to_units(ref_text)
                    err, _sub, _del, _ins = edit_distance(ref_units, hyp_units)
                    ref_len = max(len(ref_units), 1)
                    err_rate = float(err) / float(ref_len)

                    if err_rate >= self.hard_mining_threshold and i < len(wavpaths):
                        hard_rows.append({
                            "wavpath": wavpaths[i],
                            "err_rate": err_rate,
                            "err": int(err),
                            "ref_len": int(ref_len),
                            "ref_text": ref_text,
                            "hyp_text": hyp_text,
                        })

            # Print a few decoding examples to the log, useful for diagnosing all-blank outputs.
            if self.local_rank == 0 and index < self.num_val_decode_examples:
                self.log("=" * 80)
                self.log("VAL_DECODE_EXAMPLES: epoch={}, batch={}".format(epoch, index))
                self.log(
                    "decode_method={}, blank_penalty={:.2f}, max_sym_per_frame={}, beam_size={}, vocab_beam={}".format(
                        self.decode_method,
                        self.blank_penalty,
                        self.max_sym_per_frame,
                        self.beam_size,
                        self.vocab_beam,
                    )
                )
                hyp_lens = [len(x) for x in hyps]
                ref_lens = [int(x) for x in token_lens.detach().cpu().tolist()]
                self.log("hyp_lens={}".format(hyp_lens))
                self.log("ref_lens={}".format(ref_lens))

                max_show = min(4, len(hyps))
                for k in range(max_show):
                    hyp_ids = hyps[k]
                    ref_ids = refs[k]
                    hyp_text = self.evalutor.ids_to_text(hyp_ids)
                    ref_text = self.evalutor.ids_to_text(ref_ids)
                    self.log(
                        "sample {}:\n"
                        "  hyp_ids={}\n"
                        "  ref_ids={}\n"
                        "  hyp_text={}\n"
                        "  ref_text={}".format(
                            k,
                            format_limited_sequence(hyp_ids),
                            format_limited_sequence(ref_ids),
                            format_limited_text(hyp_text),
                            format_limited_text(ref_text),
                        )
                    )

        if self.local_rank == 0 and isinstance(val_iter, tqdm):
            val_iter.close()

        local_err = torch.tensor(
            [
                self.evalutor.total_err,
                self.evalutor.total_ref,
                self.evalutor.total_sub,
                self.evalutor.total_del,
                self.evalutor.total_ins,
            ],
            dtype=torch.float64,
            device=self.device,
        )

        if self.world_size > 1:
            dist.all_reduce(local_err, op=dist.ReduceOp.SUM)

        gathered_hard_rows = [hard_rows]
        if self.world_size > 1 and self.hard_mining_enabled:
            gathered_hard_rows = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered_hard_rows, hard_rows)

        total_err = float(local_err[0].item())
        total_ref = float(local_err[1].item())
        total_sub = float(local_err[2].item())
        total_del = float(local_err[3].item())
        total_ins = float(local_err[4].item())

        wer = total_err / max(total_ref, 1.0)
        s_rate = total_sub / max(total_ref, 1.0)
        d_rate = total_del / max(total_ref, 1.0)
        i_rate = total_ins / max(total_ref, 1.0)

        loss_stats = torch.tensor(
            [total_loss, float(total_batches)],
            dtype=torch.float64,
            device=self.device,
        )
        if self.world_size > 1:
            dist.all_reduce(loss_stats, op=dist.ReduceOp.SUM)

        avg_loss = float(loss_stats[0].item() / max(loss_stats[1].item(), 1.0))

        self.log(
            "epoch={}, val_loss={:.6f}, val_cer_or_wer={:.6f}, S={:.6f}, D={:.6f}, I={:.6f}".format(
                epoch,
                avg_loss,
                wer,
                s_rate,
                d_rate,
                i_rate,
            )
        )

        if self.local_rank == 0 and self.hard_mining_enabled and self.val_hard_examples_path:
            merged = []
            for rows in gathered_hard_rows:
                if rows:
                    merged.extend(rows)

            merged.sort(key=lambda x: x["err_rate"], reverse=True)
            merged = merged[:self.hard_mining_topk]

            lines = [
                "{}\t{:.6f}\t{}\t{}\t{}\t{}".format(
                    row["wavpath"],
                    row["err_rate"],
                    row["err"],
                    row["ref_len"],
                    row["ref_text"],
                    row["hyp_text"],
                )
                for row in merged
            ]
            atomic_write_lines(self.val_hard_examples_path, lines)
            self.log(
                "write val hard examples: path={}, count={}, threshold={:.4f}, topk={}".format(
                    self.val_hard_examples_path,
                    len(lines),
                    self.hard_mining_threshold,
                    self.hard_mining_topk,
                )
            )

        return avg_loss, wer

    def reset_recent_near_best_checkpoints(self):
        if self.recent_near_best_checkpoints:
            self.log(
                "reset near-best checkpoint averaging window: previous_count={}".format(
                    len(self.recent_near_best_checkpoints)
                )
            )
        self.recent_near_best_checkpoints = []

    def maybe_average_recent_near_best_checkpoints(self, checkpoint_path: str, epoch: int):
        if self.local_rank != 0 or not self.average_near_best_checkpoints:
            return

        checkpoint_path = os.path.abspath(checkpoint_path)
        self.recent_near_best_checkpoints.append((int(epoch), checkpoint_path))
        if len(self.recent_near_best_checkpoints) > self.average_near_best_count:
            self.recent_near_best_checkpoints = self.recent_near_best_checkpoints[
                -self.average_near_best_count :
            ]

        count = len(self.recent_near_best_checkpoints)
        self.log(
            "near-best checkpoint averaging window: count={}/{}".format(
                count,
                self.average_near_best_count,
            )
        )
        if count < self.average_near_best_count:
            return

        window = tuple(path for _epoch, path in self.recent_near_best_checkpoints)
        if window in self.averaged_near_best_windows:
            return

        first_epoch = self.recent_near_best_checkpoints[0][0]
        last_epoch = self.recent_near_best_checkpoints[-1][0]
        out_dir = self.average_checkpoint_dir
        if not os.path.isabs(out_dir):
            out_dir = os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(
            out_dir,
            "avg-near-best-epoch-{}-{}.pt".format(first_epoch, last_epoch),
        )

        try:
            average_checkpoints(list(window), out_path)
            self.averaged_near_best_windows.add(window)
            self.log(
                "save averaged near-best checkpoint: path={}, count={}, epochs={}-{}".format(
                    out_path,
                    self.average_near_best_count,
                    first_epoch,
                    last_epoch,
                )
            )
        except Exception as e:
            self.log(
                "failed to average near-best checkpoints: output={}, error={}".format(
                    out_path,
                    repr(e),
                )
            )

    def train(self):
        early_stop_best = float("inf")
        early_stop_bad_epochs = 0

        # epoch-level progress (only show on rank 0)
        if self.local_rank == 0:
            epoch_iter = tqdm(range(self.start_epoch, self.epoch_num), desc="Epochs", total=self.epoch_num - self.start_epoch)
        else:
            epoch_iter = range(self.start_epoch, self.epoch_num)

        for e in epoch_iter:
            self.current_epoch = e

            if self.train_sampler is not None:
                self.train_sampler.set_epoch(e)
                if hasattr(self.train_sampler, "hard_examples_path") and self.hard_examples_path:
                    self.train_sampler.hard_examples_path = self.hard_examples_path
                if hasattr(self.train_sampler, "_load_hard_indices"):
                    self.train_sampler.hard_indices = self.train_sampler._load_hard_indices(
                        getattr(self.train_sampler, "hard_examples_path", None)
                    )

            train_loss = self.train_step(e)
            self.log("epoch={}, train_loss={:.6f}".format(e, train_loss))

            reached_max_updates = (
                self.max_train_updates > 0
                and self.lrscheduler.update >= self.max_train_updates
            )

            if self.valid_interval > 0 and e % self.valid_interval == 0:
                val_loss, wer = self.val_step(e)
                train_loss_is_finite = math.isfinite(float(train_loss))
                val_loss_is_finite = math.isfinite(float(val_loss))
                wer_is_finite = math.isfinite(float(wer))
                can_save_checkpoint = (
                    self.local_rank == 0
                    and self.save_checkpoints
                    and train_loss_is_finite
                    and val_loss_is_finite
                    and wer_is_finite
                )

                if self.local_rank == 0 and self.save_checkpoints and not can_save_checkpoint:
                    self.log(
                        "skip checkpoint save because metrics are non-finite: train_loss={}, val_loss={}, val_wer={}".format(
                            train_loss,
                            val_loss,
                            wer,
                        )
                    )

                best_wer_is_finite = math.isfinite(float(self.best_wer))
                best_val_loss_is_finite = math.isfinite(float(self.best_val_loss))
                best_ref_is_finite = best_wer_is_finite and best_val_loss_is_finite
                val_loss_delta_to_best = (
                    float(val_loss) - float(self.best_val_loss)
                    if best_val_loss_is_finite
                    else float("-inf")
                )
                cer_delta_to_best = (
                    float(wer) - float(self.best_wer)
                    if best_wer_is_finite
                    else float("-inf")
                )
                is_better_best = (
                    val_loss_is_finite
                    and wer_is_finite
                    and (
                        not best_wer_is_finite
                        or (
                            wer
                            <= self.best_wer
                            - self.best_checkpoint_min_cer_improvement
                        )
                    )
                    and (
                        not best_val_loss_is_finite
                        or val_loss_delta_to_best
                        <= self.best_checkpoint_val_loss_delta
                    )
                )
                near_best_checkpoint = (
                    is_better_best
                    or (
                        best_ref_is_finite
                        and val_loss_is_finite
                        and wer_is_finite
                        and val_loss_delta_to_best
                        <= self.best_checkpoint_val_loss_delta
                        and cer_delta_to_best
                        < self.best_checkpoint_cer_delta
                    )
                )

                if is_better_best:
                    self.best_wer = float(wer)
                    self.best_val_loss = float(val_loss)

                # Always save latest checkpoint after validation.
                if can_save_checkpoint:
                    self.save(
                        epoch=e,
                        filename="latest.pt",
                        args={
                            "best_wer": self.best_wer,
                            "best_val_loss": self.best_val_loss,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_wer": wer,
                            "is_best": False,
                            "is_near_best": near_best_checkpoint,
                            "val_loss_delta_to_best": val_loss_delta_to_best,
                            "cer_delta_to_best": cer_delta_to_best,
                        },
                    )

                # WER/CER 越小越好；同时要求 val_loss 不能比最好模型差太多。
                if is_better_best and can_save_checkpoint:
                    self.save(
                        epoch=e,
                        filename="best.pt",
                        args={
                            "best_wer": self.best_wer,
                            "best_val_loss": self.best_val_loss,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_wer": wer,
                            "is_best": True,
                            "is_near_best": near_best_checkpoint,
                            "val_loss_delta_to_best": val_loss_delta_to_best,
                            "cer_delta_to_best": cer_delta_to_best,
                        },
                    )

                if (
                    can_save_checkpoint
                    and self.save_near_best_checkpoints
                    and near_best_checkpoint
                ):
                    near_best_checkpoint_path = self.save(
                        epoch=e,
                        filename="epoch-{}-wer-{:.6f}-loss-{:.6f}.pt".format(
                            e,
                            float(wer),
                            float(val_loss),
                        ),
                        args={
                            "best_wer": self.best_wer,
                            "best_val_loss": self.best_val_loss,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_wer": wer,
                            "is_best": is_better_best,
                            "is_near_best": True,
                            "val_loss_delta_to_best": val_loss_delta_to_best,
                            "cer_delta_to_best": cer_delta_to_best,
                            "best_checkpoint_val_loss_delta": self.best_checkpoint_val_loss_delta,
                            "best_checkpoint_cer_delta": self.best_checkpoint_cer_delta,
                        },
                    )
                    self.maybe_average_recent_near_best_checkpoints(
                        near_best_checkpoint_path,
                        e,
                    )
                else:
                    if self.local_rank == 0:
                        self.reset_recent_near_best_checkpoints()
                    if can_save_checkpoint and self.local_rank == 0:
                        self.log(
                            "skip epoch checkpoint: epoch={}, val_loss_delta_to_best={:.6f}, cer_delta_to_best={:.6f}, thresholds=({:.6f}, {:.6f})".format(
                                e,
                                val_loss_delta_to_best,
                                cer_delta_to_best,
                                self.best_checkpoint_val_loss_delta,
                                self.best_checkpoint_cer_delta,
                            )
                        )
                       
            if self.early_stop_metric == "train_loss" and self.early_stop_patience > 0:
                metric_is_finite = math.isfinite(float(train_loss))
                improved = (
                    metric_is_finite
                    and float(train_loss) < early_stop_best - self.early_stop_min_delta
                )

                if e < self.early_stop_start_epoch:
                    if metric_is_finite and float(train_loss) < early_stop_best:
                        early_stop_best = float(train_loss)
                    early_stop_bad_epochs = 0
                elif improved:
                    early_stop_best = float(train_loss)
                    early_stop_bad_epochs = 0
                else:
                    early_stop_bad_epochs += 1

                self.log(
                    "early_stop_check: epoch={}, metric={}, value={:.6f}, best={:.6f}, bad_epochs={}, patience={}, min_delta={:.6f}".format(
                        e,
                        self.early_stop_metric,
                        float(train_loss),
                        early_stop_best,
                        early_stop_bad_epochs,
                        self.early_stop_patience,
                        self.early_stop_min_delta,
                    )
                )

                if e >= self.early_stop_start_epoch and early_stop_bad_epochs >= self.early_stop_patience:
                    self.log(
                        "early_stop: epoch={}, metric={}, best={:.6f}, value={:.6f}".format(
                            e,
                            self.early_stop_metric,
                            early_stop_best,
                            float(train_loss),
                        )
                    )
                    break

            if reached_max_updates:
                self.log(
                    "stop training because max_train_updates reached: update={}".format(
                        self.lrscheduler.update
                    )
                )
                break

            if self.world_size > 1:
                torch.distributed.barrier()
            if self.local_rank == 0 and isinstance(epoch_iter, tqdm):
                epoch_iter.set_postfix(
                    best_wer=self.best_wer,
                    best_val_loss=self.best_val_loss,
                )
    def save(self, epoch: int, args: dict, filename: str):
        if self.local_rank != 0:
            return

        if args is None:
            args = {}

        checkpoint = {
            "epoch": epoch,
            "best_wer": self.best_wer,
            "best_val_loss": self.best_val_loss,
            "encoder": unwrap_ddp(self.encoder).state_dict(),
            "decoder": unwrap_ddp(self.decoder).state_dict(),
            "joiner": unwrap_ddp(self.joiner).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.lrscheduler.state_dict() if hasattr(self.lrscheduler, "state_dict") else None,
            "args": args,
        }

        path = os.path.join(self.logdir, filename)
        torch.save(checkpoint, path)
        self.log("save checkpoint to {}".format(path))
        return path

    def load(self, checkpoint_path: str):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        unwrap_ddp(self.encoder).load_state_dict(checkpoint["encoder"], strict=True)
        unwrap_ddp(self.decoder).load_state_dict(checkpoint["decoder"], strict=True)
        unwrap_ddp(self.joiner).load_state_dict(checkpoint["joiner"], strict=True)

        optimizer_loaded = False
        if self.load_optimizer_state and "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
                optimizer_loaded = True
            except ValueError as e:
                self.log("skip optimizer state because checkpoint parameter groups differ: {}".format(e))
        elif not self.load_optimizer_state:
            self.log("skip optimizer state by config")

        if self.load_scheduler_state and "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            if hasattr(self.lrscheduler, "load_state_dict"):
                if optimizer_loaded:
                    self.lrscheduler.load_state_dict(checkpoint["scheduler"])
                else:
                    self.log("skip scheduler state because optimizer state was not loaded")
        elif not self.load_scheduler_state:
            self.log("skip scheduler state by config")

        self.start_epoch = int(checkpoint.get("epoch", 0)) + 1
        self.best_wer = float(checkpoint.get("best_wer", float("inf")))
        checkpoint_args = checkpoint.get("args", {}) or {}
        self.best_val_loss = float(
            checkpoint.get(
                "best_val_loss",
                checkpoint_args.get("best_val_loss", checkpoint_args.get("val_loss", float("inf"))),
            )
        )
        self.log(
            "load checkpoint from {}, start_epoch={}, best_wer={:.6f}, best_val_loss={:.6f}, lr={:.6e}".format(
                checkpoint_path,
                self.start_epoch,
                self.best_wer,
                self.best_val_loss,
                self.lrscheduler.get_lr()[0],
            )
        )



def ddp_setup():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0, 0, 1

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    return local_rank, rank, world_size


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()




def main(**kwargs:dict):
    local_rank, rank, world_size = ddp_setup()

    train_set=featureDataset(**kwargs["trainset"])
    train_sampler=DistributedBucketSampler(train_set,**kwargs["traindataLoader"])
    num_workers=kwargs["traindataLoader"].get("num_workers",4)
    pin_memory=kwargs["traindataLoader"].get("pin_memory",True)
    trainLoader=DataLoader(train_set,batch_sampler=train_sampler,collate_fn=feature_collate_fn,num_workers=num_workers,pin_memory=pin_memory)

    val_set=featureDataset(**kwargs["validset"])
    val_sampler=DistributedBucketSampler(val_set,**kwargs["vailddataLoader"])
    num_workers=kwargs["vailddataLoader"].get("num_workers",4)
    pin_memory=kwargs["vailddataLoader"].get("pin_memory",True)
    valLoader=DataLoader(val_set,batch_sampler=val_sampler,collate_fn=feature_collate_fn,num_workers=num_workers,pin_memory=pin_memory)

    encoder = zipformer(**kwargs["zipformer_s"])
    dec=decoder(**kwargs["decoder"])
    join=joiner(**kwargs["joiner"])

    evalutor=Evaluation(**kwargs["evalutor"])

    trainer=Trainer(
        local_rank=local_rank,
        world_size=world_size,
        train_sampler=train_sampler,
        encoder=encoder,
        decoder=dec,
        joiner=join,
        evalutor=evalutor,
        trainLoader=trainLoader,
        valLoader=valLoader,
        **kwargs["trainer"],
    )
    resume_from_checkpoint = kwargs["trainer"].get("resume_from_checkpoint", True)
    checkpoint_path = os.path.join(kwargs["trainer"]["logdir"], "latest.pt")
    try:
        if resume_from_checkpoint and os.path.exists(checkpoint_path):
            trainer.load(checkpoint_path)
        elif not resume_from_checkpoint and rank == 0:
            trainer.log("resume_from_checkpoint is false, train from scratch")
        elif rank == 0:
            trainer.log("checkpoint not found: {}, train from scratch".format(checkpoint_path))
        trainer.train()
    finally:
        cleanup()



if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configure.yaml",
        help="Path to the YAML training config.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    main(**config)
