import os
import math
import json
import torch
import torchaudio
import random
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
import kaldi_native_fbank as knf
from pathlib import Path
import torch.distributed as dist

class AudioAugment:
    def __init__(self,sample_rate=16000,n_mels:int=80,noise_prob=0.5,rir_prob=0.3,speed_prob=0.3,volume_prob=0.5,specaug_prob=0.5,**kwargs):
        self.sample_rate=sample_rate
        self.noise_prob=noise_prob
        self.rir_prob = rir_prob
        self.speed_prob = speed_prob
        self.volume_prob = volume_prob
        self.specaug_prob = specaug_prob
        self.n_mels=n_mels

        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=20)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=30)

    def add_noise(self,wav,noise,snr_db=None):
        """
        wav: [1,T]
        noise: [1,T] or [1,N]
        """
        if snr_db is None:
            snr_db=random.uniform(5,20)
        t = wav.shape[-1]

        if noise.shape[-1] < t:
            repeat = t // noise.shape[-1] + 1
            noise = noise.repeat(1, repeat)

        start = random.randint(0, noise.shape[-1] - t)
        noise = noise[:, start:start + t]

        wav_power = wav.pow(2).mean()
        noise_power = noise.pow(2).mean() + 1e-8

        snr = 10 ** (snr_db / 10)
        scale = torch.sqrt(wav_power / (snr * noise_power))

        noisy = wav + scale * noise
        return noisy.clamp(-1.0, 1.0)
    
    def apply_volume(self,wav):
        gain_db=random.uniform(-6,6)
        gain = 10 ** (gain_db / 20)
        return (wav * gain).clamp(-1.0, 1.0)
    
    def apply_speed(self, wav):
        """
        wav: [1, T]
        速度扰动: 0.9x / 1.0x / 1.1x
        不依赖 torchaudio.sox_effects
        """
        speed = random.choice([0.9, 1.0, 1.1])

        if speed == 1.0:
            return wav

        orig_len = wav.shape[-1]

        # speed < 1.0: 变慢，长度变长
        # speed > 1.0: 变快，长度变短
        new_len = int(orig_len / speed)

        wav = wav.unsqueeze(0)  # [1, 1, T]

        wav = F.interpolate(
            wav,
            size=new_len,
            mode="linear",
            align_corners=False,
        )

        wav = wav.squeeze(0)  # [1, new_len]

        return wav.clamp(-1.0, 1.0)

    def apply_rir(self, wav, rir):
        """
        wav: [1, T]
        rir: [1, R]
        """
        orig_len = wav.shape[-1]

        rir = rir / (torch.norm(rir, p=2) + 1e-8)

        wav_ = wav.unsqueeze(0)   # [1, 1, T]
        rir_ = rir.unsqueeze(0)   # [1, 1, R]

        out = F.conv1d(
            wav_,
            rir_.flip(-1),
            padding=rir_.shape[-1] - 1,
        )

        out = out.squeeze(0)
        out = out[:, :orig_len]

        return out.clamp(-1.0, 1.0)
    

    def _fbank_from_wav(self, wav,n_mel:int):
        """
        Compute log-fbank using kaldi_native_fbank.OnlineFbank.
        Input: `wav` torch.Tensor with shape [1, T] or [T].
        Output: torch.Tensor with shape [T_frames, num_bins].
        """
        # prepare numpy 1-D waveform
        if isinstance(wav, torch.Tensor):
            arr = wav.squeeze(0).cpu().numpy()
        else:
            arr = np.asarray(wav, dtype=np.float32).squeeze()
        arr = arr.astype(np.float32)

        # configure options to match previous torchaudio settings
        opt = knf.FbankOptions()
        opt.frame_opts.samp_freq = float(self.sample_rate)
        opt.mel_opts.num_bins = n_mel
        opt.mel_opts.low_freq=20.0
        opt.mel_opts.high_freq=-400.0
        opt.frame_opts.frame_length_ms = 25.0
        opt.frame_opts.frame_shift_ms = 10.0
        opt.frame_opts.dither = 0.0
        opt.frame_opts.remove_dc_offset=True
        opt.frame_opts.window_type="povey"

        online = knf.OnlineFbank(opt)
        online.accept_waveform(float(self.sample_rate), arr)
        online.input_finished()

        # num_frames_ready may be a property or a callable depending on binding
        n_ready = online.num_frames_ready() if callable(online.num_frames_ready) else online.num_frames_ready
        n_ready = int(n_ready)

        if n_ready <= 0:
            return torch.empty((0, opt.mel_opts.num_bins), dtype=torch.float32)

        frames = [online.get_frame(i).copy() for i in range(n_ready)]
        online.pop(n_ready)

        frames_np = np.stack(frames, axis=0)
        return torch.from_numpy(frames_np)
    
    def __call__(self, wav, noise=None, rir=None, return_fbank=False):
        """
        wav: [1, T]
        noise: 可选 [1, N]
        rir: 可选 [1, R]
        """

        if random.random() < self.volume_prob:
            wav = self.apply_volume(wav)

        if random.random() < self.speed_prob:
            wav = self.apply_speed(wav)

        if noise is not None and random.random() < self.noise_prob:
            wav = self.add_noise(wav, noise)

        if rir is not None and random.random() < self.rir_prob:
            wav = self.apply_rir(wav, rir)

        if return_fbank:
            # use kaldi_native_fbank via helper for consistent behavior
            fbank = self._fbank_from_wav(wav,self.n_mels)

            if random.random() < self.specaug_prob:
                fbank = fbank.transpose(0, 1).unsqueeze(0)
                fbank = self.freq_mask(fbank)
                fbank = self.time_mask(fbank)
                fbank = fbank.squeeze(0).transpose(0, 1)

            return fbank

        return wav


class featureDataset(Dataset):
    def __init__(
        self,
        folder: str,
        labelPath: str,
        tokenPath: str,
        rirnoisePath: str,
        audioAug_arg: dict,
        train: bool = True,
        precompute_feat_len: bool = True,
        length_cache_path: str|None = None,
        fbank_folder: str|None = None,
        prefer_fbank: bool = True,
        max_samples: int|None = None,
    ):
        self.folder = folder
        self.labelPath = labelPath
        self.tokenPath = tokenPath
        self.rirnoisePath = rirnoisePath
        self.train = train
        self.fbank_folder = fbank_folder
        self.prefer_fbank = prefer_fbank

        if audioAug_arg is None:
            audioAug_arg = {}

        self.audioAug = AudioAugment(**audioAug_arg)
        self.sample_rate = self.audioAug.sample_rate

        # 1. 读取 token 表
        token2id = dict()
        id2token = dict()

        with open(tokenPath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) != 2:
                    raise ValueError(f"Bad token line: {line}")

                token, idx = parts[0], int(parts[1])
                token2id[token] = idx
                id2token[idx] = token

        self.token2id = token2id
        self.id2token = id2token

        self.unk_id = self.token2id.get("<unk>",None)

        self.blank_id=self.token2id.get("<blank>",0)

        # 2. 读取 wav + label
        wavlabel = []

        with open(labelPath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # 兼容：
                # wav_path 文本
                # 或者 wav_path 后面有空格文本
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError(f"Bad label line: {line}")

                wavpath, label = parts

                # 如果 wavpath 是相对路径，则拼接 folder
                if not os.path.isabs(wavpath):
                    wavpath = os.path.join(folder, wavpath)

                token_ids = self.text_to_ids(label)

                if len(token_ids) == 0:
                    continue

                wavlabel.append({"wavpath": wavpath,"text": label,"tokens": token_ids,})

        if max_samples is not None:
            wavlabel = wavlabel[: int(max_samples)]

        self.wavlabel = wavlabel

        # 3. 预计算每条样本的 fbank 帧长（可选），以便后续根据长度做 bucket/分组
        if precompute_feat_len:
            self.lengths = self._load_or_compute_lengths(length_cache_path)
        else:
            # 保持与 wavlabel 对齐的占位长度列表
            self.lengths = [0] * len(self.wavlabel)

        # 4. 扫描 RIR / noise
        self.rir_list = []
        self.noise_list = []

        if rirnoisePath is not None and os.path.exists(rirnoisePath):
            self.rir_list, self.noise_list = self.scan_rir_noise(rirnoisePath)

    def wavpath_to_fbank_path(self, wavpath: str):
        if not self.fbank_folder:
            return None

        wavpath_abs = self._normalize_path(wavpath)
        folder_abs = self._normalize_path(self.folder)

        try:
            rel = os.path.relpath(wavpath_abs, folder_abs)
        except ValueError:
            rel = os.path.basename(wavpath_abs)

        rel_no_ext = os.path.splitext(rel)[0]
        return os.path.join(self.fbank_folder, rel_no_ext + ".pt")

    def _should_log(self):
        if not dist.is_available() or not dist.is_initialized():
            return True
        return dist.get_rank() == 0

    def _normalize_path(self, path: str):
        return os.path.abspath(os.path.expanduser(path))

    def _cache_matches_dataset(self, payload):
        if not isinstance(payload, dict):
            return False

        paths = [
            self._normalize_path(self.wavpath_to_fbank_path(x["wavpath"]) or x["wavpath"])
            for x in self.wavlabel
        ]
        cached_wavpaths = payload.get("wavpaths")
        cached_lengths = payload.get("lengths")

        return (
            payload.get("sample_rate") == self.sample_rate
            and cached_wavpaths == paths
            and isinstance(cached_lengths, list)
            and len(cached_lengths) == len(self.wavlabel)
        )

    def _load_or_compute_lengths(self, length_cache_path: str|None):
        if length_cache_path:
            length_cache_path = self._normalize_path(length_cache_path)
            if os.path.exists(length_cache_path):
                try:
                    with open(length_cache_path, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    if self._cache_matches_dataset(payload):
                        if self._should_log():
                            print(
                                "Loaded feature length cache: {} ({} samples)".format(
                                    length_cache_path,
                                    len(payload["lengths"]),
                                ),
                                flush=True,
                            )
                        return [int(x) for x in payload["lengths"]]
                    elif self._should_log():
                        print("Feature length cache is stale: {}".format(length_cache_path), flush=True)
                except Exception as e:
                    if self._should_log():
                        print("Warning: failed to load length cache {}: {}".format(length_cache_path, e), flush=True)

        lengths = self._compute_feat_lengths()

        if length_cache_path:
            try:
                os.makedirs(os.path.dirname(length_cache_path), exist_ok=True)
                payload = {
                    "sample_rate": self.sample_rate,
                    "wavpaths": [
                        self._normalize_path(self.wavpath_to_fbank_path(x["wavpath"]) or x["wavpath"])
                        for x in self.wavlabel
                    ],
                    "lengths": [int(x) for x in lengths],
                }
                tmp_path = length_cache_path + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                os.replace(tmp_path, length_cache_path)
                if self._should_log():
                    print("Saved feature length cache: {}".format(length_cache_path), flush=True)
            except Exception as e:
                if self._should_log():
                    print("Warning: failed to save length cache {}: {}".format(length_cache_path, e), flush=True)

        return lengths

    def _compute_feat_lengths(self):
        frame_len = int(round(self.sample_rate * 0.025))
        frame_shift = int(round(self.sample_rate * 0.01))
        lengths = []

        if self._should_log():
            print(
                "Precomputing feature lengths for {} samples from {}".format(
                    len(self.wavlabel),
                    self.labelPath,
                ),
                flush=True,
            )

        for i, item in enumerate(self.wavlabel):
            wavpath = item["wavpath"]
            n_frames = 0
            try:
                fbank_path = self.wavpath_to_fbank_path(wavpath)
                if self.prefer_fbank and fbank_path and os.path.exists(fbank_path):
                    feat = torch.load(fbank_path, map_location="cpu")
                    n_frames = int(feat.shape[0])
                else:
                    info_fn = getattr(torchaudio, "info", None)
                    info = info_fn(wavpath) if info_fn is not None else None

                    if info is not None:
                        num_samples = int(getattr(info, "num_frames", 0))
                        src_sr = getattr(info, "sample_rate", getattr(info, "samplerate", self.sample_rate))
                    else:
                        num_samples = 0
                        src_sr = self.sample_rate

                    if num_samples <= 0:
                        w, sr = torchaudio.load(wavpath)
                        num_samples = int(w.shape[-1])
                        src_sr = int(sr)

                    if src_sr != self.sample_rate:
                        num_samples_resampled = int(round(num_samples * (self.sample_rate / float(src_sr))))
                    else:
                        num_samples_resampled = num_samples

                    if num_samples_resampled >= frame_len:
                        n_frames = 1 + max(0, (num_samples_resampled - frame_len) // frame_shift)
                    else:
                        n_frames = 1 if num_samples_resampled > 0 else 0
            except Exception as e:
                print("Warning: failed to precompute feature length for {}: {}".format(wavpath, e), flush=True)
                n_frames = 0

            lengths.append(n_frames)

            if self._should_log() and (i + 1) % 5000 == 0:
                print(
                    "Precomputed feature lengths: {}/{}".format(i + 1, len(self.wavlabel)),
                    flush=True,
                )

        return lengths

    def text_to_ids(self, text: str):
        """
        中文 ASR 推荐直接按字切。
        英文/数字也会按字符切。
        """
        ids = []

        for ch in text.strip():
            # 跳过空格
            if ch.isspace():
                continue

            if ch in self.token2id:
                ids.append(self.token2id[ch])
            else:
                if self.unk_id is not None:
                    ids.append(self.unk_id)
                else:
                    # 如果没有 unk，则直接丢掉未知字符
                    continue

        return ids

    def scan_rir_noise(self, root):
        """
        扫描 RIRS_NOISES 目录。
        简单规则：
        - simulated_rirs 下面的 wav 当作 RIR
        - real_rirs_isotropic_noises 里面包含 rir/impulse 的当作 RIR
        - pointsource_noises 下面的 wav 当作 noise
        - real_rirs_isotropic_noises 里面包含 noise 的当作 noise
        """
        root = Path(root)

        rir_list = []
        noise_list = []

        for wav in root.rglob("*.wav"):
            p = str(wav).lower()

            if "pointsource_noises" in p:
                noise_list.append(str(wav))
            elif "simulated_rirs" in p:
                rir_list.append(str(wav))
            elif "real_rirs_isotropic_noises" in p:
                if "noise" in p:
                    noise_list.append(str(wav))
                elif "rir" in p or "impulse" in p:
                    rir_list.append(str(wav))
                else:
                    # real_rirs_isotropic_noises 里不确定的 wav，默认作为 RIR 更安全
                    rir_list.append(str(wav))

        return rir_list, noise_list

    def load_wav(self, wavpath: str):
        wav, sr = torchaudio.load(wavpath)

        # 多通道转单通道
        if wav.dim() == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        # 重采样
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(
                wav,
                orig_freq=sr,
                new_freq=self.sample_rate,
            )

        wav = wav.float()

        # 防止幅度异常
        max_abs = wav.abs().max()
        if max_abs > 1.0:
            wav = wav / max_abs

        return wav

    def load_fbank(self, wavpath: str):
        fbank_path = self.wavpath_to_fbank_path(wavpath)
        if not fbank_path or not os.path.exists(fbank_path):
            return None

        feat = torch.load(fbank_path, map_location="cpu")
        if isinstance(feat, dict):
            feat = feat.get("feat", feat.get("fbank"))
        if feat is None:
            raise ValueError("Bad fbank file without feat/fbank tensor: {}".format(fbank_path))
        return feat.float()

    def random_load_noise(self):
        if len(self.noise_list) == 0:
            return None

        noise_path = random.choice(self.noise_list)

        try:
            noise = self.load_wav(noise_path)
        except Exception:
            return None

        return noise

    def random_load_rir(self):
        if len(self.rir_list) == 0:
            return None

        rir_path = random.choice(self.rir_list)

        try:
            rir = self.load_wav(rir_path)
        except Exception:
            return None

        return rir

    def __getitem__(self, index):
        item = self.wavlabel[index]

        wavpath = item["wavpath"]
        text = item["text"]
        tokens = item["tokens"]

        feat = self.load_fbank(wavpath) if self.prefer_fbank else None
        if feat is None:
            wav = self.load_wav(wavpath)

            noise = None
            rir = None

            if self.train:
                noise = self.random_load_noise()
                rir = self.random_load_rir()

                feat = self.audioAug(wav,noise=noise,rir=rir,return_fbank=True,)
            else:
                # 验证/测试阶段不要做增强，只提 fbank
                feat = self.audioAug._fbank_from_wav(wav,self.audioAug.n_mels,)

        tokens = torch.tensor(tokens, dtype=torch.long)

        return {
            "index": index,
            "feat": feat,                         # [T, F]
            "feat_len": torch.tensor(feat.shape[0], dtype=torch.long),
            "audio_seconds": float(feat.shape[0]) * 0.01,
            "tokens": tokens,                     # [U]
            "token_len": torch.tensor(tokens.numel(), dtype=torch.long),
            "text": text,
            "wavpath": wavpath,
        }

    def __len__(self):
        return len(self.wavlabel)


def feature_collate_fn(batch):
    """
    batch item:
    {
        "feat": [T, F],
        "feat_len": scalar,
        "tokens": [U],
        "token_len": scalar,
        "text": str,
        "wavpath": str,
    }
    """

    feats = [x["feat"] for x in batch]
    tokens = [x["tokens"] for x in batch]

    feat_lens = torch.tensor(
        [x["feat"].shape[0] for x in batch],
        dtype=torch.long,
    )
    audio_seconds = torch.tensor(
        [float(x.get("audio_seconds", x["feat"].shape[0] * 0.01)) for x in batch],
        dtype=torch.float32,
    )

    token_lens = torch.tensor(
        [x["tokens"].numel() for x in batch],
        dtype=torch.long,
    )

    max_feat_len = max(x.shape[0] for x in feats)
    feat_dim = feats[0].shape[1]

    max_token_len = max(x.numel() for x in tokens)

    batch_size = len(batch)

    padded_feats = torch.zeros(
        batch_size,
        max_feat_len,
        feat_dim,
        dtype=torch.float32,
    )

    padded_tokens = torch.full(
        (batch_size, max_token_len),
        fill_value=-1,
        dtype=torch.long,
    )

    for i in range(batch_size):
        t = feats[i].shape[0]
        u = tokens[i].numel()

        feat = feats[i].float()
        if t > 1:
            mean = feat.mean(dim=0, keepdim=True)
            std = feat.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
            feat = (feat - mean) / std
        else:
            feat = feat - feat.mean(dim=0, keepdim=True)

        padded_feats[i, :t, :] = feat
        padded_tokens[i, :u] = tokens[i]

    texts = [x["text"] for x in batch]
    wavpaths = [x["wavpath"] for x in batch]
    indices = torch.tensor([x["index"] for x in batch], dtype=torch.long)

    # Build model-ready inputs for zipformer: [B, 1, T, F]
    inputs = padded_feats.unsqueeze(1)  # [B, 1, T, F]

    feat_lens_list = [int(x) for x in feat_lens.tolist()]
    seq_out_lens = []
    for L in feat_lens_list:
        l3=(L-7)//2
        if(l3<=0):
            print("Warning: input feature length too short, may cause issues in zipformer. Consider filtering out samples with very short duration or using smaller frame_length/frame_shift.")
        seq_out_lens.append(l3)

    max_seq_out = max(seq_out_lens) if len(seq_out_lens) > 0 else 0
    if max_seq_out > 0:
        padding_mask = torch.zeros((batch_size, max_seq_out), dtype=torch.bool)
        for i, l in enumerate(seq_out_lens):
            if l < max_seq_out:
                padding_mask[i, l:] = True
    else:
        padding_mask = torch.zeros((batch_size, 0), dtype=torch.bool)


    return {
        "feats": padded_feats,       # [B, T, F] (original interface)
        "inputs": inputs,            # [B, 1, T, F] model-ready
        "feat_lens": feat_lens,      # [B]
        "audio_seconds": audio_seconds,  # [B]
        "padding_mask": padding_mask,# [B, T_enc] True means padded
        "tokens": padded_tokens,     # [B, U]
        "token_lens": token_lens,    # [B]
        "texts": texts,
        "wavpaths": wavpaths,
        "indices": indices,
    }


class DistributedBucketSampler(Sampler):
    def __init__(
        self,
        dataset,
        batch_size: int,
        num_replicas: int|None = None,
        rank: int|None = None,
        shuffle: bool = True,
        drop_last: bool = False,
        bucket_size: int = 100,
        seed: int = 0,
        hard_examples_path: str|None = None,
        hard_example_weight: int = 1,
        hard_example_max_ratio: float = 0.5,
        **kwargs,
    ):

        if num_replicas is None:
            if dist.is_available() and dist.is_initialized():
                num_replicas = dist.get_world_size()
            else:
                num_replicas = 1

        if rank is None:
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = 0

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket_size = bucket_size * batch_size
        self.seed = seed
        self.epoch = 0
        self.hard_examples_path = hard_examples_path
        self.hard_example_weight = max(1, int(hard_example_weight))
        self.hard_example_max_ratio = max(0.0, float(hard_example_max_ratio))

        if not hasattr(dataset, "lengths"):
            raise ValueError("dataset must have `lengths`, e.g. featureDataset.lengths")

        self.lengths = dataset.lengths
        self.hard_indices = self._load_hard_indices(hard_examples_path)

    def _normalize_path(self, path: str):
        return os.path.abspath(os.path.expanduser(path))

    def _load_hard_indices(self, hard_examples_path: str|None):
        if not hard_examples_path:
            return []

        if not os.path.exists(hard_examples_path):
            return []

        wavpath_to_indices = {}
        for i, item in enumerate(self.dataset.wavlabel):
            wavpath = self._normalize_path(item["wavpath"])
            wavpath_to_indices.setdefault(wavpath, []).append(i)

        hard_indices = []
        with open(hard_examples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # 支持格式：
                #   /path/to/a.wav
                #   /path/to/a.wav 0.83
                #   /path/to/a.wav<TAB>0.83<TAB>ref/hyp...
                wavpath = line.split()[0]
                if not os.path.isabs(wavpath):
                    wavpath = os.path.join(getattr(self.dataset, "folder", ""), wavpath)
                wavpath = self._normalize_path(wavpath)

                hard_indices.extend(wavpath_to_indices.get(wavpath, []))

        return sorted(set(hard_indices))

    def _epoch_indices(self, generator):
        n = len(self.dataset)

        if self.shuffle:
            indices = torch.randperm(n, generator=generator).tolist()
        else:
            indices = list(range(n))

        if self.hard_indices and self.hard_example_weight > 1:
            repeat = self.hard_example_weight - 1
            extra = self.hard_indices * repeat

            max_extra = int(n * self.hard_example_max_ratio)
            if self.hard_example_max_ratio > 0 and len(extra) > max_extra:
                perm = torch.randperm(len(extra), generator=generator).tolist()
                extra = [extra[i] for i in perm[:max_extra]]

            indices.extend(extra)

            if self.shuffle:
                order = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[i] for i in order]

        return indices

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = self._epoch_indices(g)

        batches = []

        # 先随机切大 bucket，再在 bucket 内按长度排序
        for i in range(0, len(indices), self.bucket_size):
            bucket = indices[i:i + self.bucket_size]

            bucket.sort(key=lambda idx: self.lengths[idx])

            for j in range(0, len(bucket), self.batch_size):
                batch = bucket[j:j + self.batch_size]

                if len(batch) < self.batch_size and self.drop_last:
                    continue

                batches.append(batch)

        # 打乱 batch 顺序，但每个 batch 内仍然长度接近
        if self.shuffle and len(batches) > 0:
            order = torch.randperm(len(batches), generator=g).tolist()
            batches = [batches[i] for i in order]

        # 让每个 rank 拿到相同数量的 batch
        if self.drop_last:
            total_batches = len(batches) // self.num_replicas * self.num_replicas
            batches = batches[:total_batches]
        else:
            total_batches = math.ceil(len(batches) / self.num_replicas) * self.num_replicas

            if len(batches) < total_batches:
                pad_num = total_batches - len(batches)
                batches += batches[:pad_num]

        # 按 batch 维度切分给不同 rank
        rank_batches = batches[self.rank:total_batches:self.num_replicas]

        return iter(rank_batches)

    def __len__(self):
        n = len(self.dataset)
        if self.hard_indices and self.hard_example_weight > 1:
            extra = len(self.hard_indices) * (self.hard_example_weight - 1)
            if self.hard_example_max_ratio > 0:
                extra = min(extra, int(n * self.hard_example_max_ratio))
            n += extra

        if self.drop_last:
            num_batches = n // self.batch_size
            return num_batches // self.num_replicas
        else:
            num_batches = math.ceil(n / self.batch_size)
            return math.ceil(num_batches / self.num_replicas)
    # pass
