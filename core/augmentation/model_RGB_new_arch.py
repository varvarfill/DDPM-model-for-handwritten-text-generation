import torch
import torch.nn as nn
import torchvision 
from tqdm import tqdm
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import math

class DiffusionModel(nn.Module):

    def __init__(self, T=1000, beta_0=1e-4, beta_t=0.02,
                 image_size=(64, 1024), save=True, *, tokenizer=None,
                 text_encoder=None, text_model_name="google/canine-c", denoiser=None):
        super().__init__()

        if not isinstance(T, int) or T < 2:
            raise ValueError("T must be an integer >= 2")
        if not 0 < beta_0 <= beta_t < 1:
            raise ValueError("Expected 0 < beta_0 <= beta_t < 1")
        if len(image_size) != 2 or any(int(v) != v or v <= 0 or v % 16 for v in image_size):
            raise ValueError("H and W must be positive multiples of 16")
        
        self.T = self.T_beta = T
        self.beta_0, self.beta_t = float(beta_0), float(beta_t)
        self.image_size = tuple(map(int, image_size))
        self.save = save
        self.text_model_name = text_model_name
        betas = torch.linspace(beta_0, beta_t, T, dtype=torch.float32)
        alphas = 1.0 - betas
        bars = torch.cumprod(alphas, dim=0)
        previous = torch.cat([torch.ones(1), bars[:-1]])
        self.register_buffer("beta_arr", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", bars)
        self.register_buffer("posterior_variance", betas * (1 - previous) / (1 - bars))
        self.register_buffer("posterior_coef_x0", betas * previous.sqrt() / (1 - bars))
        self.register_buffer("posterior_coef_xt", (1 - previous) * alphas.sqrt() / (1 - bars))
        self.model = UNetModel() if denoiser is None else denoiser
        if tokenizer is None or text_encoder is None:
            from transformers import AutoTokenizer, AutoModel
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(text_model_name)
            if text_encoder is None:
                text_encoder = AutoModel.from_pretrained(text_model_name)
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder

        self.text_encoder.requires_grad_(False)
        self.text_encoder.eval()
        self.history = []

    @property
    def device(self):
        return self.alpha_bar.device

    def train(self, mode=True):
        super().train(mode)
        self.text_encoder.eval()
        return self

    def forward(self, x_t, t, text_features, text_mask):
        return self.model(x_t, t, text_features, text_mask)

    def _forward(self, x_0, t, generator=None):
        if x_0.ndim != 4 or t.shape != (x_0.shape[0],) or t.dtype != torch.long:
            raise ValueError("Expected x_0 [B,C,H,W] and long t [B]")
        noise = torch.randn(x_0.shape, device=x_0.device, dtype=x_0.dtype, generator=generator)
        bar = self.alpha_bar[t].view(-1, 1, 1, 1)
        return bar.sqrt() * x_0 + (1 - bar).sqrt() * noise, noise

    @torch.no_grad()
    def encode_text(self, texts, tokens=None):
        rate = int(
            getattr(self.text_encoder.config, "downsampling_rate", 4)
        )

        if tokens is None:
            tokens = self.tokenizer(
                list(texts),
                padding=True,
                pad_to_multiple_of=rate,
                truncation=False,
                return_tensors="pt",
            )
        else:
            # Обрабатываем также tokens, уже полученные от collator.
            tokens = dict(tokens)

        length = tokens["input_ids"].shape[1]

        # Минимум одно окно pooling и длина, кратная rate.
        target_length = max(
            rate,
            ((length + rate - 1) // rate) * rate,
        )
        padding = target_length - length

        if padding:
            for key in ("input_ids", "attention_mask", "token_type_ids"):
                if key not in tokens:
                    continue

                fill_value = (
                    self.tokenizer.pad_token_id
                    if key == "input_ids"
                    else 0
                )

                tokens[key] = nn.functional.pad(
                    tokens[key],
                    (0, padding),
                    value=fill_value,
                )

        limit = getattr(
            self.text_encoder.config,
            "max_position_embeddings",
            16384,
        )
        if target_length > limit:
            raise ValueError(
                "Текст превышает контекст CANINE; "
                "нельзя обрезать транскрипцию отдельно от изображения"
            )

        tokens = {
            key: value.to(self.device)
            for key, value in tokens.items()
        }

        features = self.text_encoder(
            **tokens
        ).last_hidden_state

        return features, tokens["attention_mask"].bool()

    def _loader(self, data, batch_size, shuffle, seed, num_workers):
        from torch.utils.data import DataLoader as TorchLoader
        if isinstance(data, TorchLoader):
            return data
        # Native loader handles variable crop widths and metadata/None values.
        from core.preprocess.preprocessing_data import DataLoader
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle, seed=seed,
                          num_workers=num_workers, pad_to_max_width=True)

    def _epoch(self, loader, optimizer=None, scaler=None, amp=False, validation_seed=12345):
        training = optimizer is not None
        self.train(training)
        generator = None if training else torch.Generator(device=self.device).manual_seed(validation_seed)
        loss_sum, count = 0.0, 0
        progress = tqdm(loader, desc="train" if training else "val", leave=False)
        with torch.set_grad_enabled(training):
            for batch in progress:
                images = batch["images"].to(self.device, dtype=torch.float32, non_blocking=True)
                if images.ndim != 4 or images.shape[1] != 3 or tuple(images.shape[-2:]) != self.image_size:
                    raise ValueError("Expected RGB [B,3,H,W] matching image_size; set channels=3 in preprocessing")
                if not torch.isfinite(images).all() or images.min() < -1.001 or images.max() > 1.001:
                    raise ValueError("Images must be finite and normalized to [-1,1]")
                features, mask = self.encode_text(batch["texts"], batch.get("tokens"))
                B = images.shape[0]
                t = torch.randint(self.T, (B,), device=self.device, generator=generator)
                x_t, noise = self._forward(images, t, generator)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, enabled=amp):
                    predicted = self(x_t, t, features, mask)
                    # Learn the padded white canvas too: it is part of the output image.
                    loss = nn.functional.mse_loss(predicted.float(), noise.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite diffusion loss")
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                loss_sum += float(loss.detach()) * B
                count += B
                progress.set_postfix(mse=f"{loss_sum / count:.5f}")
        if count == 0:
            raise ValueError("Empty data loader")
        return loss_sum / count

    def save_checkpoint(self, path, optimizer=None, scaler=None, epoch=0, best=float("inf"), train_loader=None):
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        loader_generator = getattr(train_loader, "generator", None)
        checkpoint = {
            "model": self.model.state_dict(),
            "config": {"T": self.T, "beta_0": self.beta_0, "beta_t": self.beta_t,
                       "image_size": self.image_size, "text_model_name": self.text_model_name},
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "epoch": epoch, "best": best, "history": self.history,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            "loader_rng": None if loader_generator is None else loader_generator.get_state(),
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def load_checkpoint(self, path, optimizer=None, scaler=None, restore_rng=False, train_loader=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"T": self.T, "beta_0": self.beta_0, "beta_t": self.beta_t,
                    "image_size": self.image_size, "text_model_name": self.text_model_name}
        if checkpoint["config"] != expected:
            raise ValueError("Checkpoint config differs; construct DiffusionModel with checkpoint['config']")
        self.model.load_state_dict(checkpoint["model"])
        if optimizer is not None and checkpoint["optimizer"] is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and checkpoint["scaler"] is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        self.history = list(checkpoint["history"])
        if restore_rng:
            torch.set_rng_state(checkpoint["torch_rng"])
            if self.device.type == "cuda" and checkpoint["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            g = getattr(train_loader, "generator", None)
            if g is not None and checkpoint["loader_rng"] is not None:
                g.set_state(checkpoint["loader_rng"])
        return checkpoint

    def fit(self, train_data, batch_size=2, epochs=30, seed=42, *, val_data=None,
            lr=1e-4, num_workers=0, output_dir="runs/ddpm", amp=False,
            resume_from=None, validation_seed=12345):
        from pathlib import Path
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if amp and self.device.type != "cuda":
            raise ValueError("This training implementation enables AMP only on CUDA")
        torch.manual_seed(seed)
        train_loader = self._loader(train_data, batch_size, True, seed, num_workers)
        val_loader = None if val_data is None else self._loader(val_data, batch_size, False, seed, num_workers)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        start, best = 0, float("inf")
        if resume_from is not None:
            ckpt = self.load_checkpoint(resume_from, optimizer, scaler, True, train_loader)
            start, best = ckpt["epoch"], ckpt["best"]
        else:
            self.history = []
        output = Path(output_dir)
        if self.save:
            output.mkdir(parents=True, exist_ok=True)
            self.tokenizer.save_pretrained(output / "text_encoder")
            self.text_encoder.save_pretrained(output / "text_encoder")
        for epoch in range(start, epochs):
            train_loss = self._epoch(train_loader, optimizer, scaler, amp)
            val_loss = None if val_loader is None else self._epoch(val_loader, amp=amp, validation_seed=validation_seed)
            row = {"epoch": epoch + 1, "train_mse": train_loss, "val_mse": val_loss}
            self.history.append(row)
            score = train_loss if val_loss is None else val_loss
            improved = score < best
            best = min(best, score)
            print(row, flush=True)
            if self.save:
                self.save_checkpoint(output / "last.pt", optimizer, scaler, epoch + 1, best, train_loader)
                if improved:
                    self.save_checkpoint(output / "best.pt", optimizer, scaler, epoch + 1, best, train_loader)
                import json
                (output / "history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return self.history

    @torch.no_grad()
    def generate(
        self,
        text,
        num_images=1,
        seed=42,
        output_type="tensor",
        clip_denoised=True,
        *,
        generation_mode="fixed",
        width=None,
    ):

        if generation_mode not in {"fixed", "dynamic"}:
            raise ValueError(
                "generation_mode должен быть 'fixed' или 'dynamic'"
            )

        if output_type not in {"tensor", "pil"}:
            raise ValueError(
                "output_type должен быть 'tensor' или 'pil'"
            )

        height, fixed_width = self.image_size

        if generation_mode == "fixed":
            if width is not None:
                raise ValueError(
                    "В режиме fixed не передавайте width. "
                    "Для пользовательской ширины выберите dynamic."
                )
            sample_width = fixed_width

        else:
            if (
                isinstance(width, bool)
                or not isinstance(width, int)
                or width <= 0
            ):
                raise ValueError(
                    "В режиме dynamic нужен положительный целый width"
                )

            if width % 16 != 0:
                raise ValueError(
                    "Ширина должна быть кратна 16: "
                    "например, 256, 384, 512"
                )

            sample_width = width

        if isinstance(text, str):
            if (
                isinstance(num_images, bool)
                or not isinstance(num_images, int)
                or num_images < 1
            ):
                raise ValueError(
                    "num_images должен быть положительным целым"
                )

            texts = [text] * num_images

        else:
            if num_images != 1:
                raise ValueError(
                    "Для списка текстов оставьте num_images=1"
                )
            texts = list(text)

        if not texts or any(
            not isinstance(s, str) or not s.strip()
            for s in texts
        ):
            raise ValueError("Нужны непустые текстовые строки")

        was_training = self.training
        self.eval()

        try:
            features, mask = self.encode_text(texts)

            generator = torch.Generator(device=self.device)

            if seed is None:
                generator.seed()
            else:
                generator.manual_seed(seed)

            x = torch.randn(
                (len(texts), 3, height, sample_width),
                device=self.device,
                generator=generator,
            )

            for index in tqdm(
                range(self.T - 1, -1, -1),
                desc=f"DDPM sampling {height}x{sample_width}",
            ):
                t = torch.full(
                    (len(texts),),
                    index,
                    device=self.device,
                    dtype=torch.long,
                )

                predicted_noise = self(
                    x, t, features, mask
                )

                if predicted_noise.shape != x.shape:
                    raise ValueError(
                        f"Предсказание {predicted_noise.shape} "
                        f"не совпадает с изображением {x.shape}"
                    )

                x0 = (
                    x
                    - (1 - self.alpha_bar[index]).sqrt()
                    * predicted_noise
                ) / self.alpha_bar[index].sqrt()

                if clip_denoised:
                    x0 = x0.clamp(-1, 1)

                mean = (
                    self.posterior_coef_x0[index] * x0
                    + self.posterior_coef_xt[index] * x
                )

                if index > 0:
                    noise = torch.randn(
                        x.shape,
                        device=x.device,
                        dtype=x.dtype,
                        generator=generator,
                    )

                    x = (
                        mean
                        + self.posterior_variance[index].sqrt()
                        * noise
                    )
                else:
                    x = mean

            result = (
                (x.clamp(-1, 1) + 1) / 2
            ).cpu()

            if output_type == "tensor":
                return result

            return [
                Image.fromarray(
                    (
                        item.permute(1, 2, 0).numpy() * 255
                    ).round().astype(np.uint8)
                )
                for item in result
            ]

        finally:
            self.train(was_training)


class TimeEmbegging(nn.Module):
        def __init__(self, dim):
            super().__init__()
            if dim <= 0 or dim % 2 != 0:
                raise ValueError("dim должен быть положительным и чётным")

            self.dim = dim

        def forward(self, t):
            t = t.float()

            coordinates = []

            for pair_index in range(self.dim // 2):
                denominator = 10000.0 ** (
                    2 * pair_index / self.dim
                )

                angles = t / denominator

                coordinates.append(torch.sin(angles))
                coordinates.append(torch.cos(angles))

            return torch.stack(coordinates, dim=-1)


# добавить t, добавить cross-attention
class UNetModel(nn.Module):
    class _TwoConvLayers(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()

            # gcd нужен, чтобы число групп делило число каналов.
            # Например: для RGB-входа из 3 каналов получим 1 группу.
            input_groups = math.gcd(8, in_channels)
            output_groups = math.gcd(8, out_channels)

            self.model1 = nn.Sequential(
                nn.GroupNorm(
                    num_groups=input_groups,
                    num_channels=in_channels,
                ),
                nn.SiLU(),
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                ),
            )

            self.timestep = nn.Sequential(
                TimeEmbegging(dim=64),
                nn.Linear(64, out_channels),
                nn.SiLU(),
                nn.Linear(out_channels, out_channels),
            )

            self.model2 = nn.Sequential(
                nn.GroupNorm(
                    num_groups=output_groups,
                    num_channels=out_channels,
                ),
                nn.SiLU(),
                nn.Conv2d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    padding=1,
                ),
            )

            # Короткий обходной путь.
            if in_channels == out_channels:
                self.skip = nn.Identity()
            else:
                self.skip = nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                )

            # В начале residual-ветвь даёт нулевую поправку.
            nn.init.zeros_(self.model2[-1].weight)
            nn.init.zeros_(self.model2[-1].bias)

        def forward(self, x, t):
            residual = self.skip(x)

            h = self.model1(x)

            time_bias = self.timestep(t)
            h = h + time_bias[:, :, None, None]

            h = self.model2(h)

            return residual + h

    class _EncoderBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.block = UNetModel._TwoConvLayers(in_channels, out_channels)
            self.max_pool = nn.MaxPool2d(2)

        def forward(self, x, t):
            skip = self.block(x, t)
            pool = self.max_pool(skip)
            return skip, pool

    class _DecoderBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.transpose = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2, padding=0, bias=False)
            self.block = UNetModel._TwoConvLayers(in_channels, out_channels)

        def forward(self, skip, x, t):
            x = self.transpose(x)
            u = torch.cat([x, skip], dim=1)
            u = self.block(u, t)
            return u


    class _CrossAttention(nn.Module):
        def __init__(self, image_channels, text_channels, attention_dim, n_heads):
            super().__init__()
            if attention_dim % n_heads != 0:
                raise ValueError(
                    "attention_dim должен делиться на num_heads"
                )
            self.head_dim = attention_dim//n_heads
            self.image_norm = nn.LayerNorm(image_channels)
            self.text_norm = nn.LayerNorm(text_channels)
            self.to_Q = nn.Linear(image_channels, attention_dim)
            self.to_K = nn.Linear(text_channels, attention_dim)
            self.to_V = nn.Linear(text_channels, attention_dim)
            self.to_out = nn.Linear(attention_dim, image_channels)
            self.num_heads = n_heads


        def _split_heads(self, tensor, B):
            # [B, length, attention_dim]
            # -> [B, heads, length, head_dim]
            return tensor.reshape(
                B, -1, self.num_heads, self.head_dim
            ).transpose(1, 2)
        
        def forward(self, x, text_features, text_mask):
            B, C, H, W = x.shape
            N = H * W

            valid_mask = text_mask.bool()

            if not valid_mask.any(dim=-1).all():
                raise ValueError(
                    "В каждом тексте нужен хотя бы один доступный токен"
                )
            image_tokens = x.flatten(2).transpose(1, 2)
            # нормировка
            image_input = self.image_norm(image_tokens)
            text_input = self.text_norm(text_features)
            # вычисление Q, K, V
            Q = self.to_Q(image_input)
            K = self.to_K(text_input)
            V = self.to_V(text_input)
            # разделение на несколько голов
            Q = self._split_heads(Q, B)
            K = self._split_heads(K, B)
            V = self._split_heads(V, B)

            scores = (Q@K.transpose(-2, -1))/math.sqrt(self.head_dim)
            scores = scores.masked_fill(~valid_mask[:, None, None, :], float("-inf"),)
            weights = scores.softmax(dim=-1)
            attended = weights @ V
            # объединение голов 
            attended = attended.transpose(1, 2).reshape(B, N, -1)
            # последний линейный слой 
            update = self.to_out(attended)
            out = image_tokens + update
            return out.transpose(-2, -1).reshape(B, C, H, W)




    def __init__(self, in_channels=3):
        super().__init__()
        self.enc_block0 = self._EncoderBlock(in_channels, 64)
        self.enc_block1 = self._EncoderBlock(64, 128)
        self.enc_block2 = self._EncoderBlock(128, 256)
        self.enc_block3 = self._EncoderBlock(256, 512)

        self.bottleneck = self._TwoConvLayers(512, 1024)
        self.cross_attention = self._CrossAttention(image_channels=1024, 
                                                    text_channels=768,
                                                    attention_dim=256, 
                                                    n_heads=4)

        self.dec_block0 = self._DecoderBlock(1024, 512)
        self.dec_block1 = self._DecoderBlock(512, 256)
        self.dec_block2 = self._DecoderBlock(256, 128)
        self.dec_block3 = self._DecoderBlock(128, 64)

        self.out = nn.Conv2d(64, 3, 1)
        self.decoder_attention0 = self._CrossAttention(image_channels=512,
                                                    text_channels=768,
                                                    attention_dim=256,
                                                    n_heads=4)
        self.decoder_attention1 = self._CrossAttention(image_channels=256,
                                                    text_channels=768,
                                                    attention_dim=256,
                                                    n_heads=4)

    def forward(self, x, t, text_features, text_mask):
        x0, y = self.enc_block0(x, t)
        x1, y = self.enc_block1(y, t)
        x2, y = self.enc_block2(y, t)
        x3, y = self.enc_block3(y, t)

        y = self.bottleneck(y, t)
        y = self.cross_attention(
            y,
            text_features,
            text_mask,
        )
        y = self.dec_block0(x3, y, t)
        y = self.decoder_attention0(
                    y,
                    text_features,
                    text_mask,
                )
        y = self.dec_block1(x2, y, t)
        y = self.decoder_attention1(
                    y,
                    text_features,
                    text_mask,
                )
        y = self.dec_block2(x1, y, t)
        y = self.dec_block3(x0, y, t)

        return self.out(y)
