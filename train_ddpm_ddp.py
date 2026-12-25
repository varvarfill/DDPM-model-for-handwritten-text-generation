import argparse
from dataclasses import asdict
import json
import hashlib
import random
import os
import importlib
from pathlib import Path
from time import perf_counter


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--images", type=Path, help="Defaults to DATA/images/images")
    p.add_argument("--output", type=Path, required=True, help="New run directory")
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--channels", type=int, choices=[1, 3], default=3)
    p.add_argument("--model-module", type=str, default=None, help=("Python-модуль с классом DiffusionModel, например core.augmentation.model_RGB_dinamic_gen"),)
    p.add_argument("--batch-per-gpu", type=int, default=1)
    p.add_argument("--workers", type=int, default=2, help="Workers per active loader per rank")
    p.add_argument("--epochs", type=int, default=1, help="Total including completed epochs")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pad-weight", type=float, default=1., help="1 = baseline, 0 = crop only")
    p.add_argument("--dynamic-width", action="store_true", help="Round local batch width up to 16")
    p.add_argument("--fp32", action="store_true", help="Disable default CUDA FP16 AMP")
    p.add_argument("--resume", action="store_true", help="Continue this module's last.pt")
    p.add_argument("--max-batches", type=int, help="Limit train AND val per rank for timing/smoke runs")
    p.add_argument("--max-steps", type=int, help="Total training steps across all epochs (not per GPU)")
    p.add_argument("--log-every", type=int, default=25, help="Progress refresh interval in batches")
    p.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch kernels")
    a = p.parse_args()
    if (min(a.batch_per_gpu, a.epochs) < 1 or a.workers < 0 or a.lr <= 0
            or not 0 <= a.pad_weight <= 1 or (a.max_batches is not None and a.max_batches < 1)
            or a.log_every < 1 or (a.max_steps is not None and a.max_steps < 1)):
        p.error("Invalid training arguments")
    return a


def run(a, torch, dist, rank, world, device):
    from tqdm import tqdm
    import numpy as np
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DistributedSampler
    from core.preprocess.preprocessing_data import DataSet, DataLoader, PreprocessConfig
    model_module_name = a.model_module or ( "core.augmentation.model_RGB" if a.channels == 3 else "core.augmentation.model_grey")
    model_module = importlib.import_module(model_module_name)
    DiffusionModel = getattr(model_module, "DiffusionModel",)
    # Refuse to mix runs. torchrun terminates all ranks if a rank fails.
    if rank == 0 and not a.resume:
        a.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    config = PreprocessConfig(height=a.height, max_width=a.width, channels=a.channels)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
                if k not in {"resume", "epochs", "output", "workers"}}
    settings.update(world_size=world, preprocessing=asdict(config))
    manifest = a.output / "settings.json"
    if a.resume:
        if settings != json.loads(manifest.read_text()):
            raise ValueError("Resume settings differ from saved settings")
    elif rank == 0:
        manifest.write_text(json.dumps(settings, indent=2))
    datasets = [DataSet(a.data, s, config, images_dir=a.images or a.data / "images/images")
                for s in ("train", "val")]
    if datasets[0].page_files & datasets[1].page_files:
        raise ValueError("Train/validation page overlap")
    sampler = DistributedSampler(datasets[0], world, rank, seed=a.seed, drop_last=True)
    if not len(sampler):
        raise ValueError("Training set smaller than world size")
    samplers = [sampler, range(rank, len(datasets[1]), world)]
    loaders = [DataLoader(ds, batch_size=a.batch_per_gpu, sampler=s, shuffle=False,
                          num_workers=a.workers, seed=a.seed + rank, pin_memory=True,
                          persistent_workers=False, pad_to_max_width=not a.dynamic_width,
                          multiprocessing_context="spawn" if a.workers else None)
               for ds, s in zip(datasets, samplers)]
    if rank == 0:
        dataset_audit = {
            ds.split: dict(lines=len(ds), records_sha256=hashlib.sha256(
                json.dumps([asdict(r) for r in ds.records], sort_keys=True,
                           ensure_ascii=False).encode()).hexdigest()) for ds in datasets}
        audit_path = a.output / "dataset_audit.json"
        if a.resume and json.loads(audit_path.read_text()) != dataset_audit:
            raise ValueError("Dataset records changed since the saved run")
        audit_path.write_text(json.dumps(dataset_audit, indent=2))
    torch.manual_seed(a.seed)
    diffusion = DiffusionModel(image_size=(a.height, a.width)).to(device)
    denoiser = DistributedDataParallel(diffusion.model, device_ids=[device.index],
                                      broadcast_buffers=False, gradient_as_bucket_view=True)
    if rank == 0 and not a.resume:
        h = hashlib.sha256()
        for name, value in diffusion.model.state_dict().items():
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        (a.output / "initial_weights.sha256").write_text(h.hexdigest())
    opt = torch.optim.Adam(denoiser.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=not a.fp32)
    start, best, global_step = 0, float("inf"), 0
    if a.resume:
        ck = diffusion.load_checkpoint(a.output / "last.pt", opt, scaler)
        start, best = ck["epoch"], ck["best"]
        global_step = ck.get("global_step", 0)
        del ck
    if rank == 0:
        print(f"Train/val lines: {len(datasets[0])}/{len(datasets[1])}; "
              f"global batch: {world * a.batch_per_gpu}; "
              f"steps per full epoch: {len(loaders[0])}", flush=True)

    def epoch_pass(training, epoch):
        nonlocal global_step
        diffusion.train(training)
        loader = loaders[0 if training else 1]
        gen = torch.Generator(device=device)
        gen.manual_seed((a.seed + epoch * world + rank) if training else (12345 + rank))
        totals = torch.zeros(8, device=device, dtype=torch.float64)
        dist.barrier()
        start_time = perf_counter()
        limit = len(loader)
        if a.max_batches:
            limit = min(limit, a.max_batches)
        if training and a.max_steps:
            limit = min(limit, a.max_steps - global_step)
        order_hash = hashlib.sha256()
        phase = "train" if training else "val"
        bar = tqdm(total=limit, desc=f"Epoch {epoch + 1}/{a.epochs} {phase}",
                   disable=rank != 0, mininterval=2., dynamic_ncols=True)
        from itertools import islice
        with torch.set_grad_enabled(training):
            for step, batch in enumerate(islice(loader, limit)):
                for meta in batch["metadata"]:
                    order_hash.update((str(meta["sample_id"]) + "\n").encode())
                images = batch["images"].to(device, non_blocking=True)
                valid = batch["image_mask"].to(device, non_blocking=True)
                features, text_mask = diffusion.encode_text(batch["texts"])
                size = images.size(0)
                t = torch.randint(diffusion.T, (size,), device=device, generator=gen)
                xt, noise = diffusion._forward(images, t, gen)
                if training:
                    opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=not a.fp32):
                    net = denoiser if training else diffusion.model
                    pred = net(xt, t, features, text_mask)
                if pred.shape != noise.shape:
                    raise ValueError(f"Prediction {pred.shape} differs from noise {noise.shape}")
                # Reduce channels first. Each line contributes equally across ranks.
                error = (pred.float() - noise).square().mean(dim=1, keepdim=True)
                inside = (error * valid).sum(dim=(1, 2, 3))
                outside = (error * ~valid).sum(dim=(1, 2, 3))
                n = valid.sum(dim=(1, 2, 3))
                m = valid[0].numel() - n
                per_line = (inside + a.pad_weight * outside) / (n + a.pad_weight * m)
                loss = per_line.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss on rank {rank}, batch {step}")
                skipped = 0
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.,
                                                   error_if_nonfinite=a.fp32)
                    old_scale = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    skipped = int(scaler.get_scale() < old_scale)
                    global_step += 1
                with torch.no_grad():
                    totals[:5] += torch.stack([per_line.sum(), inside.sum(), n.sum(),
                                               outside.sum(), m.sum()]).double()
                    totals[5] += size
                    totals[6] += skipped
                    totals[7] += 1
                if rank == 0:
                    bar.update(1)
                    if (step + 1) % a.log_every == 0 or step + 1 == limit:
                        bar.set_postfix(loss=f"{loss.item():.6f}", step=global_step,
                                        skipped=int(totals[6].item()))
        bar.close()
        torch.cuda.synchronize(device)
        order = [None] * world
        dist.all_gather_object(order, order_hash.hexdigest())
        if rank == 0:
            with (a.output / "order_audit.jsonl").open("a") as f:
                f.write(json.dumps(dict(epoch=epoch + 1, phase=phase,
                                        batches_per_rank=limit, rank_order_sha256=order)) + "\n")
        dist.all_reduce(totals)
        objective, raw, pixels, pad, padding, count, skips, batches = totals.tolist()
        return dict(loss=objective / count, crop_mse=raw / pixels,
                    pad_mse=pad / padding if padding else None,
                    full_mse=(raw + pad) / (pixels + padding),
                    padding_fraction=padding / (pixels + padding),
                    lines=int(count), lines_per_second=count / (perf_counter() - start_time),
                    skipped_rank_batches=int(skips), rank_batches=int(batches))

    for epoch in range(start, a.epochs):
        if a.max_steps and global_step >= a.max_steps:
            break
        sampler.set_epoch(epoch)
        train = epoch_pass(True, epoch)
        val = epoch_pass(False, epoch)
        if rank == 0:
            row = dict(epoch=epoch + 1, global_step=global_step, train_mse=train["full_mse"], val_mse=val["full_mse"],
                       train=train, val=val)
            diffusion.history.append(row)
            history_tmp = a.output / "history.json.tmp"
            history_tmp.write_text(json.dumps(diffusion.history, indent=2))
            history_tmp.replace(a.output / "history.json")
            improved = val["loss"] < best
            best = min(best, val["loss"])
            print(json.dumps(row), flush=True)
            # Save only the local denoiser, no cross-device RNG or encoder duplication.
            state = dict(model_module = model_module_name, model=diffusion.model.state_dict(), config=dict(
                T=diffusion.T, beta_0=diffusion.beta_0, beta_t=diffusion.beta_t,
                image_size=diffusion.image_size, text_model_name=diffusion.text_model_name),
                optimizer=opt.state_dict(), scaler=scaler.state_dict(), epoch=epoch + 1,
                history=diffusion.history, best=best, global_step=global_step)
            for name in (["best.pt", "last.pt"] if improved else ["last.pt"]):
                tmp = a.output / (name + ".tmp")
                torch.save(state, tmp)
                tmp.replace(a.output / name)


def main():
    a = arguments()
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torch.distributed as dist
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    try:
        run(a, torch, dist, dist.get_rank(), dist.get_world_size(), torch.device("cuda", local))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
