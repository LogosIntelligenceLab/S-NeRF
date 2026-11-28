import os
import argparse
import threading
import torch

CHANNEL_LIST = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']


def resolve_gpu_list(gpus_arg, available_gpus=None):
    """Resolve CLI ``--gpus`` tokens against available CUDA devices."""
    if available_gpus is None:
        available_gpus = torch.cuda.device_count()
    if gpus_arg is None:
        if available_gpus > 0:
            return [str(i) for i in range(min(available_gpus, len(CHANNEL_LIST)))]
        return []
    if isinstance(gpus_arg, str):
        raw_tokens = gpus_arg.replace(',', ' ').split()
    else:
        raw_tokens = []
        for item in gpus_arg:
            raw_tokens.extend(str(item).replace(',', ' ').split())
    tokens = [tok for tok in raw_tokens if tok != '']
    if not tokens and available_gpus > 0:
        return [str(i) for i in range(min(available_gpus, len(CHANNEL_LIST)))]
    return tokens


def build_channel_batches(channels, gpu_list, gpu_num_per_channel=1):
    """Pair camera channels with valid GPU groups in sequential waves."""
    if not gpu_list:
        return [[(ch, '')] for ch in channels]
    slots = max(len(gpu_list) // gpu_num_per_channel, 1)
    gpu_groups = [
        ','.join(gpu_list[i * gpu_num_per_channel : (i + 1) * gpu_num_per_channel])
        for i in range(slots)
    ]
    batches = []
    for start in range(0, len(channels), len(gpu_groups)):
        chunk = channels[start : start + len(gpu_groups)]
        batches.append(list(zip(chunk, gpu_groups[: len(chunk)])))
    return batches


def prep_depth():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--scene_name", type=str)
    arg_parser.add_argument("--gpus", nargs="*", default=None)
    arg_parser.add_argument("--model", type=str, default="SDC") # "NLSPN" or "FDCC" or "SDC"
    args = arg_parser.parse_args()

    GPU_LIST = resolve_gpu_list(args.gpus)[:len(CHANNEL_LIST)]
    GPU_num_per_channel = 1
    depth_completion_mode = args.model

    for batch in build_channel_batches(CHANNEL_LIST, GPU_LIST, GPU_num_per_channel):
        th_list = []
        for channel, gpu_used in batch:
            gpu_for_NLSPN = gpu_used.split(',')[-1] if gpu_used else '0'
            env_prefix = f"CUDA_VISIBLE_DEVICES={gpu_used} " if gpu_used else ""
            cmd = (
                f"{env_prefix}python -u scripts/YORO_1CAM_PIPELINE_REFINE.py "
                f"--channel {channel} "
                f"--scene_name {args.scene_name} "
                f"--gpu_for_NLSPN {gpu_for_NLSPN} "
                f"--depth_completion_mode {depth_completion_mode}"
            )

            th = threading.Thread(target=os.system, args=(cmd, ))
            th.start()
            th_list.append(th)

        for th in th_list:
            th.join()


if __name__ == "__main__":
    prep_depth()
