"""'
Refer to:   lerobot/lerobot/scripts/eval.py
            lerobot/lerobot/scripts/econtrol_robot.py
            lerobot/robot_devices/control_utils.py
"""

import time
import torch
import logging
import sys
import select
from collections import deque

import numpy as np
from pprint import pformat
from dataclasses import asdict
from torch import nn
from contextlib import nullcontext

from lerobot.policies.factory import make_policy
from lerobot.utils.utils import (
    get_safe_torch_device,
    init_logging,
)
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from multiprocessing.sharedctypes import SynchronizedArray

from unitree_lerobot.eval_robot.make_robot import (
    setup_image_client,
    setup_robot_interface,
    process_images_and_observations_gr00t,
)
from unitree_lerobot.eval_robot.utils.utils import (
    cleanup_resources,
    predict_action,
    to_list,
    to_scalar,
    EvalRealConfig

)
from unitree_lerobot.eval_robot.utils.rerun_visualizer import RerunLogger, visualization_data
from gr00t.model.policy import BasePolicy, Gr00tPolicy
from gr00t.experiment.data_config import UnitreeG1DataConfig_v4

import logging_mp

logging_mp.basic_config(level=logging_mp.INFO)
logger_mp = logging_mp.get_logger(__name__)


def eval_policy(
    policy,
    cfg: EvalRealConfig,
    dataset: LeRobotDataset,
):

    logger_mp.info(f"Arguments: {cfg}")

    if cfg.visualization:
        rerun_logger = RerunLogger()
    image_info = None
    try:
        # --- Setup Phase ---
        image_info = setup_image_client(cfg)
        robot_interface = setup_robot_interface(cfg)

        # Unpack interfaces for convenience
        arm_ctrl, arm_ik, ee_shared_mem, arm_dof, ee_dof, sim_state_subscriber = (
            robot_interface[key] for key in ["arm_ctrl", "arm_ik", "ee_shared_mem", "arm_dof", "ee_dof", "sim_state_subscriber"]
        )
        tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam = (
            image_info[key]
            for key in [
                "tv_img_array",
                "wrist_img_array",
                "tv_img_shape",
                "wrist_img_shape",
                "is_binocular",
                "has_wrist_cam",
            ]
        )
        

        # Get initial pose from the first step of the dataset
        from_idx = dataset.episode_data_index["from"][0].item()
        step = dataset[from_idx]
        init_arm_pose = step["observation.state"][:arm_dof].cpu().numpy()
        logger_mp.info("Initializing robot to starting pose...")
        tau = robot_interface["arm_ik"].solve_tau(init_arm_pose)
        robot_interface["arm_ctrl"].ctrl_dual_arm(init_arm_pose, tau)
        time.sleep(1.0)  # Give time for the robot to move

        # --- RTC state (latency-aware overlap execution) ---
        control_freq = cfg.frequency
        latency_queue = deque(maxlen=10)
        latency_queue.append(0.0)
        last_inference_completion_time = time.monotonic()
        action_horizon = None
        max_rtc_overlap_factor = 0.75

        quit_program = False
        while not quit_program:
            user_input = input("Press 's' to start evaluation, 'r' to reset to initial pose, or 'q' to quit: ")
            user_input = user_input.strip().lower()
            print(f"user_input: {user_input}")

            if user_input == "q":
                logger_mp.info("Quit requested. Exiting.")
                break

            if user_input == "r":
                logger_mp.info("Resetting to initial pose...")
                tau = arm_ik.solve_tau(init_arm_pose)
                arm_ctrl.ctrl_dual_arm(init_arm_pose, tau)
                time.sleep(1.0)
                continue

            if user_input != "s":
                logger_mp.info("Unrecognized input. Use 's' to start, 'r' to reset, 'q' to quit.")
                continue

            # "The initial positions of the robot's arm and fingers take the initial positions during data recording."

            # --- Run Main Loop ---
            logger_mp.info(f"Starting evaluation loop at {cfg.frequency} Hz. Press 'r'+Enter to stop & reset; 'q'+Enter to quit.")
            idx = 0
            while True:
                # Non-blocking command check (press key then Enter)
                try:
                    if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                        cmd = sys.stdin.readline().strip().lower()
                        if cmd == "r":
                            logger_mp.info("Stop & reset requested.")
                            break
                        if cmd == "q":
                            logger_mp.info("Quit requested during evaluation loop.")
                            quit_program = True
                            break
                except Exception:
                    pass

                loop_start_time = time.perf_counter()

                # 1. Get Observations
                observation, current_arm_q = process_images_and_observations_gr00t(
                    tv_img_array, wrist_img_array, arm_ctrl
                )
                left_ee_state = right_ee_state = np.array([])
                if cfg.ee:
                    with ee_shared_mem["lock"]:
                        full_state = np.array(ee_shared_mem["state"][:])
                        left_ee_state = full_state[:ee_dof]
                        right_ee_state = full_state[ee_dof:]
                state_tensor = torch.from_numpy(np.concatenate((current_arm_q, left_ee_state, right_ee_state), axis=0)).float()
                observation["observation.state"] = state_tensor
                # 2. Get Action from Policy (measure latency)
                inference_start_time = time.monotonic()
                actions = predict_action(
                    observation,
                    policy,
                    step["task"],
                    use_dataset=False,
                    use_gr00t=True,
                )
                # Ensure indexable sequence
                actions = list(actions)

                # Set action horizon once
                if action_horizon is None:
                    action_horizon = len(actions)
                    logger_mp.info(f"action_horizon: {action_horizon}")

                # Update latency stats
                latency = time.monotonic() - inference_start_time
                if latency <= (1.0 / control_freq) * action_horizon:
                    latency_queue.append(latency)
                else:
                    logger_mp.info(f"Inference latency too high: {latency:.4f}s, horizon={action_horizon}")

                # Compute RTC overlap / frozen steps
                avg_latency = sum(latency_queue) / len(latency_queue)
                frozen_steps = int(max(min(avg_latency * control_freq, action_horizon * max_rtc_overlap_factor), 0))

                between_inference_time = time.monotonic() - last_inference_completion_time
                executed_steps = int(max(control_freq * between_inference_time, 0))
                max_rtc_steps = int(action_horizon * max_rtc_overlap_factor)

                overlap_steps = int(max(min(action_horizon - executed_steps + frozen_steps, max_rtc_steps), frozen_steps))

                # Decide which slice to execute this cycle: [start_idx, end_idx)
                start_idx = min(frozen_steps, action_horizon)
                end_idx = max(start_idx, action_horizon - overlap_steps)

                # Mark inference completion for next cycle's executed_steps estimation
                last_inference_completion_time = time.monotonic()

                # 3. Execute Action (only non-overlapping suffix)
                steps_executed = 0
                for i in range(start_idx, end_idx):
                    step_start_time = time.perf_counter()
                    action_np = actions[i]
                    arm_action = action_np[:arm_dof]
                    tau = arm_ik.solve_tau(arm_action)
                    arm_ctrl.ctrl_dual_arm(arm_action, tau)

                    if cfg.ee:
                        ee_action_start_idx = arm_dof
                        left_ee_action = action_np[ee_action_start_idx : ee_action_start_idx + ee_dof]
                        right_ee_action = action_np[ee_action_start_idx + ee_dof : ee_action_start_idx + 2 * ee_dof]

                        if isinstance(ee_shared_mem["left"], SynchronizedArray):
                            ee_shared_mem["left"][:] = to_list(left_ee_action)
                            ee_shared_mem["right"][:] = to_list(right_ee_action)
                        elif hasattr(ee_shared_mem["left"], "value") and hasattr(ee_shared_mem["right"], "value"):
                            ee_shared_mem["left"].value = to_scalar(left_ee_action)
                            ee_shared_mem["right"].value = to_scalar(right_ee_action)

                    if cfg.visualization:
                        visualization_data(idx, observation, state_tensor.numpy(), action_np, rerun_logger)

                    # per-step frequency control
                    time.sleep(max(0, (1.0 / cfg.frequency) - (time.perf_counter() - step_start_time)))
                    steps_executed += 1

                idx += 1
                # if no step executed (e.g., due to high latency), keep outer-loop frequency
                if steps_executed == 0:
                    time.sleep(max(0, (1.0 / cfg.frequency) - (time.perf_counter() - loop_start_time)))

            if quit_program:
                break

            # After a session ends with 'r', return to initial pose automatically
            logger_mp.info("Returning to initial pose...")
            tau = arm_ik.solve_tau(init_arm_pose)
            arm_ctrl.ctrl_dual_arm(init_arm_pose, tau)
            time.sleep(1.0)

    except Exception as e:
        logger_mp.info(f"An error occurred: {e}")
    finally:
        if image_info:
            cleanup_resources(image_info)
        # Clean up sim state subscriber if it exists
        if 'sim_state_subscriber' in locals() and sim_state_subscriber:
            sim_state_subscriber.stop_subscribe()
            logger_mp.info("SimStateSubscriber cleaned up")


@parser.wrap()
def eval_main(cfg: EvalRealConfig):
    logging.info(pformat(asdict(cfg)))

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("Making policy.")

    dataset = LeRobotDataset(repo_id=cfg.repo_id)

    data_config = UnitreeG1DataConfig_v4()
    modality_config = data_config.modality_config()
    modality_transform = data_config.transform()

    policy = Gr00tPolicy(
        model_path=cfg.model_path,
        modality_config=modality_config,
        modality_transform=modality_transform,
        embodiment_tag="new_embodiment",
        device="cuda",
    )


    with torch.no_grad():
        eval_policy(policy, cfg=cfg, dataset=dataset)

    logging.info("End of eval")


if __name__ == "__main__":
    init_logging()
    eval_main()
