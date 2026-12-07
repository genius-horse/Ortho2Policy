import time
import os
import wandb
import numpy as np
import torch
import collections
import tqdm
from diffusion_policy_3d.env import MetaWorldEnv
from diffusion_policy_3d.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy_3d.gym_util.video_recording_wrapper import SimpleVideoRecordingWrapper

from diffusion_policy_3d.policy.base_policy import BasePolicy
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
import diffusion_policy_3d.common.logger_util as logger_util
from diffusion_policy_3d.common.paper_asset_capture import PaperAssetRolloutCapture
from termcolor import cprint

class MetaworldRunner(BaseRunner):
    def __init__(self,
                 output_dir,
                 eval_episodes=20,
                 max_steps=1000,
                 n_obs_steps=8,
                 n_action_steps=8,
                 fps=10,
                 crf=22,
                 render_size=84,
                 tqdm_interval_sec=5.0,
                 n_envs=None,
                 task_name=None,
                 n_train=None,
                 n_test=None,
                 device="cuda:0",
                 use_point_crop=True,
                 num_points=512
                 ):
        super().__init__(output_dir)
        self.task_name = task_name

        steps_per_render = max(10 // fps, 1)

        def env_fn(task_name):
            return MultiStepWrapper(
                SimpleVideoRecordingWrapper(
                    MetaWorldEnv(task_name=task_name,device=device, 
                                 use_point_crop=use_point_crop, num_points=num_points)),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
                reward_agg_method='sum',
            )
        self.eval_episodes = eval_episodes
        self.env = env_fn(self.task_name)

        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec

        self.logger_util_test = logger_util.LargestKRecorder(K=3)
        self.logger_util_test10 = logger_util.LargestKRecorder(K=5)

    def run(self, policy: BasePolicy, use_consistency_model=False):
        device = policy.device
        dtype = policy.dtype

        all_traj_rewards = []
        all_success_rates = []
        all_time = []
        all_action_ready_time = []
        measure_action_ready = getattr(policy, 'record_action_ready_latency', False)
        env = self.env
        paper_task = (
            self.task_name
            if str(self.task_name).startswith("metaworld_")
            else f"metaworld_{self.task_name}")
        paper_capture = PaperAssetRolloutCapture.from_environment(
            method=os.environ.get("RMD_PAPER_METHOD", "RMDAction"),
            task=paper_task, fps=self.fps)


        
        for episode_idx in tqdm.tqdm(range(self.eval_episodes), desc=f"Eval in Metaworld {self.task_name} Pointcloud Env", leave=False, mininterval=self.tqdm_interval_sec):
            
            # start rollout
            if paper_capture is not None:
                paper_capture.seed_episode(
                    env=env, policy=policy, episode_idx=episode_idx)
            obs = env.reset()
            if paper_capture is not None:
                obs = paper_capture.prepare_episode_after_reset(env=env, obs=obs)
            policy.reset()
            if paper_capture is not None:
                paper_capture.begin_episode(
                    env=env, obs=obs, policy=policy, episode_idx=episode_idx)

            done = False
            traj_reward = 0
            is_success = False
            actual_step_count = 0
            total_time = 0
            total_action_ready_time = 0
            while not done:
                if paper_capture is not None:
                    paper_capture.before_policy(
                        policy=policy, obs=obs, control_step=actual_step_count)
                # create obs dict
                np_obs_dict = dict(obs)
                # device transfer
                obs_dict = dict_apply(np_obs_dict,
                                      lambda x: torch.from_numpy(x).to(
                                          device=device))

                # run policy
                with torch.no_grad():
                    obs_dict_input = {}  # flush unused keys
                    obs_dict_input['point_cloud'] = obs_dict['point_cloud'].unsqueeze(0)
                    obs_dict_input['agent_pos'] = obs_dict['agent_pos'].unsqueeze(0)
                    if measure_action_ready:
                        if device.type == 'cuda':
                            torch.cuda.synchronize(device)
                        action_ready_start = time.perf_counter()
                    start_time = time.time()
                    action_dict = policy.predict_action(obs_dict_input, use_consistency_model=use_consistency_model)
                    end_time = time.time()
                    total_time += end_time - start_time

                # device_transfer
                np_action_dict = dict_apply(action_dict,
                                            lambda x: x.detach().to('cpu').numpy())
                if measure_action_ready:
                    total_action_ready_time += time.perf_counter() - action_ready_start

                action = np_action_dict['action'].squeeze(0)

                # step env
                obs, reward, done, info = env.step(action)

                if paper_capture is not None:
                    paper_capture.after_step(
                        policy=policy,
                        action=action,
                        reward=reward,
                        done=done,
                        info=info,
                        control_step=actual_step_count)


                traj_reward += reward
                done = np.all(done)
                is_success = is_success or max(info['success'])
                actual_step_count += 1

            if paper_capture is not None:
                paper_capture.end_episode(policy=policy)

            all_success_rates.append(is_success)
            all_traj_rewards.append(traj_reward)
            all_time.append(total_time / actual_step_count)
            if measure_action_ready:
                all_action_ready_time.append(total_action_ready_time / actual_step_count)
            

        # log
        max_rewards = collections.defaultdict(list)
        log_data = dict()

        log_data['mean_traj_rewards'] = np.mean(all_traj_rewards)
        log_data['mean_success_rates'] = np.mean(all_success_rates)
        log_data['mean_time'] = np.mean(all_time)
        if measure_action_ready:
            log_data['mean_action_ready_time'] = np.mean(all_action_ready_time)

        log_data['test_mean_score'] = np.mean(all_success_rates)
        
        cprint(f"test_mean_score: {np.mean(all_success_rates)}", 'green')

        self.logger_util_test.record(np.mean(all_success_rates))
        self.logger_util_test10.record(np.mean(all_success_rates))
        log_data['SR_test_L3'] = self.logger_util_test.average_of_largest_K()
        log_data['SR_test_L5'] = self.logger_util_test10.average_of_largest_K()
        

        videos = env.env.get_video()
        if len(videos.shape) == 5:
            videos = videos[:, 0]  # select first frame
        videos_wandb = wandb.Video(videos, fps=self.fps, format="mp4")
        log_data[f'sim_video_eval'] = videos_wandb

        # clear out video buffer
        _ = env.reset()
        # clear memory
        videos = None

        return log_data


# import time
# import numpy as np
# import torch
# import collections
# import tqdm
# from PIL import Image
# import os
# from datetime import datetime
# from diffusion_policy_3d.env import MetaWorldEnv
# from diffusion_policy_3d.gym_util.multistep_wrapper import MultiStepWrapper
# from diffusion_policy_3d.gym_util.video_recording_wrapper import SimpleVideoRecordingWrapper

# from diffusion_policy_3d.policy.base_policy import BasePolicy
# from diffusion_policy_3d.common.pytorch_util import dict_apply
# from diffusion_policy_3d.env_runner.base_runner import BaseRunner
# import diffusion_policy_3d.common.logger_util as logger_util
# from termcolor import cprint

# class MetaworldRunner(BaseRunner):
#     def __init__(self,
#                  output_dir,
#                  eval_episodes=20,
#                  max_steps=1000,
#                  n_obs_steps=8,
#                  n_action_steps=8,
#                  fps=10,
#                  crf=22,
#                  render_size=84,
#                  tqdm_interval_sec=5.0,
#                  n_envs=None,
#                  task_name=None,
#                  n_train=None,
#                  n_test=None,
#                  device="cuda:0",
#                  use_point_crop=True,
#                  num_points=512
#                  ):
#         super().__init__(output_dir)
#         self.task_name = task_name

#         steps_per_render = max(10 // fps, 1)

#         def env_fn(task_name):
#             return MultiStepWrapper(
#                 SimpleVideoRecordingWrapper(
#                     MetaWorldEnv(task_name=task_name, device=device,
#                                  use_point_crop=use_point_crop, num_points=num_points)),
#                 n_obs_steps=n_obs_steps,
#                 n_action_steps=n_action_steps,
#                 max_episode_steps=max_steps,
#                 reward_agg_method='sum',
#             )
#         self.eval_episodes = eval_episodes
#         self.env = env_fn(self.task_name)

#         self.fps = fps
#         self.crf = crf
#         self.n_obs_steps = n_obs_steps
#         self.n_action_steps = n_action_steps
#         self.max_steps = max_steps
#         self.tqdm_interval_sec = tqdm_interval_sec

#         self.logger_util_test = logger_util.LargestKRecorder(K=3)
#         self.logger_util_test10 = logger_util.LargestKRecorder(K=5)

#     def run(self, policy: BasePolicy, use_consistency_model=False):
#         device = policy.device
#         dtype = policy.dtype

#         all_traj_rewards = []
#         all_success_rates = []
#         all_time = []
#         env = self.env

#         for episode_idx in tqdm.tqdm(range(self.eval_episodes), desc=f"Eval in Metaworld {self.task_name} Pointcloud Env", leave=False, mininterval=self.tqdm_interval_sec):
            
#             # start rollout
#             obs = env.reset()
#             policy.reset()

#             done = False
#             traj_reward = 0
#             is_success = False
#             actual_step_count = 0
#             total_time = 0
#             while not done:
#                 # create obs dict
#                 np_obs_dict = dict(obs)
#                 # device transfer
#                 obs_dict = dict_apply(np_obs_dict,
#                                       lambda x: torch.from_numpy(x).to(
#                                           device=device))

#                 # run policy
#                 with torch.no_grad():
#                     obs_dict_input = {}  # flush unused keys
#                     obs_dict_input['point_cloud'] = obs_dict['point_cloud'].unsqueeze(0)
#                     obs_dict_input['agent_pos'] = obs_dict['agent_pos'].unsqueeze(0)
#                     start_time = time.time()
#                     action_dict = policy.predict_action(obs_dict_input, use_consistency_model=use_consistency_model)
#                     end_time = time.time()
#                     total_time += end_time - start_time

#                 # device_transfer
#                 np_action_dict = dict_apply(action_dict,
#                                             lambda x: x.detach().to('cpu').numpy())

#                 action = np_action_dict['action'].squeeze(0)

#                 # step env
#                 obs, reward, done, info = env.step(action)

#                 traj_reward += reward
#                 done = np.all(done)
#                 is_success = is_success or max(info['success'])
#                 actual_step_count += 1

#             all_success_rates.append(is_success)
#             all_traj_rewards.append(traj_reward)
#             all_time.append(total_time / actual_step_count)

#         # log
#         max_rewards = collections.defaultdict(list)
#         log_data = dict()

#         log_data['mean_traj_rewards'] = np.mean(all_traj_rewards)
#         log_data['mean_success_rates'] = np.mean(all_success_rates)
#         log_data['mean_time'] = np.mean(all_time)
#         log_data['test_mean_score'] = np.mean(all_success_rates)
        
#         cprint(f"test_mean_score: {np.mean(all_success_rates)}", 'green')

#         self.logger_util_test.record(np.mean(all_success_rates))
#         self.logger_util_test10.record(np.mean(all_success_rates))
#         log_data['SR_test_L3'] = self.logger_util_test.average_of_largest_K()
#         log_data['SR_test_L5'] = self.logger_util_test10.average_of_largest_K()
        
#         videos = env.env.get_video()
#         if len(videos.shape) == 5:
#             videos = videos[:, 0]  

#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         save_dir = os.path.join("output_frames", timestamp)
#         os.makedirs(save_dir, exist_ok=True)

#         for i, frame in enumerate(videos):
#             img = Image.fromarray(frame)
#             img.save(os.path.join(save_dir, f"frame_{i}.png"))

#         # 清空视频缓存
#         _ = env.reset()
#         videos = None

#         return log_data
