# TODO as of 2024-08-08 15:27:56 IST

video_pose_dataset/utils/pyslam/feature_manager.py:874:                # TODO: adapt BEBLID scale factor to actual used detector
video_pose_dataset/utils/pyslam/feature_manager_adaptors.py:157:# TODO: check if a point on one level 'overlaps' with a point on other levels or add such option (DONE by FeatureManager.kdt_nms() )
video_pose_dataset/utils/pyslam/feature_manager_adaptors.py:246:            # TODO: manage mask
video_pose_dataset/utils/pyslam/feature_r2d2.py:186:# TODO: fix the octave field of the output keypoints
video_pose_dataset/utils/pyslam/slam.py:855:        # TODO: add relocalization
video_pose_dataset/utils/pyslam/feature_d2net.py:124:            # TODO: switch to PIL.Image due to deprecation of scipy.misc.imresize.
video_pose_dataset/utils/pyslam/calibration/calibrate.py:63:    ]  # TODO: use imquery call to retrieve results
video_pose_dataset/utils/train_helpers.py:20:    # TODO: move to eval.py
video_pose_dataset/utils/train_helpers.py:21:    # TODO: add L1, L2 and other metrics seen in VAD
video_pose_dataset/utils/train_helpers.py:32:        traj_gt = traj_gt[:, 0, :, :]  # TODO: vaidate
video_pose_dataset/utils/train_helpers.py:92:    # TODO: acceleration filter
video_pose_dataset/utils/train_helpers.py:93:    # TODO: class balancing
video_pose_dataset/utils/train_helpers.py:94:    # TODO: run this as a pre-processing step and cache the output
video_pose_dataset/utils/train_helpers.py:104:        # TODO: validate scene edge removal
video_pose_dataset/utils/train_helpers.py:121:        # TODO: validate negative Z axis
video_pose_dataset/utils/train_helpers.py:187:        # TODO: valid_mask
video_pose_dataset/utils/pose_extraction.py:41:    # TODO: Extract the pose and write it to the
video_pose_dataset/models.py:24:    # TODO: write a test for this
video_pose_dataset/scripts/visualize.py:157:    # TODO: make a similar script for inference of the model
video_pose_dataset/scripts/train.py:157:    # TODO: rename train.py to pretrain.py
video_pose_dataset/scripts/train.py:158:    # TODO: NuScenes dataloader
video_pose_dataset/scripts/train.py:159:    # TODO: NuScenes training script `finetune.py`
video_pose_dataset/scripts/infer.py:143:    # TODO: make a similar script for inference of the model
